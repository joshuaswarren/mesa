/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2023 Advanced Micro Devices, Inc.
 * Copyright 2018 Intel Corporation
 * SPDX-License-Identifier: MIT
 */
#include "hk_early_reject.h"
#include "hk_shader.h"
#include "hk_nir_loop_bound.h"
#include "hk_compute_pair.h"
#include "hk_identity_copy4.h"
#include "hk_nir_match_pointwise_clamp.h"
#include "hk_nir_opt_ordered_tile_reduction.h"
#include "hk_buffer.h"
#include "hk_frame_anatomy.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_nir_lower_gs.h"
#include "hk_nir_vertex_preamble.h"
#include "hk_nir_root_size.h"
#include "hk_nir_lower_tes_rq.h"
#include "hk_native_write_class.h"
#include "asahi/compiler/agx3_compute_program.h"
#include "asahi/compiler/agx_nir_m5_mesh.h"
#include "asahi/compiler/agx3_mesh_core.h"
#include "hk_nir_sampler_bias.h"
#include "hk_gen1_rt_indirect_contract.h"
#include "asahi/compiler/agx_nir_m5_mesh.h"
#include "asahi/compiler/agx3_mesh_core.h"
#include "asahi/compiler/agx_nir_gen1_ray_query.h"
#include "asahi/lib/agx_chip_caps.h"
#include "hk_nir_border_index.h"
#include "util/u_debug.h"
#include "util/u_atomic.h"
#define XXH_INLINE_ALL
#include "util/xxhash.h"

#include "hk_nir_ray_tracing.h"
#include "hk_nir_forward_image_stores.h"
#include "hk_nir_widen_16bit_varyings.h"
#include "hk_nir_lower_robust_image.h"
#include "hk_nir_shared_zero_init.h"
#include "hk_nir_lower_image_view_min_lod.h"
#include "hk_entrypoints.h"

#include "poly/nir/poly_nir.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_device.h"
#include "agx_helpers.h"
#include "agx_nir_lower_vbo.h"
#include "glsl_types.h"
#include "hk_instance.h"
#include "hk_image.h"
#include "hk_agx3_vdm_decode.h"
#include "libagx.h"
#include "libagx_dgc.h"
#include "nir.h"
#include "nir_serialize.h"
#include "util/blob.h"
#include "util/compress.h"
#include "util/crc32.h"
#include "nir_builder.h"
#include "nir_control_flow.h"
#include "nir_deref.h"
#include "nir_range_analysis.h"

#include "agx_bo.h"
#include "hk_cmd_buffer.h"
#include "pipe/p_defines.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_native_descriptor.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_shader.h"
#include "hk_nir_sampler_bias.h"
#include "asahi/compiler/agx_nir_gen1_ray_query.h"

#include "nir_builder_opcodes.h"
#include "nir_builtin_builder.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "nir_xfb_info.h"
#include "shader_enums.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_physical_device_features.h"
#include "vk_common_entrypoints.h"
#include "vk_enum_to_str.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"
#include "vk_shader.h"
#include "vk_shader_module.h"
#include "vk_ycbcr_conversion.h"

#include "asahi/compiler/agx3_vary_core.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx3_compute_program.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/compiler/agx_nir_texture.h"
#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_linker.h"
#include "asahi/lib/agx_tilebuffer.h"
#include "asahi/lib/agx_uvs.h"
#include "compiler/spirv/nir_spirv.h"

#include <stdarg.h>

#include "util/blob.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/disk_cache.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "vulkan/vulkan_core.h"

struct hk_fs_key {
   bool zs_self_dep;

   /** True if sample shading is forced on via an API knob such as
    * VkPipelineMultisampleStateCreateInfo::minSampleShading
    */
   bool force_sample_shading;

   /** G17P: static rasterization samples the fragment's coverage updates
    * are compiled for, or 0 when the count is dynamic or unknown.
    */
   uint8_t g17p_samples;

   /** M5 sample-position width selection; 0 means dynamic or unknown. */
   uint8_t m5_position_samples;

   /** AGX3: alpha-to-coverage is statically disabled, so no fragment epilog of
    * this shader discards unless the shader writes depth or stencil
    * (agx_fs_epilog_may_discard()). The main part then always runs the
    * depth/stencil tests itself and need not select that at draw time; the
    * pipeline state also rules out a read-only early reject.
    */
   bool static_tests : 1;
   bool dynamic_tests : 1;

   /** Native AGX3: static pipeline state proves draws cannot be first-provoking
    * triangle fans, so flat varying loads select coefficient C directly.
    */
   bool static_non_first_fan : 1;

   /** G17P: complete pipeline state proves that no colour output can be
    * consumed (no colour attachment, alpha-to-coverage statically off), so
    * colour stores are pruned before varying linking.
    */
   bool discard_color_outputs : 1;

   /** G17P: multisampled with alpha-to-coverage statically on and every sample
    * enabled, so the main part can apply it (agx_fs_epilog_key::a2c_in_main).
    */
   bool static_a2c : 1;

   /** The bound depth/stencil feedback loop is only known at draw time, so
    * keep the NIR to compile the zs_self_dep twin (hk_fbl_twin()).
    */
   bool dynamic_zs_self_dep : 1;

   /** A fragment library compiled without its output interface. Only a fast
    * link uses this compile (an optimized link compiles the shader again), so
    * draws link it with the split epilog rather than compile an inline-blend
    * program for it.
    */
   bool output_interface_later : 1;

   uint8_t pad[3];
};

struct hk_shader_binary_cache_entry {
   uint8_t *binary;
   size_t binary_size;
   uint64_t binary_hash;
   uint32_t binary_version;
   struct hk_api_shader *shader;

   /* Atomic reference count: the cache owns one reference until device
    * teardown and each live API wrapper owns one, allowing concurrent
    * rdlock hits and lock-free unrefs. */
   uint32_t refcount;
};

static_assert(sizeof(struct hk_fs_key) == 8, "packed");

struct hk_vs_key {
   struct agx_velem_key attribs[32];
   bool skip_prolog;
   bool static_strides;
   bool kill_psiz;

   /** Compiled together with a fragment shader that never reads gl_Layer:
    * no default layer output (agx_nir_lower_default_layer()) is needed.
    */
   bool no_default_layer;
};
static_assert(sizeof(struct hk_vs_key) == 260, "packed");

struct hk_mesh_key {
   /** An M5 mesh shader compiled without a fragment shader: write a zero
    * layer for every vertex (hk_m5_mesh_default_layer()).
    */
   bool default_layer;
};

union hk_key {
   struct hk_vs_key vs;
   struct hk_fs_key fs;
   struct hk_mesh_key mesh;
};

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/* Inline blending changes the fragment programs fast-link builds. */
static uint64_t
hk_fs_structure_key_bits(void)
{
   return (uint64_t)!!(agx_get_fs_structure_flags() &
                       AGX_FS_STRUCTURE_INLINE_BLEND) << 30;
}

uint64_t
hk_physical_device_compiler_flags(const struct hk_physical_device *pdev)
{
   /* This could be optimized but it doesn't matter. */
   return pdev->dev.debug |
          hk_fs_structure_key_bits();
}

uint32_t
hk_graphics_max_scratch_B(const struct agx_device *dev, mesa_shader_stage stage)
{
   /* AGX2 allocates helper-backed scratch lazily via agx_scratch (up to
    * 512 KiB/thread) and encodes 16-bit immediate stack byte offsets. Admit
    * the register allocator's modeled spill capacity (16 KiB) so
    * descriptor-heavy GS raster replays do not exhaust 4 KiB.
    */
   if (!agx_chip_agx3_path(dev->chip))
      return 2u * AGX_NUM_MODELED_REGS;

   /* HAL300 hardware vertex programs publish their linked TPS footprint in
    * render resources. This includes the vertex replay of a geometry shader.
    */
   if (stage == MESA_SHADER_VERTEX && agx_chip_g17_m5(dev->chip) &&
       (dev->params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES))
      return 2u * AGX_NUM_MODELED_REGS;

   return AGX3_G17P_MAX_SPILL_B;
}

const nir_shader_compiler_options *
hk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs)
{
   return &agx_nir_options;
}

struct spirv_to_nir_options
hk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options){
      .ssbo_addr_format = hk_buffer_addr_format(
         rs->storage_buffers, rs->null_storage_buffer_descriptor,
         hk_ssbo_addr_has_map(((struct hk_physical_device *)vk_pdev)->dev.chip)),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = hk_ubo_addr_format(rs->uniform_buffers),
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment =
         hk_min_ssbo_alignment(&((struct hk_physical_device *)vk_pdev)->dev),
      .min_ubo_alignment = HK_MIN_UBO_ALIGNMENT,
   };
}

/* Whether agx_preprocess_nir() would lower a local array to scratch. */
static bool
hk_has_scratch_sized_array(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl) {
         unsigned size, align;
         glsl_get_natural_size_align_bytes(var->type, &size, &align);
         if (size > AGX_SCRATCH_ARRAY_THRESHOLD_B)
            return true;
      }
   }

   return false;
}

/*
 * A fragment shader in a depth/stencil feedback loop samples the same depth
 * attachment it renders to. Measured on G17P with a single draw and no
 * barriers: subpassLoad() of the depth attachment returned this draw's own
 * interpolated z instead of the pre-draw contents. With depth writes disabled
 * the same read returns the clear correctly, so the input-attachment read path
 * is sound -- what is wrong is that the fixed-function depth write lands
 * before the shader's read.
 *
 * Forcing late-Z is not enough, because late-Z only moves the depth *test*.
 * Writing gl_FragDepth moves the depth *write* into the shader
 * (agx_nir_lower_discard_zs_emit turns a FRAG_RESULT_DEPTH store into
 * store_zs_agx, emitted after the reads), which is why the same CTS cases pass
 * at the sample counts where the test writes gl_FragDepth itself and fail at
 * sample count 1 where it does not.
 *
 * gl_FragCoord.z is exactly the value fixed-function would have written: a
 * depth round-trip probe on this hardware showed the interpolated value, the
 * stored value and the vertex z bit-identical across every sample tested.
 *
 * This costs early depth, so it is gated on
 * VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT
 * (hk_fs_key::zs_self_dep). A pipeline that declares that bit has already
 * given up early depth by definition, so the production path is unchanged.
 *
 * Runs after nir_lower_io, so the write is emitted as a store_output.
 */
static void
hk_fs_force_shader_depth_write(nir_shader *nir)
{
   /* A shader that already writes gl_FragDepth orders its own write. */
   if (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH))
      return;

   /* Declaring early_fragment_tests is the application asking for the write to
    * happen before the shader, and agx_nir_lower_discard_zs_emit() deletes the
    * z store in that case. Leave it alone.
    */
   if (nir->info.fs.early_fragment_tests)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_store_output(
      &b, nir_channel(&b, nir_load_frag_coord(&b), 2), nir_imm_int(&b, 0),
      .base = 0, .write_mask = 0x1, .component = 0,
      .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DEPTH, .num_slots = 1});

   nir->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
}

static bool
hk_clamp_frag_depth_store(nir_builder *b, nir_intrinsic_instr *intr,
                          void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_DEPTH)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = intr->src[0].ssa;
   nir_def *z = nir_channel(b, value, 0);
   nir_def *range = nir_load_global_constant(
      b, 2, 32,
      nir_iadd_imm(b, nir_load_root_agx(b),
                   hk_root_descriptor_offset(fs_depth_clamp)),
      .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
   range = nir_f2fN(b, range, z->bit_size);

   /* NaN passes through: the AGX2 depth-never emulation relies on it. */
   nir_def *clamped = nir_fmin(b, nir_fmax(b, z, nir_channel(b, range, 0)),
                               nir_channel(b, range, 1));
   clamped = nir_bcsel(b, nir_feq(b, z, z), clamped, z);

   nir_src_rewrite(&intr->src[0], nir_vector_insert_imm(b, value, clamped, 0));
   return true;
}

/*
 * Vulkan clamps the fragment depth to [min(n, f), max(n, f)] of the viewport
 * (or the VK_EXT_depth_clamp_control range) when depth clamp is enabled. The
 * viewport z bounds in the scissor records clamp only the interpolated depth:
 * on G17G a fragment shader writing 1.7 with depth clamp on and the viewport
 * depth range [0.1, 0.9] stored 1.0, and one writing 0.9 into [0.1, 0.5]
 * stored 0.9. Clamp the written value in the shader to the draw's range
 * (root fs_depth_clamp). This also covers the pass-through FragDepth
 * agx_nir_lower_frag_sidefx adds for side-effecting shaders.
 */
static bool
hk_nir_clamp_frag_depth(nir_shader *nir)
{
   if (nir->info.internal ||
       !(nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)))
      return false;

   return nir_shader_intrinsics_pass(nir, hk_clamp_frag_depth_store,
                                     nir_metadata_control_flow, NULL);
}

static bool
hk_cf_list_has_ray_query(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic))
               return true;
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (hk_cf_list_has_ray_query(&nif->then_list) ||
             hk_cf_list_has_ray_query(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (hk_cf_list_has_ray_query(&loop->body))
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static bool
hk_nir_has_ray_query(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      if (hk_cf_list_has_ray_query(&impl->body))
         return true;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_intersect_ray_gen1_agx)
               return true;
         }
      }
   }
   return false;
}

static bool
hk_nir_has_m5_ray_traversal(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_intersect_ray_agx ||
                op == nir_intrinsic_enter_query_agx)
               return true;
         }
      }
   }
   return false;
}

/* nir_lower_system_values() builds gl_GlobalInvocationID as the invocation ID
 * plus a base global invocation ID, a global offset only OpenCL has. Borealis
 * applies the vkCmdDispatchBase base workgroup itself (has_base_workgroup_id
 * in hk_preprocess_nir()), so the base is zero, as the Gallium state tracker
 * lowers it for GL. Folding it before agx_preprocess_nir() lets range
 * analysis bound the invocation ID by the dispatch limits.
 */
static bool
hk_lower_base_global_invocation_id(nir_builder *b, nir_intrinsic_instr *intr,
                                   UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_base_global_invocation_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components,
                                            intr->def.bit_size));
   return true;
}

static bool
hk_compute_pair_info_valid(const struct hk_compute_pair_info *pair)
{
   if (pair->version != HK_COMPUTE_PAIR_INFO_VERSION)
      return false;
   if (pair->role == HK_COMPUTE_PAIR_DEPTHWISE)
      return true;
   if (pair->role == HK_COMPUTE_PAIR_GEMM) {
      if (pair->gemm.rows_per_thread < 1 || pair->gemm.rows_per_thread > 16)
         return false;
      if (pair->gemm.cmat_valid &&
          (pair->gemm.rows_per_thread != 8 ||
           pair->gemm.desc_comps < 3 || pair->gemm.desc_comps > 5))
         return false;
      return true;
   }
   if (pair->role == HK_COMPUTE_PAIR_CLAMP)
      return hk_nir_clamp_epilogue_valid(&pair->clamp.epilogue);
   return false;
}

void
hk_preprocess_nir_internal(struct vk_physical_device *vk_pdev, nir_shader *nir)
{
   /* Matrices of flexible dimensions become 16x16 pieces, then tensor loads
    * and stores are lowered: they inline the decode functions they call,
    * which the rest of the lowering must then see. The pieces of a matrix
    * may pair K 64 deep, which the tensor loads then take. */
   if (agx_chip_g17_m5(((struct hk_physical_device *)vk_pdev)->dev.chip)) {
      unsigned wg_sg_m = 1, wg_sg_n = 1;
      NIR_PASS(_, nir, agx_nir_lower_cmat_workgroup, &wg_sg_m, &wg_sg_n);
      bool split = false, pairing = false;
      NIR_PASS(split, nir, agx_nir_lower_cmat_flexible, &pairing);
      if (split) {
         NIR_PASS(_, nir, nir_opt_deref);
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_remove_dead_variables,
                  nir_var_function_temp | nir_var_shader_temp, NULL);
      }
      NIR_PASS(_, nir, agx_nir_lower_cmat_tensor, pairing, wg_sg_m, wg_sg_n);
   }

   /* Then, before anything else lowers the shader: the functions of matrix
    * per-element operations and reductions are inlined here.
    */
   if (agx_chip_g17_m5(((struct hk_physical_device *)vk_pdev)->dev.chip))
      NIR_PASS(_, nir, agx_nir_lower_cmat_calls);

   /* Must lower before io to temps */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }

   /* Unroll loops before lowering indirects via
    * nir_lower_io_vars_to_temporaries */
   UNUSED bool progress = false;
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      if (agx_nir_has_loop(nir)) {
         NIR_PASS(progress, nir, nir_opt_loop);
         agx_nir_limit_heavy_branch_unroll(nir);
         NIR_PASS(progress, nir, nir_opt_loop_unroll);
      }
   } while (progress);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      struct nir_lower_sysvals_to_varyings_options sysvals_opts = {
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };

      nir_lower_sysvals_to_varyings(nir, &sysvals_opts);

   }

   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            hk_lower_base_global_invocation_id, nir_metadata_control_flow,
            NULL);

   /* Gather info before preprocess_nir but after some general lowering, so
    * inputs_read and system_values_read are accurately set.
    */
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);

   /* G17P has no legacy USC constant-data upload.  Lower compute, vertex and
    * fragment constants to load_constant so the private native path can
    * address the immutable blob through its root descriptor
    * (hk_nir_lower_descriptors.c lower_load_constant).  hk_cmd_dispatch.c
    * uploads a compute blob per dispatch and hk_flush_shaders() publishes the
    * bound vertex and fragment blobs.  This is also Apple's shape: metal-nt
    * -arch applegpu_g17p compiles a fragment function's static constant
    * table lookup to an lddev from a uniform-supplied base, not to thread
    * private storage.
    *
    * This MUST run before agx_preprocess_nir.  That helper's first act is
    * nir_lower_vars_to_scratch with a 256-byte threshold (agx_compile.c:3852),
    * which claims exactly the large read-only arrays this pass exists to
    * capture -- and it claims them as scratch, which the AGX3 backend cannot
    * encode and hk_g17p_compute_shader_supported() refuses anyway.  Running
    * afterwards silently does nothing: there is no function_temp array left to
    * move, and nir_opt_large_constants only ever looks at function_temp
    * (nir_opt_large_constants.c:545-561).
    */
   const enum agx_chip const_chip =
      ((struct hk_physical_device *)vk_pdev)->dev.chip;
   if (agx_chip_isa_encoding(const_chip) == AGX_ISA_ENCODING_AGX2 ||
       agx_chip_native_or_m5(const_chip)) {
      if (nir->info.stage == MESA_SHADER_COMPUTE) {
         NIR_PASS(_, nir, nir_opt_large_constants, NULL, 32);
      } else if ((nir->info.stage == MESA_SHADER_VERTEX ||
                  nir->info.stage == MESA_SHADER_FRAGMENT) &&
                 hk_has_scratch_sized_array(nir)) {
         /* Vertex and fragment arrays within the scratch threshold keep their
          * csel ladders, so leave shaders without a larger array untouched.
          * nir_opt_large_constants cannot lower a whole-array copy_deref. */
         NIR_PASS(_, nir, nir_lower_var_copies);
         NIR_PASS(_, nir, nir_opt_large_constants, NULL,
                  AGX_SCRATCH_ARRAY_THRESHOLD_B);
      }
   }

   /* Before agx_preprocess_nir turns GLSL's ffma_weak into ffma: only the
    * shader's own strict FMAs take the explicit-RTE repair. */
   NIR_PASS(_, nir, agx_nir_lower_fma_rte,
            ((struct hk_physical_device *)vk_pdev)->dev.chip);

   const enum agx_chip pre_chip = ((struct hk_physical_device *)vk_pdev)->dev.chip;
   const enum agx_isa_encoding pre_enc = agx_chip_isa_encoding(pre_chip);
   /* AGX3B and AGX3C encode the pass's relative shuffles natively (simdbfly).
    * The pass prepares its own full subgroups and reconverged shuffle regions.
    */
   if ((pre_enc == AGX_ISA_ENCODING_AGX3B ||
        pre_enc == AGX_ISA_ENCODING_AGX3C) &&
       vk_pdev->properties.subgroupSize == 32 &&
       vk_pdev->properties.minSubgroupSize == 32 &&
       vk_pdev->properties.maxSubgroupSize == 32 &&
       (vk_pdev->properties.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
       (vk_pdev->properties.subgroupSupportedOperations &
        VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT))
      NIR_PASS(_, nir, hk_nir_opt_ordered_tile_reduction);

   /* Optimize but allow copies because we haven't lowered them yet. */
   if (agx_chip_native_agx3(pre_chip) &&
       nir->info.stage != MESA_SHADER_MESH) {
      if (nir->info.stage == MESA_SHADER_COMPUTE && !nir->info.internal)
         agx_preprocess_nir_native_defer_idiv(nir, pre_chip);
      else
         agx_preprocess_nir_native(nir, pre_chip);
   }
   else if (((struct hk_physical_device *)vk_pdev)->dev.chip == AGX_CHIP_G18G)
      agx_preprocess_nir_g18g(nir);
   else if (agx_chip_g17_m5(pre_chip)) {
      if (nir->info.stage == MESA_SHADER_COMPUTE && !nir->info.internal)
         agx_preprocess_nir_m5_defer_idiv_chip(nir, pre_chip);
      else
         agx_preprocess_nir_m5_chip(nir, pre_chip);
   }
   else
      agx_preprocess_nir_for_encoding(nir, agx_chip_isa_encoding(pre_chip));

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_memcpy);
}

static void
hk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   hk_preprocess_nir_internal(vk_pdev, nir);
   /* Compute derivatives lower via NIR quad swaps and explicit-gradient
    * samples across all chips; mesh/task derivatives follow
    * meshAndTaskShaderDerivatives. */
   const bool compute_derivative_mode_supported =
      nir->info.derivative_group == DERIVATIVE_GROUP_QUADS
         ? vk_pdev->supported_features.computeDerivativeGroupQuads
         : vk_pdev->supported_features.computeDerivativeGroupLinear;
   const bool lower_compute_derivatives =
      ((compute_derivative_mode_supported &&
        nir->info.stage == MESA_SHADER_COMPUTE) ||
       (vk_pdev->properties.meshAndTaskShaderDerivatives &&
        (nir->info.stage == MESA_SHADER_TASK ||
         nir->info.stage == MESA_SHADER_MESH))) &&
      nir->info.derivative_group != DERIVATIVE_GROUP_NONE;
   nir_lower_compute_system_values_options csv_options = {
      /* Only vkCmdDispatchBase has a base workgroup. Task/mesh draws have
       * none, and their root is the graphics arm: root.cs.base_group
       * (byte 88) overlays root.draw.attrib_clamps[2..4] there. */
      .has_base_workgroup_id = nir->info.stage == MESA_SHADER_COMPUTE,
   };
   if (lower_compute_derivatives &&
       nir->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
      NIR_PASS(_, nir, agx_nir_lower_quad_derivative_ids);
      csv_options.shuffle_local_ids_for_quad_derivatives = true;
   }
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
   if (lower_compute_derivatives)
      NIR_PASS(_, nir, agx_nir_lower_compute_derivatives);
}

static void
hk_populate_vs_key(struct hk_vs_key *key,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));

   if (state && state->ia &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY)) {

      key->kill_psiz = state->ia->primitive_topology != MESA_PRIM_POINTS;
   }

   if (state && state->vi && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI) &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI_BINDINGS_VALID)) {

      agx_fill_velem_keys(state->vi, ~0 /* compacted on use */, key->attribs);
      key->skip_prolog = true;
      key->static_strides =
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI_BINDING_STRIDES);

      if (!key->static_strides) {
         for (unsigned i = 0; i < ARRAY_SIZE(key->attribs); ++i) {
            key->attribs[i].stride = 0;
         }
      }
   }
}

static void
hk_populate_fs_key(struct hk_fs_key *key,
                   const struct vk_graphics_pipeline_state *state,
                   enum agx_chip chip)
{
   memset(key, 0, sizeof(*key));

   if (state == NULL)
      return;

   /* AGX2 coverage updates are sample-count independent. G17P fragments build
    * their coverage word differently at one and at several samples. */
   if (agx_chip_native_agx3(chip) && state->ms != NULL &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES))
      key->g17p_samples = state->ms->rasterization_samples;

   if (agx_chip_hal300_path(chip) && state->ms != NULL &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES))
      key->m5_position_samples = state->ms->rasterization_samples;

   if (agx_chip_native_or_m5(chip) &&
       state->ms != NULL &&
       !BITSET_TEST(state->dynamic,
                    MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) &&
       !state->ms->alpha_to_coverage_enable &&
       hk_g17p_static_no_early_reject(state))
      key->static_tests = true;

   key->dynamic_tests =
      agx_chip_native_or_m5(chip) && !key->static_tests &&
      (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));

   if (agx_chip_native_agx3(chip) &&
       ((state->ia != NULL &&
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) &&
         state->ia->primitive_topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) ||
        (state->rs != NULL &&
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) &&
         state->rs->provoking_vertex ==
            VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)))
      key->static_non_first_fan = true;

   if (agx_chip_native_agx3(chip) && state->ms != NULL &&
       !BITSET_TEST(state->dynamic,
                    MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) &&
       state->ms->alpha_to_coverage_enable &&
       state->ms->rasterization_samples > 1 &&
       (state->ms->sample_mask &
        BITFIELD_MASK(state->ms->rasterization_samples)) ==
          BITFIELD_MASK(state->ms->rasterization_samples))
      key->static_a2c = true;

   if (state->pipeline_flags &
       VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT)
      key->zs_self_dep = true;

   /* We force per-sample interpolation whenever sampleShadingEnable is set
    * regardless of minSampleShading or rasterizationSamples.
    *
    * When sampleShadingEnable is set, few guarantees are made about the
    * location of interpolation of the inputs.  The only real guarantees are
    * that the inputs are interpolated within the pixel and that you get at
    * least `rasterizationSamples * minSampleShading` unique positions.
    * Importantly, it does not require that when `rasterizationSamples *
    * minSampleShading <= 1.0` that those positions are at the fragment
    * center.  Therefore, it's valid to just always do per-sample all the time.
    *
    * The one caveat here is that we have to be careful about gl_SampleMaskIn.
    * When `hk_fs_key::force_sample_shading = true` we also turn any reads of
    * gl_SampleMaskIn into `1 << gl_SampleID` because the hardware sample mask
    * is actually per-fragment, not per-pass.  We handle this by smashing
    * minSampleShading to 1.0 whenever gl_SampleMaskIn is read.
    */
   const struct vk_multisample_state *ms = state->ms;
   if (ms != NULL && ms->sample_shading_enable)
      key->force_sample_shading = true;

   /* A fragment library without output-interface state may acquire color
    * attachments later. Alpha-to-coverage also consumes color even without
    * an attachment, so require it to be statically disabled. */
   if (agx_chip_native_or_m5(chip) &&
       state->rp &&
       (state->cal || BITSET_TEST(state->dynamic,
                                   MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP)) &&
       vk_render_pass_state_has_attachment_info(state->rp) &&
       state->rp->color_attachment_count == 0 && ms &&
       !BITSET_TEST(state->dynamic,
                    MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) &&
       !ms->alpha_to_coverage_enable)
      key->discard_color_outputs = true;

   key->output_interface_later =
      !state->cal &&
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
}

static bool
hk_remove_unused_color_store(UNUSED nir_builder *b, nir_intrinsic_instr *intr,
                             UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const unsigned location = nir_intrinsic_io_semantics(intr).location;
   if (location != FRAG_RESULT_COLOR &&
       (location < FRAG_RESULT_DATA0 || location > FRAG_RESULT_DATA7))
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

/* Whether a fragment shader may draw in a depth/stencil feedback loop that
 * only the draw-time state reveals: shader objects, a dynamic loop, or a
 * fragment library whose output interface comes later. A shader object's
 * binary may load on any device with the feature, so it follows the physical
 * device. Internal shaders have no features. */
static bool
hk_fs_zs_self_dep_dynamic(const struct vk_physical_device *pdev,
                          const struct vk_graphics_pipeline_state *state,
                          const struct vk_features *features)
{
   if (!features)
      return false;
   if (!state)
      return pdev->supported_features.attachmentFeedbackLoopDynamicState;

   return features->attachmentFeedbackLoopDynamicState &&
          (BITSET_TEST(state->dynamic,
                       MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE) ||
           !(state->cal || BITSET_TEST(state->dynamic,
                                       MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP)));
}

static void
hk_prune_unused_fragment_colors(nir_shader *nir, const struct hk_fs_key *key)
{
   if (!key->discard_color_outputs)
      return;

   assert(nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.io_lowered);
   /* An output read may still consume a preceding shader-local write. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_output) {
               const unsigned loc = nir_intrinsic_io_semantics(intr).location;
               if (loc == FRAG_RESULT_COLOR ||
                   (loc >= FRAG_RESULT_DATA0 && loc <= FRAG_RESULT_DATA7))
                  return;
            }
         }
      }
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_remove_unused_color_store,
            nir_metadata_control_flow, NULL);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
   } while (progress);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* Every enabled device feature that changes a shader's code must be in this
 * key, since it is part of the cached shader's hash.
 */
enum hk_feature_key {
   HK_FEAT_CUSTOM_BORDER = BITFIELD_BIT(0),

   /* G17P only lowers sampled images to its native heaps when they cannot be
    * updated after bind. */
   HK_FEAT_SAMPLED_IMAGE_UPDATE_AFTER_BIND = BITFIELD_BIT(1),

   /* Select the vertex fetch robustness level of a monolithic vertex shader.
    */
   HK_FEAT_ROBUST_BUFFER_ACCESS = BITFIELD_BIT(2),
   HK_FEAT_ROBUST_BUFFER_ACCESS_2 = BITFIELD_BIT(3),
   HK_FEAT_PIPELINE_ROBUSTNESS = BITFIELD_BIT(4),

   /* G17P compiles against its native ray-query state only on a device that
    * enables a ray-tracing feature (hk_rt_features_enabled()). Ray-query
    * shaders target that state's uniform and SCS layout, and Poly's geometry
    * and evaluation lowering also runs extra passes with it, query or not.
    * The bit is never set where ray tracing is not advertised. */
   HK_FEAT_RAY_TRACING = BITFIELD_BIT(5),
   HK_FEAT_NULL_DESCRIPTOR = BITFIELD_BIT(6),

   /* The last pre-rasterization stage reads the clip z coefficient. */
   HK_FEAT_DEPTH_CLIP_CONTROL = BITFIELD_BIT(7),

   /* Not a device feature: the shader's set layouts are descriptor-buffer
    * layouts (hk_set_layouts_use_buffers()). Their contents can change until
    * the commands execute, so G17P keeps the lowerings that decode set
    * contents when a draw or dispatch is recorded away from them. The layout
    * hash carries the flag into the shader cache key. */
   HK_FEAT_DESCRIPTOR_BUFFER = BITFIELD_BIT(8),

   HK_FEAT_IMAGE_VIEW_MIN_LOD = BITFIELD_BIT(9),

   /* G18G skips record-time descriptor snapshots for compute combined tables
    * when storage images can be updated after bind. */
   HK_FEAT_STORAGE_IMAGE_UPDATE_AFTER_BIND = BITFIELD_BIT(10),

   /* Cooperative matrix SSBO loads and stores only pay per-element scalar
    * bounds checks and 64-bit offset saturation when this feature is enabled. */
   HK_FEAT_COOPERATIVE_MATRIX_ROBUST_BUFFER_ACCESS = BITFIELD_BIT(11),
};

/* What a dynamic-sample-count G17P fragment shader needs to compile its
 * multisample variants later: its NIR before any sample lowering and the
 * inputs of hk_compile_nir(). */
struct hk_fs_sample_source {
   simple_mtx_t lock;
   void *nir;
   size_t nir_size;
   void *lr_nir;
   size_t lr_nir_size;
   struct hk_local_read_info lr_info;
   bool has_input_attachments;
   union hk_key key;
   VkShaderCreateFlagsEXT flags;
   struct vk_pipeline_robustness_state robustness;
   enum hk_feature_key features;
   uint32_t set_layout_count;
   uint8_t static_set_mask;

   /* Variants usable through hk_fs_variant(), published with p_atomic_set
    * once complete. */
   uint32_t ready_mask;

   /* Variants built from this source; they belong to this object even when
    * it borrows the others from the binary cache. */
   uint32_t owned_mask;
};

/* What a shader compiled without custom-border emulation needs to compile
 * its emulating twin: its NIR after hk_lower_nir(), emulation included, and
 * the other inputs of hk_compile_shader_impl(). */
struct hk_border_source {
   simple_mtx_t lock;
   void *nir;
   size_t nir_size;
   union hk_key key;
   bool has_key;
   VkShaderCreateFlagsEXT flags;
   VkShaderStageFlags next_stage_mask;
   struct vk_pipeline_robustness_state robustness;
   enum hk_feature_key features;
   uint32_t set_layout_count;
   uint8_t static_set_mask;

   /* Built by hk_border_twin() and owned by this source; published with
    * p_atomic_set once complete. */
   struct hk_api_shader *twin;
};

/* A fragment twin built for one G17P mesh per-primitive record layout. */
struct hk_mesh_fs_twin {
   uint8_t comps[64];
   struct hk_api_shader *shader;
   struct hk_mesh_fs_twin *next;
};

/* Header for compressed nested NIR blobs stored in hk_api_shader for deferred
 * twins and inline blending. Magic "ZNIR" exceeds any valid nir_serialize
 * object-table count so raw uncompressed blobs remain directly accepted. */
#define HK_NESTED_NIR_COMPRESSED_MAGIC 0x5A4E4952u
#define HK_NESTED_NIR_MAX_RAW_BYTES (64u * 1024u * 1024u)

struct hk_nested_nir_header {
   uint32_t magic;
   uint32_t raw_size;
   uint32_t stage;
   uint32_t crc32;
};

static bool
hk_pack_nested_nir_bytes(const void *raw, size_t raw_size,
                         mesa_shader_stage stage, void **out_data,
                         size_t *out_size)
{
   *out_data = NULL;
   *out_size = 0;
   if (!raw || !raw_size)
      return false;

#ifdef HAVE_COMPRESSION
   if (raw_size <= HK_NESTED_NIR_MAX_RAW_BYTES && raw_size > 256) {
      const size_t max_comp = util_compress_max_compressed_len(raw_size);
      uint8_t *buf = malloc(sizeof(struct hk_nested_nir_header) + max_comp);
      if (buf) {
         const size_t comp_size = util_compress_deflate(
            raw, raw_size, buf + sizeof(struct hk_nested_nir_header), max_comp);
         if (comp_size > 0 &&
             sizeof(struct hk_nested_nir_header) + comp_size < raw_size) {
            struct hk_nested_nir_header hdr = {
               .magic = HK_NESTED_NIR_COMPRESSED_MAGIC,
               .raw_size = (uint32_t)raw_size,
               .stage = (uint32_t)stage,
               .crc32 = util_hash_crc32(
                  buf + sizeof(struct hk_nested_nir_header), comp_size),
            };
            memcpy(buf, &hdr, sizeof(hdr));
            const size_t total = sizeof(hdr) + comp_size;
            uint8_t *shrunk = realloc(buf, total);
            *out_data = shrunk ? shrunk : buf;
            *out_size = total;
            return true;
         }
         free(buf);
      }
   }
#endif

   void *copy = malloc(raw_size);
   if (!copy)
      return false;
   memcpy(copy, raw, raw_size);
   *out_data = copy;
   *out_size = raw_size;
   return true;
}

bool
hk_serialize_nested_nir(const nir_shader *nir, void **out_data,
                        size_t *out_size)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, false);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      *out_data = NULL;
      *out_size = 0;
      return false;
   }
#ifdef HAVE_COMPRESSION
   if (blob.size <= HK_NESTED_NIR_MAX_RAW_BYTES && blob.size > 256) {
      const bool ok = hk_pack_nested_nir_bytes(blob.data, blob.size,
                                               nir->info.stage, out_data,
                                               out_size);
      blob_finish(&blob);
      return ok;
   }
#endif
   blob_finish_get_buffer(&blob, out_data, out_size);
   return true;
}

static enum hk_feature_key
hk_make_feature_key(const struct vk_features *feats)
{
   /* Shader objects and internal shaders have no features to go by. A shader
    * object binary must not depend on the features its device enabled, so
    * assume every state they can draw with. */
   if (!feats)
      return HK_FEAT_CUSTOM_BORDER | HK_FEAT_DEPTH_CLIP_CONTROL |
             HK_FEAT_IMAGE_VIEW_MIN_LOD |
             HK_FEAT_COOPERATIVE_MATRIX_ROBUST_BUFFER_ACCESS;

   return (feats->customBorderColors ? HK_FEAT_CUSTOM_BORDER : 0) |
          (feats->descriptorBindingSampledImageUpdateAfterBind
              ? HK_FEAT_SAMPLED_IMAGE_UPDATE_AFTER_BIND
              : 0) |
          (feats->descriptorBindingStorageImageUpdateAfterBind
              ? HK_FEAT_STORAGE_IMAGE_UPDATE_AFTER_BIND
              : 0) |
          (feats->robustBufferAccess ? HK_FEAT_ROBUST_BUFFER_ACCESS : 0) |
          (feats->robustBufferAccess2 ? HK_FEAT_ROBUST_BUFFER_ACCESS_2 : 0) |
          (feats->pipelineRobustness ? HK_FEAT_PIPELINE_ROBUSTNESS : 0) |
          (hk_rt_features_enabled(feats) ? HK_FEAT_RAY_TRACING : 0) |
          (feats->nullDescriptor ? HK_FEAT_NULL_DESCRIPTOR : 0) |
          (feats->depthClipControl ? HK_FEAT_DEPTH_CLIP_CONTROL : 0) |
          (feats->minLod ? HK_FEAT_IMAGE_VIEW_MIN_LOD : 0) |
          (feats->cooperativeMatrixRobustBufferAccess
              ? HK_FEAT_COOPERATIVE_MATRIX_ROBUST_BUFFER_ACCESS
              : 0);
}

/*
 * Whether no fragment shader can ever consume the user varyings of this
 * pipeline's pre-rasterization stages. Fragment shader state is part of every
 * complete pipeline that may rasterize, so a missing fragment stage is final
 * there. A pre-rasterization library has no fragment shader state and may be
 * linked with a fragment shader library later.
 *
 * The runtime does not keep VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR in
 * vk_graphics_pipeline_state::pipeline_flags, so look for the state group
 * instead: fragment shader state always includes the input attachment map.
 */
static bool
hk_pipeline_has_no_fragment_shader(const struct vk_graphics_pipeline_state *state)
{
   return state && !(state->shader_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
          (state->ial != NULL ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP));
}

/* Whether the last pre-rasterization stage applies agx_nir_lower_clip_m1_1.
 * Every shader of a device that enabled depthClipControl needs it, internal
 * ones included. A shader object applies it wherever the feature exists, so
 * its binary is the same whether or not its device enabled the feature; the
 * coefficient is 0 unless negativeOneToOne is set. */
static bool
hk_clip_m1_1(const struct hk_device *dev, enum hk_feature_key features)
{
   return dev->vk.enabled_features.depthClipControl ||
          ((features & HK_FEAT_DEPTH_CLIP_CONTROL) &&
           dev->vk.physical->supported_features.depthClipControl);
}

/* Whether a mesh shader can draw with negativeOneToOne. Shader objects and
 * dynamic state cannot rule it out. */
static bool
hk_mesh_clip_m1_1(bool enabled, const struct vk_graphics_pipeline_state *state)
{
   return enabled &&
          (!state || !state->vp ||
           BITSET_TEST(state->dynamic,
                       MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
           state->vp->depth_clip_negative_one_to_one);
}

static inline bool
hk_lazy_border_min_lod_supported(enum agx_chip chip)
{
   return agx_chip_native_or_m5(chip) ||
          agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
}

static void
hk_hash_graphics_state(struct vk_physical_device *device,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *features,
                       VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);
   /* A monolithic pipeline compiles every stage in one partition, so the
    * fragment key must be hashed alongside the vertex key. */
   if (state && (stages & VK_SHADER_STAGE_VERTEX_BIT)) {
      struct hk_vs_key key;
      hk_populate_vs_key(&key, state);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
      _mesa_blake3_update(&blake3_ctx, &state->vertex_input_robustness,
                          sizeof(state->vertex_input_robustness));
   }

   if (state && (stages & VK_SHADER_STAGE_FRAGMENT_BIT)) {
      struct hk_fs_key key;
      hk_populate_fs_key(&key, state,
                         container_of(device, struct hk_physical_device, vk)
                            ->dev.chip);
      key.dynamic_zs_self_dep =
         !key.zs_self_dep &&
         hk_fs_zs_self_dep_dynamic(device, state, features);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   }

   if (state &&
       (stages & (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                  VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                  VK_SHADER_STAGE_GEOMETRY_BIT))) {
      const bool is_multiview = state->mv->view_mask != 0;
      _mesa_blake3_update(&blake3_ctx, &is_multiview, sizeof(is_multiview));
   }

   /* AGX3 (native and M5) removes user varyings from fragmentless pipelines,
    * and every AGX3-path chip leaves the default layer out of a fragmentless
    * pipeline's vertex shader, so the same pre-rasterization shader compiles
    * differently for a library. */
   if (agx_chip_agx3_path(((struct hk_physical_device *)device)->dev.chip) &&
       !(stages & VK_SHADER_STAGE_FRAGMENT_BIT)) {
      const bool no_fragment_shader = hk_pipeline_has_no_fragment_shader(state);
      _mesa_blake3_update(&blake3_ctx, &no_fragment_shader,
                          sizeof(no_fragment_shader));
   }

   /* M5 triangle mesh point-size removal is a pipeline-only lowering. */
   if (agx_chip_g17_m5(((struct hk_physical_device *)device)->dev.chip) &&
       (stages & VK_SHADER_STAGE_MESH_BIT_EXT)) {
      const bool pipeline_mesh = state != NULL;
      _mesa_blake3_update(&blake3_ctx, &pipeline_mesh, sizeof(pipeline_mesh));
   }

   enum hk_feature_key feature_key = hk_make_feature_key(features);
   _mesa_blake3_update(&blake3_ctx, &feature_key, sizeof(feature_key));

   if (stages & VK_SHADER_STAGE_MESH_BIT_EXT) {
      const bool clip_m1_1 =
         hk_mesh_clip_m1_1(features && features->depthClipControl, state);
      _mesa_blake3_update(&blake3_ctx, &clip_m1_1, sizeof(clip_m1_1));
   }

   /* border_emulation and min_lod_emulation are checked in
    * hk_api_shader_deserialize() rather than hashed here, so shaders whose
    * binaries do not depend on them stay cached across a 0 -> 1 transition. */
   struct hk_physical_device *pdev =
      container_of(device, struct hk_physical_device, vk);
   if (agx_chip_g17p_or_m5(pdev->dev.chip)) {
      const uint32_t sparse_bda =
         p_atomic_read(&pdev->sparse_bda_residency) != 0;
      _mesa_blake3_update(&blake3_ctx, &sparse_bda, sizeof(sparse_bda));
   }

   _mesa_blake3_final(&blake3_ctx, blake3_out);
}

static nir_def *
bounds_check(nir_builder *b, nir_def *data, nir_def *offs, nir_def *bound)
{
   if (data->bit_size == 32 && data->num_components == 1) {
      return nir_bounds_agx(b, data, offs, bound);
   } else {
      /* TODO: Optimize */
      return nir_bcsel(b, nir_uge(b, bound, offs), data,
                       nir_imm_zero(b, data->num_components, data->bit_size));
   }
}

static nir_def *
bounds_check_lt(nir_builder *b, nir_def *data, nir_def *offs, nir_def *limit)
{
   if (data->bit_size == 32 && data->num_components == 1) {
      return nir_bounds_lt_agx(b, data, offs, limit);
   } else {
      return nir_bcsel(b, nir_ult(b, offs, limit), data,
                       nir_imm_zero(b, data->num_components, data->bit_size));
   }
}

static bool
is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

/* Prove low offset bits from SSA, independently of the final-address
 * alignment metadata: an aligned address does not imply an aligned offset
 * when its base is unaligned. Fail closed on phis, calls and unknown values. */
static bool
m5_offset_aligned(nir_scalar s, uint32_t mask, unsigned depth)
{
   if (!mask)
      return true;
   if (nir_scalar_is_const(s))
      return (nir_scalar_as_uint(s) & mask) == 0;
   if (!depth || s.def->bit_size != 32 || !nir_scalar_is_alu(s))
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
      return m5_offset_aligned(nir_scalar_chase_alu_src(s, 0), mask, depth - 1);
   case nir_op_iadd: case nir_op_isub: case nir_op_ior: case nir_op_ixor: {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);
      return m5_offset_aligned(x, mask, depth - 1) &&
             m5_offset_aligned(y, mask, depth - 1);
   }
   case nir_op_imul: case nir_op_amul: case nir_op_iand: {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);
      return m5_offset_aligned(x, mask, depth - 1) ||
             m5_offset_aligned(y, mask, depth - 1);
   }
   case nir_op_ishl: {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);
      return nir_scalar_is_const(y) &&
             m5_offset_aligned(x, mask >> (nir_scalar_as_uint(y) & 31),
                               depth - 1);
   }
   case nir_op_bcsel:
      return m5_offset_aligned(nir_scalar_chase_alu_src(s, 1), mask, depth - 1) &&
             m5_offset_aligned(nir_scalar_chase_alu_src(s, 2), mask, depth - 1);
   default:
      return false;
   }
}

static nir_def *
check_in_bounds(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *offset = intr->src[1].ssa;
   nir_def *bound = intr->src[2].ssa;

   unsigned bit_size = intr->def.bit_size;
   assert(bit_size >= 8 && bit_size % 8 == 0);
   unsigned byte_size = bit_size / 8;
   unsigned load_size = byte_size * intr->num_components;

   /* Try to bounds check in terms of elements */
   nir_scalar offset_s = nir_scalar_resolved(offset, 0);
   if (is_op(offset_s, nir_op_amul)) {
      nir_scalar srcs[] = {nir_scalar_chase_alu_src(offset_s, 0),
                           nir_scalar_chase_alu_src(offset_s, 1)};
      unsigned i = nir_scalar_is_const(srcs[0]) ? 1 : 0;
      if (nir_scalar_is_const(srcs[1 - i]) &&
          nir_scalar_as_uint(srcs[1 - i]) == load_size) {

         nir_def *index = nir_mov_scalar(b, srcs[i]);
         return nir_ult(b, index, nir_udiv_imm(b, bound, load_size));
      }
   }

   /* Byte offsets below bound - (size - 1) fit the whole load. The
    * saturating subtraction rejects every offset when the bound is smaller
    * than the load. Loads of the same width can share the adjusted bound.
    */
   if (offset->bit_size == 32 && bound->bit_size == 32)
      return nir_ult(b, offset,
                     nir_usub_sat(b, bound, nir_imm_int(b, load_size - 1)));

   /* Otherwise bounds check in bytes */
   nir_def *sat_offset = nir_umin_imm(b, offset, UINT32_MAX - (load_size - 1));
   return nir_ult(b, nir_iadd_imm(b, sat_offset, load_size - 1), bound);
}

#define M5_OFFSET_MAX_TERMS 4

struct m5_bounded_offset {
   unsigned n_terms;
   nir_scalar terms[M5_OFFSET_MAX_TERMS];
   uint32_t scales[M5_OFFSET_MAX_TERMS];
   uint32_t constant;
   bool valid;
};

static inline bool
m5_offset_is_const(const struct m5_bounded_offset *o)
{
   return o->n_terms == 0;
}

static int
m5_bounded_offset_cmp_terms(const struct m5_bounded_offset *a,
                            const struct m5_bounded_offset *b)
{
   if (a->n_terms != b->n_terms)
      return a->n_terms < b->n_terms ? -1 : 1;
   for (unsigned i = 0; i < a->n_terms; i++) {
      if (a->terms[i].def->index != b->terms[i].def->index)
         return a->terms[i].def->index < b->terms[i].def->index ? -1 : 1;
      if (a->terms[i].comp != b->terms[i].comp)
         return a->terms[i].comp < b->terms[i].comp ? -1 : 1;
      if (a->scales[i] != b->scales[i])
         return a->scales[i] < b->scales[i] ? -1 : 1;
   }
   return 0;
}

static bool
m5_bounded_offset_same_terms(const struct m5_bounded_offset *a,
                             const struct m5_bounded_offset *b)
{
   return m5_bounded_offset_cmp_terms(a, b) == 0;
}

/* Low bits of a 32-bit offset proven from SSA: the value is congruent to
 * `value` modulo 2^bits. bits == 32 means the value is known exactly. Covers
 * aligned expressions, record field offsets, masked offsets, shifts, and
 * simple 2-source loop induction phis `phi(init, iadd(phi, step))`. */
struct m5_low_bits {
   unsigned bits;
   uint32_t value;
};

static uint32_t
m5_low_mask(unsigned bits)
{
   return bits >= 32 ? UINT32_MAX : (1u << bits) - 1;
}

static unsigned
m5_low_bits_tz(struct m5_low_bits lb)
{
   uint32_t v = lb.value & m5_low_mask(lb.bits);
   return v ? (unsigned)(ffs(v) - 1) : lb.bits;
}

static struct m5_low_bits
m5_offset_low_bits(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s))
      return (struct m5_low_bits){32, nir_scalar_as_uint(s)};
   if (!depth || s.def->bit_size != 32)
      return (struct m5_low_bits){0};

   nir_instr *parent = nir_def_instr(s.def);
   if (parent->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(parent);
      if (exec_list_length(&phi->srcs) == 2 && s.def->num_components == 1) {
         nir_def *srcs[2];
         unsigned idx = 0;
         nir_foreach_phi_src(ps, phi)
            srcs[idx++] = ps->src.ssa;
         for (unsigned i = 0; i < 2; i++) {
            nir_scalar init = nir_scalar_resolved(srcs[i], 0);
            nir_scalar step_expr = nir_scalar_resolved(srcs[1 - i], 0);
            if (!is_op(step_expr, nir_op_iadd))
               continue;
            nir_scalar a = nir_scalar_chase_alu_src(step_expr, 0);
            nir_scalar b = nir_scalar_chase_alu_src(step_expr, 1);
            nir_scalar step;
            if (a.def == s.def)
               step = b;
            else if (b.def == s.def)
               step = a;
            else
               continue;
            struct m5_low_bits il = m5_offset_low_bits(init, depth - 1);
            struct m5_low_bits sl = m5_offset_low_bits(step, depth - 1);
            unsigned bits = MIN2(il.bits, m5_low_bits_tz(sl));
            return (struct m5_low_bits){bits, il.value & m5_low_mask(bits)};
         }
      }
      return (struct m5_low_bits){0};
   }

   if (!nir_scalar_is_alu(s))
      return (struct m5_low_bits){0};

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
      return m5_offset_low_bits(nir_scalar_chase_alu_src(s, 0), depth - 1);
   case nir_op_bcsel: {
      /* Either arm: the low bits both arms agree on. */
      struct m5_low_bits x =
         m5_offset_low_bits(nir_scalar_chase_alu_src(s, 1), depth - 1);
      struct m5_low_bits y =
         m5_offset_low_bits(nir_scalar_chase_alu_src(s, 2), depth - 1);
      unsigned bits = MIN2(x.bits, y.bits);
      const uint32_t diff = (x.value ^ y.value) & m5_low_mask(bits);
      if (diff)
         bits = ffs(diff) - 1;
      return (struct m5_low_bits){bits, x.value & m5_low_mask(bits)};
   }
   case nir_op_iadd: case nir_op_isub: case nir_op_ior: case nir_op_ixor:
   case nir_op_iand: {
      struct m5_low_bits x =
         m5_offset_low_bits(nir_scalar_chase_alu_src(s, 0), depth - 1);
      struct m5_low_bits y =
         m5_offset_low_bits(nir_scalar_chase_alu_src(s, 1), depth - 1);
      unsigned bits = MIN2(x.bits, y.bits);
      uint32_t v = op == nir_op_iadd ? x.value + y.value :
                   op == nir_op_isub ? x.value - y.value :
                   op == nir_op_ior ? x.value | y.value :
                   op == nir_op_ixor ? x.value ^ y.value : x.value & y.value;
      if (op == nir_op_iand)
         bits = MAX2(bits, MAX2(m5_low_bits_tz(x), m5_low_bits_tz(y)));
      return (struct m5_low_bits){bits, v & m5_low_mask(bits)};
   }
   case nir_op_ishl: {
      nir_scalar xs = nir_scalar_chase_alu_src(s, 0);
      nir_scalar ys = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(ys))
         return (struct m5_low_bits){0};
      const unsigned shift = nir_scalar_as_uint(ys) & 31;
      struct m5_low_bits x = m5_offset_low_bits(xs, depth - 1);
      const unsigned bits = MIN2(x.bits + shift, 32);
      return (struct m5_low_bits){bits, (x.value << shift) & m5_low_mask(bits)};
   }
   case nir_op_ushr: {
      nir_scalar xs = nir_scalar_chase_alu_src(s, 0);
      nir_scalar ys = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(ys))
         return (struct m5_low_bits){0};
      const unsigned shift = nir_scalar_as_uint(ys) & 31;
      struct m5_low_bits x = m5_offset_low_bits(xs, depth - 1);
      if (x.bits <= shift)
         return (struct m5_low_bits){0};
      const unsigned bits = x.bits - shift;
      return (struct m5_low_bits){bits, (x.value >> shift) & m5_low_mask(bits)};
   }
   case nir_op_imul: case nir_op_amul: {
      nir_scalar xs = nir_scalar_chase_alu_src(s, 0);
      nir_scalar ys = nir_scalar_chase_alu_src(s, 1);
      struct m5_low_bits x = m5_offset_low_bits(xs, depth - 1);
      struct m5_low_bits y = m5_offset_low_bits(ys, depth - 1);
      const unsigned cap = op == nir_op_amul ? 24 : 32;
      if ((x.bits == 32 && x.value == 0) || (y.bits == 32 && y.value == 0))
         return (struct m5_low_bits){32, 0};
      if (x.bits == 32) {
         const unsigned bits = MIN2(y.bits + (unsigned)(ffs(x.value) - 1), cap);
         return (struct m5_low_bits){bits, (x.value * y.value) & m5_low_mask(bits)};
      }
      if (y.bits == 32) {
         const unsigned bits = MIN2(x.bits + (unsigned)(ffs(y.value) - 1), cap);
         return (struct m5_low_bits){bits, (x.value * y.value) & m5_low_mask(bits)};
      }
      const unsigned tz0 = MIN2(m5_low_bits_tz(x), cap);
      const unsigned tz1 = MIN2(m5_low_bits_tz(y), cap);
      return (struct m5_low_bits){MIN2(tz0 + tz1, 32), 0};
   }
   default:
      return (struct m5_low_bits){0};
   }
}

/* Whether every set bit of `mask` is statically proven zero in `term`. */
static bool
m5_offset_bits_zero(nir_scalar term, uint32_t mask, unsigned depth)
{
   if (!mask)
      return true;
   const struct m5_low_bits low = m5_offset_low_bits(term, depth);
   return (low.bits >= 32 || (mask >> low.bits) == 0) &&
          (low.value & mask) == 0;
}

/* Sound 32-bit unsigned upper bound extending nir_unsigned_upper_bound() with
 * nir_op_amul, nir_op_uadd_sat, and nir_op_usub_sat (which NIR's generic UUB
 * pass leaves at UINT32_MAX). Every tightening holds under full modular 32-bit
 * arithmetic (even if an application wraps an address multiplication). */
static uint32_t
m5_offset_upper_bound(nir_shader *nir, struct hash_table *ranges,
                      nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return (uint32_t)nir_scalar_as_uint(s);

   uint32_t ub = nir_unsigned_upper_bound(nir, ranges, s);
   if (!depth || !nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return ub;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_amul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      uint32_t u0 = m5_offset_upper_bound(nir, ranges, s0, depth - 1);
      uint32_t u1 = m5_offset_upper_bound(nir, ranges, s1, depth - 1);
      if (u0 == 0 || u1 <= UINT32_MAX / u0)
         ub = MIN2(ub, u0 * u1);
      uint32_t c = 0;
      if (nir_scalar_is_const(s0))
         c = (uint32_t)nir_scalar_as_uint(s0);
      else if (nir_scalar_is_const(s1))
         c = (uint32_t)nir_scalar_as_uint(s1);
      if (c && util_is_power_of_two_nonzero(c))
         ub = MIN2(ub, UINT32_MAX & ~(c - 1u));
      break;
   }
   case nir_op_uadd_sat: {
      uint32_t u0 = m5_offset_upper_bound(nir, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t u1 = m5_offset_upper_bound(nir, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
      uint64_t sum = (uint64_t)u0 + u1;
      ub = MIN2(ub, sum > UINT32_MAX ? UINT32_MAX : (uint32_t)sum);
      break;
   }
   case nir_op_usub_sat: {
      uint32_t u0 = m5_offset_upper_bound(nir, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s1)) {
         uint32_t c = (uint32_t)nir_scalar_as_uint(s1);
         ub = MIN2(ub, u0 > c ? u0 - c : 0u);
      } else {
         ub = MIN2(ub, u0);
      }
      break;
   }
   case nir_op_iadd: {
      uint32_t u0 = m5_offset_upper_bound(nir, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t u1 = m5_offset_upper_bound(nir, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
      if ((uint64_t)u0 + u1 <= UINT32_MAX)
         ub = MIN2(ub, u0 + u1);
      break;
   }
   case nir_op_ishl: {
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s1)) {
         unsigned sh = (unsigned)nir_scalar_as_uint(s1) & 31u;
         uint32_t u0 = m5_offset_upper_bound(nir, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         if (util_last_bit(u0) + sh <= 32)
            ub = MIN2(ub, u0 << sh);
         if (sh)
            ub = MIN2(ub, UINT32_MAX & ~((1u << sh) - 1u));
      }
      break;
   }
   default:
      break;
   }
   return ub;
}

/* Whether term + k cannot wrap 32-bit unsigned arithmetic: either the low
 * bits guarantee zero carry past 2^bits or range analysis bounds term below
 * UINT32_MAX - k. */
static bool
m5_offset_add_no_wrap_ex(nir_shader *nir, struct hash_table *ranges,
                         nir_scalar term, uint32_t k, unsigned depth)
{
   if (k == 0)
      return true;
   const struct m5_low_bits low = m5_offset_low_bits(term, depth);
   if (low.bits >= 32) {
      if ((uint64_t)low.value + k <= UINT32_MAX)
         return true;
   } else if ((uint64_t)low.value + k < (1ull << low.bits)) {
      return true;
   }
   if (nir && ranges) {
      uint32_t ub = m5_offset_upper_bound(nir, ranges, term, depth);
      if ((uint64_t)ub + k <= UINT32_MAX)
         return true;
   }
   return false;
}

static bool
m5_offset_add_no_wrap(nir_scalar term, uint32_t k, unsigned depth)
{
   return m5_offset_add_no_wrap_ex(NULL, NULL, term, k, depth);
}

static bool
lower_aligned_uadd_sat_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct hash_table *ranges = data;
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   if (alu->op == nir_op_uadd_sat) {
      nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (nir_scalar_is_const(s0) == nir_scalar_is_const(s1))
         return false;

      uint32_t k = nir_scalar_as_uint(nir_scalar_is_const(s0) ? s0 : s1);
      nir_scalar term = nir_scalar_is_const(s0) ? s1 : s0;

      b->cursor = nir_before_instr(&alu->instr);
      if (k == 0) {
         nir_def_replace(&alu->def, nir_mov_scalar(b, term));
         return true;
      }

      /* uadd_sat(X, k) is X + k unless X + k wraps. Proving that from X's low
       * bits or unsigned upper bound covers aligned X, record bases such as
       * 64 * i + 40, loop phis, and masked offsets. */
      if (!m5_offset_add_no_wrap_ex(b->shader, ranges, term, k, 12))
         return false;

      nir_def *sum = nir_iadd(b, nir_mov_scalar(b, term), nir_imm_int(b, k));
      nir_instr_as_alu(nir_def_instr(sum))->no_unsigned_wrap = true;
      nir_def_replace(&alu->def, sum);
      return true;
   }

   /* Redundant alignment masks: iand(X, mask) == X whenever every bit cleared
    * by ~mask is already statically proven zero in X (e.g. ByteAddressBuffer
    * `off & ~3` applied to an already-aligned record address). */
   if (alu->op == nir_op_iand) {
      nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (nir_scalar_is_const(s0) == nir_scalar_is_const(s1))
         return false;

      uint32_t mask = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(s0) ? s0 : s1);
      nir_scalar term = nir_scalar_is_const(s0) ? s1 : s0;
      uint32_t cleared = ~mask;
      if (cleared && !m5_offset_bits_zero(term, cleared, 12))
         return false;

      b->cursor = nir_before_instr(&alu->instr);
      nir_def_replace(&alu->def, nir_mov_scalar(b, term));
      return true;
   }

   /* ByteAddressBuffer word-index roundtrips:
    *   amul/imul/ishl(ushr(X, s), 1 << s)            == X & ~((1 << s) - 1)
    *   amul/imul/ishl(iadd(ushr(X, s), k), 1 << s)   == (X & ~((1 << s) - 1)) + (k << s)
    * Bit-exact mod 2^32 for all 32-bit X, k and 1 <= s <= 30; exposes linear
    * byte offsets directly to word merging and bounds sharing. */
   if (alu->op == nir_op_amul || alu->op == nir_op_imul || alu->op == nir_op_ishl) {
      nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      nir_scalar lhs;
      unsigned shift = 0;
      if (alu->op == nir_op_ishl) {
         if (!nir_scalar_is_const(s1) || nir_scalar_is_const(s0))
            return false;
         shift = (unsigned)nir_scalar_as_uint(s1) & 31u;
         lhs = s0;
      } else {
         if (nir_scalar_is_const(s0) == nir_scalar_is_const(s1))
            return false;
         uint32_t stride = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(s0) ? s0 : s1);
         if (!util_is_power_of_two_nonzero(stride))
            return false;
         shift = (unsigned)(ffs(stride) - 1);
         lhs = nir_scalar_is_const(s0) ? s1 : s0;
      }
      if (shift == 0 || shift > 30)
         return false;

      const uint32_t low_mask = (1u << shift) - 1u;
      const uint32_t align_mask = ~low_mask;
      nir_scalar ushr_s = lhs;
      uint32_t add_k = 0;
      bool has_add = false;
      if (is_op(lhs, nir_op_iadd)) {
         nir_scalar a = nir_scalar_chase_alu_src(lhs, 0);
         nir_scalar c = nir_scalar_chase_alu_src(lhs, 1);
         if (nir_scalar_is_const(a) == nir_scalar_is_const(c))
            return false;
         add_k = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : c);
         ushr_s = nir_scalar_is_const(a) ? c : a;
         has_add = true;
      }
      if (!is_op(ushr_s, nir_op_ushr))
         return false;
      nir_scalar sh = nir_scalar_chase_alu_src(ushr_s, 1);
      if (!nir_scalar_is_const(sh) ||
          ((unsigned)nir_scalar_as_uint(sh) & 31u) != shift)
         return false;

      nir_scalar x = nir_scalar_chase_alu_src(ushr_s, 0);
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *base = m5_offset_bits_zero(x, low_mask, 12)
                         ? nir_mov_scalar(b, x)
                         : nir_iand_imm(b, nir_mov_scalar(b, x), align_mask);
      uint32_t byte_k = has_add ? (add_k << shift) : 0;
      nir_def *res = base;
      if (byte_k != 0) {
         res = nir_iadd_imm(b, base, byte_k);
         if (m5_offset_add_no_wrap_ex(b->shader, ranges,
                                      nir_get_scalar(base, 0), byte_k, 12))
            nir_instr_as_alu(nir_def_instr(res))->no_unsigned_wrap = true;
      }
      nir_def_replace(&alu->def, res);
      return true;
   }

   return false;
}

bool
hk_nir_lower_aligned_uadd_sat(nir_shader *nir)
{
   struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
   bool progress = nir_shader_alu_pass(nir, lower_aligned_uadd_sat_instr,
                                       nir_metadata_control_flow, ranges);
   _mesa_hash_table_destroy(ranges, NULL);
   return progress;
}

static bool
m5_bounded_offset_add_term(struct m5_bounded_offset *o, nir_scalar s,
                           uint32_t scale)
{
   if (!scale)
      return true;
   for (unsigned i = 0; i < o->n_terms; i++) {
      if (o->terms[i].def == s.def && o->terms[i].comp == s.comp) {
         o->scales[i] += scale;
         return true;
      }
   }
   if (o->n_terms == M5_OFFSET_MAX_TERMS)
      return false;
   o->terms[o->n_terms] = s;
   o->scales[o->n_terms++] = scale;
   return true;
}

static void
m5_bounded_offset_normalize(struct m5_bounded_offset *o)
{
   unsigned n = 0;
   for (unsigned i = 0; i < o->n_terms; i++) {
      if (o->scales[i]) {
         o->terms[n] = o->terms[i];
         o->scales[n++] = o->scales[i];
      }
   }
   o->n_terms = n;
   for (unsigned i = 1; i < n; i++) {
      for (unsigned j = i; j > 0; j--) {
         nir_scalar *a = &o->terms[j - 1], *b = &o->terms[j];
         if (a->def->index < b->def->index ||
             (a->def->index == b->def->index && a->comp <= b->comp))
            break;
         nir_scalar t = *a;
         *a = *b;
         *b = t;
         uint32_t u = o->scales[j - 1];
         o->scales[j - 1] = o->scales[j];
         o->scales[j] = u;
      }
   }
}

static bool
m5_bounded_offset_parse(struct m5_bounded_offset *o, nir_scalar s,
                        uint32_t mult, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      o->constant += mult * (uint32_t)nir_scalar_as_uint(s);
      return true;
   }
   if (depth && is_op(s, nir_op_iand)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) != nir_scalar_is_const(b)) {
         uint32_t mask = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
         nir_scalar other = nir_scalar_is_const(a) ? b : a;
         if (m5_offset_bits_zero(other, ~mask, depth))
            return m5_bounded_offset_parse(o, other, mult, depth - 1);
      }
   }
   if (depth && is_op(s, nir_op_iadd)) {
      struct m5_bounded_offset saved = *o;
      if (m5_bounded_offset_parse(o, nir_scalar_chase_alu_src(s, 0), mult, depth - 1) &&
          m5_bounded_offset_parse(o, nir_scalar_chase_alu_src(s, 1), mult, depth - 1))
         return true;
      *o = saved;
      return m5_bounded_offset_add_term(o, s, mult);
   }
   if (depth && is_op(s, nir_op_isub)) {
      struct m5_bounded_offset saved = *o;
      if (m5_bounded_offset_parse(o, nir_scalar_chase_alu_src(s, 0), mult, depth - 1) &&
          m5_bounded_offset_parse(o, nir_scalar_chase_alu_src(s, 1), -mult, depth - 1))
         return true;
      *o = saved;
      return m5_bounded_offset_add_term(o, s, mult);
   }
   if (depth && is_op(s, nir_op_ineg)) {
      struct m5_bounded_offset saved = *o;
      if (m5_bounded_offset_parse(o, nir_scalar_chase_alu_src(s, 0), -mult, depth - 1))
         return true;
      *o = saved;
      return m5_bounded_offset_add_term(o, s, mult);
   }
   if (depth && is_op(s, nir_op_ior)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) != nir_scalar_is_const(b)) {
         uint32_t k = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
         nir_scalar term = nir_scalar_is_const(a) ? b : a;
         if (m5_offset_bits_zero(term, k, depth)) {
            struct m5_bounded_offset saved = *o;
            o->constant += mult * k;
            if (m5_bounded_offset_parse(o, term, mult, depth - 1))
               return true;
            *o = saved;
            return m5_bounded_offset_add_term(o, s, mult);
         }
      }
   }
   if (depth && is_op(s, nir_op_ishl)) {
      nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(shift)) {
         unsigned bits = (unsigned)nir_scalar_as_uint(shift) & 31u;
         return m5_bounded_offset_parse(o, nir_scalar_chase_alu_src(s, 0),
                                        mult << bits, depth - 1);
      }
   }
   if (depth && (is_op(s, nir_op_amul) || is_op(s, nir_op_imul))) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) != nir_scalar_is_const(b)) {
         uint32_t k = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
         nir_scalar term = nir_scalar_is_const(a) ? b : a;
         return m5_bounded_offset_parse(o, term, mult * k, depth - 1);
      }
   }
   return m5_bounded_offset_add_term(o, s, mult);
}

static struct m5_bounded_offset
m5_bounded_offset(nir_scalar s, unsigned depth)
{
   struct m5_bounded_offset o = {.valid = true};
   if (!m5_bounded_offset_parse(&o, s, 1, depth)) {
      o = (struct m5_bounded_offset){
         .n_terms = 1,
         .terms = {s},
         .scales = {1},
         .constant = 0,
         .valid = true,
      };
   }
   m5_bounded_offset_normalize(&o);
   return o;
}

/* Extend m5_bounded_offset with top-level uadd_sat(base, const) chains, which
 * nir_lower_explicit_io emits for component offsets of 64bit_bounded_global.
 * Only peel uadd_sat at the top level (never under a shift or multiply) so the
 * unsaturated base SSA scalar can be recovered without subtracting from a
 * saturated value. */
static struct m5_bounded_offset
m5_peel_uadd_sat_offset(nir_scalar s, unsigned depth,
                        nir_scalar *unsat_base_out, uint32_t *sat_const_out)
{
   *unsat_base_out = s;
   *sat_const_out = 0;
   uint32_t sat_k = 0;
   nir_scalar cur = s;
   while (depth && is_op(cur, nir_op_uadd_sat)) {
      nir_scalar a = nir_scalar_chase_alu_src(cur, 0);
      nir_scalar b = nir_scalar_chase_alu_src(cur, 1);
      if (!nir_scalar_is_const(a) && !nir_scalar_is_const(b))
         break;
      uint32_t k = nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
      if (UINT32_MAX - sat_k < k)
         return (struct m5_bounded_offset){0};
      sat_k += k;
      cur = nir_scalar_is_const(a) ? b : a;
      depth--;
   }
   struct m5_bounded_offset v = m5_bounded_offset(cur, depth);
   if (!v.valid || UINT32_MAX - v.constant < sat_k)
      return (struct m5_bounded_offset){0};
   v.constant += sat_k;
   *unsat_base_out = cur;
   *sat_const_out = sat_k;
   return v;
}

/* Keep memory/control barriers intact even for readonly loads. */
static bool
m5_bounded_can_move(nir_instr *first, nir_instr *last)
{
   for (nir_instr *instr = nir_instr_next(first); instr != last;
        instr = nir_instr_next(instr)) {
      if (instr->type == nir_instr_type_intrinsic &&
          !nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr)))
         return false;
      if (instr->type == nir_instr_type_call || instr->type == nir_instr_type_jump)
         return false;
   }
   return true;
}

struct m5_word_read {
   nir_intrinsic_instr *load;
   /* The 64-bit base and, for a robust read, the descriptor's byte size. */
   nir_def *base, *bound;
   /* The read's 32-bit byte offset from base. */
   nir_def *offset_def;
   /* Unsaturated base scalar after peeling any top-level uadd_sat(base, k). */
   nir_scalar unsat_base;
   /* Constant part of unsat_base (offset.constant - sat_k). */
   uint32_t unsat_const;
   struct m5_bounded_offset offset;
};

static int
m5_word_read_cmp(const void *pa, const void *pb)
{
   const struct m5_word_read *a = pa, *b = pb;
   const nir_intrinsic_instr *x = a->load, *y = b->load;
#define M5_CMP(u, v) if ((u) != (v)) return (u) < (v) ? -1 : 1
   M5_CMP(x->intrinsic, y->intrinsic);
   M5_CMP(x->def.bit_size, y->def.bit_size);
   M5_CMP(a->base->index, b->base->index);
   M5_CMP(a->bound ? a->bound->index + 1 : 0, b->bound ? b->bound->index + 1 : 0);
   M5_CMP(nir_intrinsic_access(x), nir_intrinsic_access(y));
   int tcmp = m5_bounded_offset_cmp_terms(&a->offset, &b->offset);
   if (tcmp)
      return tcmp;
   M5_CMP(a->offset.constant, b->offset.constant);
   M5_CMP(a->unsat_const, b->unsat_const);
   M5_CMP(x->instr.index, y->instr.index);
#undef M5_CMP
   return 0;
}

/* Two reads in the same record have equal offsets for all inputs iff their
 * normalized unsaturated constant and peeled saturating increment both match.
 * Comparing only offset.constant would conflate uadd_sat(x, c) with iadd(x, c),
 * which diverge when x + c wraps 2^32. */
static bool
m5_word_reads_same_offset(const struct m5_word_read *a,
                          const struct m5_word_read *b)
{
   return a->offset.constant == b->offset.constant &&
          a->unsat_const == b->unsat_const;
}


static bool
m5_word_reads_same_record(const struct m5_word_read *a, const struct m5_word_read *b)
{
   return a->load->intrinsic == b->load->intrinsic &&
          a->load->def.bit_size == b->load->def.bit_size &&
          a->base == b->base &&
          a->bound == b->bound &&
          nir_intrinsic_access(a->load) == nir_intrinsic_access(b->load) &&
          m5_bounded_offset_same_terms(&a->offset, &b->offset);
}

static bool
m5_word_reads_adjacent(const struct m5_word_read *a, const struct m5_word_read *b)
{
   const uint32_t elem_B = a->load->def.bit_size / 8;
   return m5_word_reads_same_record(a, b) &&
          a->offset.constant <= UINT32_MAX - elem_B &&
          b->offset.constant == a->offset.constant + elem_B;
}

/* Prove that merging r[0..count-1] cannot diverge from separate scalar loads
 * due to 32-bit unsigned offset wrap before zero-extension to 64-bit:
 * - Unbounded descriptor-relative loads (load_global_constant_offset) have no
 *   bounds check and wrapping past 4 GiB is UB without robustness.
 * - Constant offsets: [c0, c0 + total_B - 1] <= UINT32_MAX (and c0 + total_B
 *   <= UINT32_MAX for bounded loads, matching scalar bounded lowering).
 * - Bounded loads sharing a common uadd_sat base (all lanes derived via
 *   uadd_sat(base, sat_k0 + j * elem_B) with sat_k0 + span <= UINT32_MAX):
 *   overflowing lanes saturate to UINT32_MAX (>= bound) and evaluate to zero
 *   on both the scalar and merged paths, even when base is unaligned.
 * - Low-bits or range-analysis no-wrap proof on r[0].unsat_base + span
 *   (covers aligned bases, record fields like 64*i + 40, multi-term offsets,
 *   loop induction phis, and masked/bounded offsets).
 * - Explicit iadd.nuw on the highest lane matching r[0] + span (or shared-base
 *   iadd.nuw(base, k0) and iadd.nuw(base, k0 + span)). */
/* Whether last_def == first_def + delta without 32-bit unsigned wrap, proved
 * directly from iadd.nuw provenance on first_def / last_def. */
static bool
m5_offset_pair_nuw_delta(nir_def *first_def, nir_def *last_def, uint32_t delta)
{
   if (delta == 0)
      return true;
   nir_scalar last = nir_scalar_resolved(last_def, 0);
   if (!is_op(last, nir_op_iadd) ||
       !nir_instr_as_alu(nir_def_instr(last.def))->no_unsigned_wrap)
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(last, 0);
   nir_scalar b = nir_scalar_chase_alu_src(last, 1);
   nir_scalar last_base;
   uint32_t last_k;
   if (nir_scalar_is_const(b)) {
      last_base = a;
      last_k = nir_scalar_as_uint(b);
   } else if (nir_scalar_is_const(a)) {
      last_base = b;
      last_k = nir_scalar_as_uint(a);
   } else {
      return false;
   }

   nir_scalar first = nir_scalar_resolved(first_def, 0);
   if (nir_scalar_equal(last_base, first) && last_k == delta)
      return true;

   if (is_op(first, nir_op_iadd) &&
       nir_instr_as_alu(nir_def_instr(first.def))->no_unsigned_wrap) {
      nir_scalar fa = nir_scalar_chase_alu_src(first, 0);
      nir_scalar fb = nir_scalar_chase_alu_src(first, 1);
      nir_scalar first_base;
      uint32_t first_k;
      if (nir_scalar_is_const(fb)) {
         first_base = fa;
         first_k = nir_scalar_as_uint(fb);
      } else if (nir_scalar_is_const(fa)) {
         first_base = fb;
         first_k = nir_scalar_as_uint(fa);
      } else {
         return false;
      }
      if (nir_scalar_equal(last_base, first_base) &&
          first_k <= UINT32_MAX - delta &&
          last_k == first_k + delta)
         return true;
   }
   return false;
}

static bool
m5_word_group_no_wrap(nir_shader *nir, struct hash_table *ranges,
                      const struct m5_word_read *r, unsigned count,
                      bool *same_sat_base_out)
{
   *same_sat_base_out = false;
   if (count <= 1 ||
       r[0].load->intrinsic == nir_intrinsic_load_global_constant_offset)
      return true;

   const uint32_t elem_B = r[0].load->def.bit_size / 8;
   const uint32_t c0 = r[0].offset.constant;
   const uint32_t span = elem_B * (count - 1);
   const uint32_t total_B = elem_B * count;
   const bool is_const = m5_offset_is_const(&r[0].offset);

   /* Constant-offset robust loads whose exclusive end exceeds UINT32_MAX
    * evaluate to zero in lower_load_global_constant_offset_instr(), whereas
    * merged loads saturate the end to UINT32_MAX (which passes if size is
    * UINT32_MAX). Keep overflowing constant lanes separate. */
   if (is_const) {
      if (r[0].bound)
         return c0 <= UINT32_MAX - total_B;
      return c0 <= UINT32_MAX - span;
   }

   if (r[0].bound) {
      const uint32_t sat_k0 = c0 - r[0].unsat_const;
      bool same_sat_base = sat_k0 <= UINT32_MAX - span;
      for (unsigned j = 1; same_sat_base && j < count; j++) {
         if (!nir_scalar_equal(r[j].unsat_base, r[0].unsat_base) ||
             r[j].unsat_const != r[0].unsat_const)
            same_sat_base = false;
      }
      if (same_sat_base) {
         *same_sat_base_out = true;
         return true;
      }
   }

   /* Reject mixing peeled uadd_sat offsets with wrapping arithmetic. */
   for (unsigned j = 0; j < count; j++) {
      if (r[j].offset.constant != r[j].unsat_const)
         return false;
   }

   if (m5_offset_add_no_wrap_ex(nir, ranges, r[0].unsat_base, span, 12))
      return true;

   /* Even without power-of-two alignment, if the highest lane's offset is
    * iadd.nuw(r[0].offset_def, span), or if r[0] and r[count - 1] are
    * iadd.nuw(base, k0) and iadd.nuw(base, k0 + span) on the same base, then
    * r[0].offset_def + span cannot wrap, and neither can any earlier lane. */
   return m5_offset_pair_nuw_delta(r[0].offset_def, r[count - 1].offset_def,
                                   span);
}

/* Match a 64-bit address base + u2u64(offset) with a 32-bit offset. */
static bool
m5_split_address(nir_def *addr, nir_def **base, nir_def **offset)
{
   nir_scalar s = nir_scalar_resolved(addr, 0);
   if (addr->bit_size != 64 || !is_op(s, nir_op_iadd))
      return false;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar u = nir_scalar_chase_alu_src(s, i);
      nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
      if (is_op(u, nir_op_u2u64) && other.def->num_components == 1) {
         nir_scalar off = nir_scalar_chase_alu_src(u, 0);
         if (off.def->bit_size == 32 && off.def->num_components == 1 &&
             !is_op(other, nir_op_u2u64)) {
            *base = other.def;
            *offset = off.def;
            return true;
         }
      }
   }
   return false;
}

static bool g16_load_is_mergeable(const nir_intrinsic_instr *in);
static bool g16_bounded_can_move(nir_instr *first, nir_instr *last, bool readonly);

static bool
m5_has_mergeable_buffer_words(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         unsigned count = 0;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            const unsigned bit_size = in->def.bit_size;
            if (in->num_components != 1 ||
                (bit_size != 8 && bit_size != 16 && bit_size != 32) ||
                !g16_load_is_mergeable(in))
               continue;
            const unsigned elem_B = bit_size / 8;
            switch (in->intrinsic) {
            case nir_intrinsic_load_global_bounded:
            case nir_intrinsic_load_global_constant_bounded:
            case nir_intrinsic_load_global_constant_offset:
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
               if (nir_intrinsic_align(in) >= elem_B && ++count >= 2)
                  return true;
               break;
            default:
               break;
            }
         }
      }
   }
   return false;
}

struct m5_word_replace {
   nir_intrinsic_instr *load;
   nir_def *word;
};

/* Load the words of a robust uniform buffer read at constant offsets
 * r[g..g_end) through the aligned 16-byte windows that hold them.
 *
 * Merging each block's run of words on its own gives the blocks of an
 * unrolled loop different loads of the same words: a different first word or
 * width in each block. nir_opt_preamble shares only equal loads, so every copy
 * takes its own uniform slots, and the words that no longer fit are held in
 * registers by the main program. Every read of a window is the same load, so
 * the preamble keeps one copy of it.
 *
 * Each word keeps its own exact check against the descriptor's byte size, and
 * soft fault covers the window's unread words. */
static bool
m5_load_uniform_windows(struct m5_word_read *r, unsigned g, unsigned g_end,
                        struct util_dynarray *replacements)
{
   bool progress = false;
   for (unsigned i = g; i < g_end;) {
      const uint32_t window = r[i].offset.constant & ~15u;
      unsigned j = i, first = i, last = i;
      bool words = true;
      while (j < g_end && (r[j].offset.constant & ~15u) == window) {
         words &= (r[j].offset.constant & 3) == 0;
         if (r[j].load->instr.index < r[first].load->instr.index)
            first = j;
         if (r[j].load->instr.index > r[last].load->instr.index)
            last = j;
         j++;
      }

      /* The window's last word must end within 32 bits like the reads. */
      if (!words || window > UINT32_MAX - 16 ||
          (first != last &&
           !m5_bounded_can_move(&r[first].load->instr, &r[last].load->instr))) {
         i = j;
         continue;
      }

      nir_intrinsic_instr *low = r[i].load;
      nir_builder b = nir_builder_at(nir_before_instr(&r[first].load->instr));
      nir_def *addr =
         nir_iadd(&b, r[i].base, nir_u2u64(&b, nir_imm_int(&b, window)));
      nir_def *v = nir_load_global_constant(
         &b, 4, 32, addr,
         .align_mul = nir_intrinsic_align_mul(low) >= 16 ? 16 : 4,
         .access = nir_intrinsic_access(low) | ACCESS_NON_WRITEABLE |
                   ACCESS_CAN_REORDER);

      for (unsigned k = i; k < j; k++) {
         const uint32_t offset = r[k].offset.constant;
         nir_def *word = nir_channel(&b, v, (offset - window) / 4);
         word = nir_bounds_agx(&b, word, nir_imm_int(&b, offset + 4),
                               r[k].bound);
         struct m5_word_replace rep = {
            .load = r[k].load,
            .word = word,
         };
         util_dynarray_append(replacements, rep);
      }
      progress = true;
      i = j;
   }
   return progress;
}

/* Whether adding `delta` to r's 32-bit offset cannot wrap 2^32. */
static bool
m5_word_read_delta_no_wrap(nir_shader *nir, struct hash_table *ranges,
                           const struct m5_word_read *r,
                           const struct m5_word_read *other, uint32_t delta)
{
   if (delta == 0)
      return true;
   if (m5_offset_is_const(&r->offset))
      return r->offset.constant <= UINT32_MAX - delta;
   if (m5_offset_add_no_wrap_ex(nir, ranges, r->unsat_base, delta, 12))
      return true;
   if (other && m5_offset_pair_nuw_delta(r->offset_def, other->offset_def, delta))
      return true;
   return false;
}

static void
g16_choose_load_shape(unsigned elem_bits, unsigned align, unsigned *count_inout,
                      unsigned *load_bits_out, unsigned *load_comps_out);
static void
g16_unpack_elements(nir_builder *b, nir_def *v, unsigned load_bits,
                    unsigned elem_bits, unsigned count, nir_def **out);
static nir_def *
g16_emit_global_load(nir_builder *b, bool constant, unsigned comps,
                     unsigned bit_size, nir_def *addr, unsigned align_mul,
                     unsigned align_offset, enum gl_access_qualifier access);

/* Merge consecutive 8-, 16-, or 32-bit reads (up to 16 B) of one record (one
 * base, size, bit size and offset term) into a single vector load.
 *
 * Buffer reads address base + u2u64(offset) with a 32-bit offset. Unbounded
 * descriptor-relative reads (load_global_constant_offset) have undefined
 * behavior if a 32-bit offset wraps past 4 GiB; robust reads and raw physical
 * load_global / load_global_constant require a proof (m5_word_group_no_wrap)
 * that start + elem_B * j cannot wrap 2^32 for any lane j < count, so every
 * lane's 64-bit address and exclusive-end check
 *
 *    lane j at X: bounds_check(elem_j, elem_B * (j + 1), usub_sat(size, X))
 *
 * are exact matches for (uint64_t)X + elem_B * (j + 1) <= size for every
 * 32-bit X and size (including size == UINT32_MAX), sharing one
 * remaining-bytes computation across the merged elements instead of per-element
 * uadd_sat. When subsequent units in the same record stay within 255 bytes of
 * x_min without wrapping, they reuse usub_sat(size, x_min) too.
 *
 * Robust 32-bit uniform buffer reads at constant offsets reach this pass as
 * single words too: the vectorizer cannot prove that their offsets do not wrap.
 * Their windows are fixed instead of following each block's reads
 * (m5_load_uniform_windows). */
bool
hk_nir_merge_buffer_words(nir_shader *nir)
{
   bool any = false;
   struct util_dynarray reads, dup_replacements, replacements;
   util_dynarray_init(&reads, NULL);
   util_dynarray_init(&dup_replacements, NULL);
   util_dynarray_init(&replacements, NULL);
   struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_function_impl(impl, nir) {
      bool progress = false;
      nir_index_ssa_defs(impl);
      nir_index_instrs(impl);
      nir_foreach_block(block, impl) {
         util_dynarray_clear(&reads);
         util_dynarray_clear(&dup_replacements);
         util_dynarray_clear(&replacements);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            const unsigned bit_size = in->def.bit_size;
            if (in->num_components != 1 ||
                (bit_size != 8 && bit_size != 16 && bit_size != 32) ||
                !g16_load_is_mergeable(in))
               continue;
            const unsigned elem_B = bit_size / 8;
            struct m5_word_read r = {.load = in};
            switch (in->intrinsic) {
            case nir_intrinsic_load_global_bounded:
            case nir_intrinsic_load_global_constant_bounded:
               r.bound = in->src[2].ssa;
               FALLTHROUGH;
            case nir_intrinsic_load_global_constant_offset:
               r.base = in->src[0].ssa;
               r.offset_def = in->src[1].ssa;
               break;
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
               if (!m5_split_address(in->src[0].ssa, &r.base, &r.offset_def))
                  continue;
               break;
            default:
               continue;
            }
            if (nir_intrinsic_align(in) < elem_B ||
                r.offset_def->bit_size != 32 ||
                (r.bound && r.bound->bit_size != 32))
               continue;
            if (r.bound) {
               uint32_t sat_k = 0;
               r.offset = m5_peel_uadd_sat_offset(
                  nir_scalar_resolved(r.offset_def, 0), 12, &r.unsat_base,
                  &sat_k);
               if (r.offset.valid && r.offset.constant >= sat_k) {
                  r.unsat_const = r.offset.constant - sat_k;
                  util_dynarray_append(&reads, r);
               }
            } else {
               r.unsat_base = nir_scalar_resolved(r.offset_def, 0);
               r.offset = m5_bounded_offset(r.unsat_base, 12);
               if (r.offset.valid) {
                  r.unsat_const = r.offset.constant;
                  util_dynarray_append(&reads, r);
               }
            }
         }

         unsigned n = util_dynarray_num_elements(&reads, struct m5_word_read);
         if (n < 2)
            continue;
         struct m5_word_read *r = reads.data;
         qsort(r, n, sizeof(*r), m5_word_read_cmp);

         for (unsigned g = 0; g < n;) {
            /* The reads of one record: one base, size, bit size and offset terms. */
            unsigned g_end = g + 1;
            while (g_end < n && m5_word_reads_same_record(&r[g], &r[g_end]))
               g_end++;

            const unsigned bit_size = r[g].load->def.bit_size;
            const unsigned elem_B = bit_size / 8;
            const bool grp_constant =
               r[g].load->intrinsic == nir_intrinsic_load_global_constant ||
               r[g].load->intrinsic == nir_intrinsic_load_global_constant_offset ||
               r[g].load->intrinsic == nir_intrinsic_load_global_constant_bounded;
            const bool grp_readonly =
               grp_constant ||
               (nir_intrinsic_access(r[g].load) & ACCESS_NON_WRITEABLE) != 0;

            /* Deduplicate identical loads at the same offset in this record so
             * redundant reads vanish and never fragment adjacent runs. */
            unsigned ug_end = g;
            for (unsigned i = g; i < g_end;) {
               unsigned dup_end = i + 1;
               while (dup_end < g_end &&
                      m5_word_reads_same_offset(&r[i], &r[dup_end]))
                  dup_end++;
               if (dup_end - i == 1) {
                  r[ug_end++] = r[i];
                  i = dup_end;
                  continue;
               }
               unsigned first = i;
               for (unsigned j = i + 1; j < dup_end; j++) {
                  if (r[j].load->instr.index < r[first].load->instr.index)
                     first = j;
               }
               r[ug_end++] = r[first];
               for (unsigned j = i; j < dup_end; j++) {
                  if (j == first)
                     continue;
                  if (g16_bounded_can_move(&r[first].load->instr,
                                           &r[j].load->instr, grp_readonly)) {
                     struct m5_word_replace drep = {
                        .load = r[j].load,
                        .word = &r[first].load->def,
                     };
                     util_dynarray_append(&dup_replacements, drep);
                     progress = true;
                  } else {
                     r[ug_end++] = r[j];
                  }
               }
               i = dup_end;
            }

            if (bit_size == 32 && r[g].bound && m5_offset_is_const(&r[g].offset) &&
                r[g].load->intrinsic == nir_intrinsic_load_global_constant_bounded) {
               progress |= m5_load_uniform_windows(r, g, ug_end, &replacements);
               g = g_end;
               continue;
            }

            for (unsigned cg = g; cg < ug_end;) {
               /* Split the record into loads of up to 16 consecutive bytes. */
               struct {
                  unsigned start, count;
                  bool same_sat_base;
               } units[64];
               unsigned nr_units = 0;
               for (unsigned i = cg; i < ug_end && nr_units < ARRAY_SIZE(units);) {
                  const unsigned align = nir_intrinsic_align(r[i].load);
                  unsigned max_count = 4;
                  if (bit_size == 16)
                     max_count = align >= 4 ? 8 : 4;
                  else if (bit_size == 8)
                     max_count = align >= 4 ? 16 : (align >= 2 ? 8 : 4);

                  unsigned count = 1;
                  while (i + count < ug_end && count < max_count &&
                         m5_word_reads_adjacent(&r[i + count - 1], &r[i + count]))
                     count++;

                  unsigned load_bits = bit_size, load_comps = 1;
                  if (count > 1)
                     g16_choose_load_shape(bit_size, align, &count, &load_bits,
                                           &load_comps);

                  bool same_sat_base = false;
                  while (count > 1) {
                     unsigned first = i, last = i;
                     for (unsigned j = i + 1; j < i + count; j++) {
                        if (r[j].load->instr.index < r[first].load->instr.index)
                           first = j;
                        if (r[j].load->instr.index > r[last].load->instr.index)
                           last = j;
                     }
                     if (m5_word_group_no_wrap(nir, ranges, &r[i], count,
                                               &same_sat_base) &&
                         g16_bounded_can_move(&r[first].load->instr,
                                              &r[last].load->instr,
                                              grp_readonly))
                        break;
                     same_sat_base = false;
                     count--;
                     if (count > 1)
                        g16_choose_load_shape(bit_size, align, &count,
                                              &load_bits, &load_comps);
                  }
                  units[nr_units].start = i;
                  units[nr_units].count = count;
                  units[nr_units].same_sat_base = count > 1 && same_sat_base;
                  nr_units++;
                  i += count;
               }
               const unsigned covered_end =
                  units[nr_units - 1].start + units[nr_units - 1].count;

               const bool is_const = m5_offset_is_const(&r[units[0].start].offset);
               const bool has_bound = r[units[0].start].bound != NULL;

               /* Partition units[0..nr_units) into greedy <=255-byte windows
                * that share a single remaining-bytes computation
                * rem = usub_sat(bound, x_anchor) whenever the window contains
                * at least one merged vector unit (including scalar units
                * preceding the first merged pair and additional windows past
                * 255 bytes). Purely scalar windows are left as
                * load_global_bounded so soft-fault lowering can hoist the
                * uniform usub_sat(bound, elem_B - 1) limit into the preamble. */
               struct {
                  unsigned anchor;
                  unsigned earliest;
                  unsigned users;
                  bool has_merged;
                  nir_def *rem;
               } wins[ARRAY_SIZE(units)];
               int8_t unit_win[ARRAY_SIZE(units)];
               memset(unit_win, -1, sizeof(unit_win));
               unsigned nr_wins = 0;

               if (has_bound && !is_const) {
                  for (unsigned w0 = 0; w0 < nr_units; w0++) {
                     if (unit_win[w0] >= 0)
                        continue;
                     const unsigned anc = units[w0].start;
                     const uint32_t sat_k_anc =
                        r[anc].offset.constant - r[anc].unsat_const;
                     unsigned w_idx = nr_wins;
                     wins[w_idx].anchor = anc;
                     wins[w_idx].earliest = anc;
                     wins[w_idx].users = 0;
                     wins[w_idx].has_merged = false;
                     wins[w_idx].rem = NULL;

                     for (unsigned u = w0; u < nr_units; u++) {
                        if (unit_win[u] >= 0)
                           continue;
                        const unsigned i = units[u].start, count = units[u].count;
                        const uint32_t delta =
                           r[i].offset.constant - r[anc].offset.constant;
                        if (delta > 255u - elem_B * count)
                           break;
                        bool share = false;
                        if (u == w0) {
                           share = true;
                        } else if (units[u].same_sat_base ||
                                   (count == 1 &&
                                    r[i].offset.constant != r[i].unsat_const)) {
                           share =
                              nir_scalar_equal(r[i].unsat_base, r[anc].unsat_base) &&
                              r[i].unsat_const == r[anc].unsat_const;
                        } else if (sat_k_anc == 0 &&
                                   r[i].offset.constant == r[i].unsat_const) {
                           share = m5_word_read_delta_no_wrap(nir, ranges,
                                                              &r[anc], &r[i],
                                                              delta);
                        }
                        if (share) {
                           unit_win[u] = (int8_t)w_idx;
                           for (unsigned j = i; j < i + count; j++) {
                              if (wins[w_idx].users == 0 && j == i)
                                 wins[w_idx].earliest = j;
                              else if (r[j].load->instr.index <
                                       r[wins[w_idx].earliest].load->instr.index)
                                 wins[w_idx].earliest = j;
                           }
                           wins[w_idx].users++;
                           if (count > 1)
                              wins[w_idx].has_merged = true;
                        }
                     }
                     if (wins[w_idx].users >= 2 && wins[w_idx].has_merged) {
                        nr_wins++;
                     } else {
                        for (unsigned u = w0; u < nr_units; u++) {
                           if (unit_win[u] == (int8_t)w_idx)
                              unit_win[u] = -1;
                        }
                     }
                  }
               }

               bool any_unit_work = nr_wins > 0;
               for (unsigned u = 0; !any_unit_work && u < nr_units; u++) {
                  if (units[u].count > 1)
                     any_unit_work = true;
               }
               if (!any_unit_work) {
                  cg = covered_end;
                  continue;
               }

               for (unsigned w = 0; w < nr_wins; w++) {
                  const unsigned anc = wins[w].anchor;
                  const unsigned earliest = wins[w].earliest;
                  const uint32_t sat_k_anc =
                     r[anc].offset.constant - r[anc].unsat_const;
                  nir_builder wb = nir_builder_at(
                     nir_before_instr(&r[earliest].load->instr));
                  nir_def *x_min = nir_mov_scalar(&wb, r[earliest].unsat_base);
                  if (!nir_scalar_equal(r[earliest].unsat_base,
                                        r[anc].unsat_base)) {
                     const uint32_t adj = (uint32_t)(r[anc].unsat_const -
                                                     r[earliest].unsat_const);
                     if (adj)
                        x_min = nir_iadd_imm(&wb, x_min, adj);
                  }
                  if (sat_k_anc)
                     x_min = nir_uadd_sat(&wb, x_min, nir_imm_int(&wb, sat_k_anc));
                  wins[w].rem = nir_usub_sat(&wb, r[anc].bound, x_min);
               }

               for (unsigned u = 0; u < nr_units; u++) {
                  const unsigned i = units[u].start;
                  unsigned count = units[u].count;
                  const int8_t w = unit_win[u];
                  if (count < 2 && w < 0)
                     continue;

                  unsigned first = i;
                  for (unsigned j = i + 1; j < i + count; j++) {
                     if (r[j].load->instr.index < r[first].load->instr.index)
                        first = j;
                  }
                  nir_builder b = nir_builder_at(
                     nir_before_instr(&r[first].load->instr));

                  nir_intrinsic_instr *low = r[i].load;
                  const unsigned align_mul = nir_intrinsic_align_mul(low);
                  const unsigned align_offset = nir_intrinsic_align_offset(low);
                  const unsigned align = nir_intrinsic_align(low);
                  enum gl_access_qualifier access = nir_intrinsic_access(low);
                  const bool constant =
                     low->intrinsic == nir_intrinsic_load_global_constant ||
                     low->intrinsic == nir_intrinsic_load_global_constant_offset ||
                     low->intrinsic == nir_intrinsic_load_global_constant_bounded;
                  if (r[i].bound && constant)
                     access |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

                  unsigned load_bits = bit_size, load_comps = count;
                  if (count > 1) {
                     g16_choose_load_shape(bit_size, align, &count, &load_bits,
                                           &load_comps);
                     assert(count == units[u].count);
                  }

                  nir_def *x;
                  if (is_const) {
                     x = nir_imm_int(&b, r[i].offset.constant);
                  } else if (units[u].same_sat_base) {
                     const uint32_t sat_k0 =
                        r[i].offset.constant - r[i].unsat_const;
                     nir_def *base_off = nir_mov_scalar(&b, r[first].unsat_base);
                     x = sat_k0
                            ? nir_uadd_sat(&b, base_off, nir_imm_int(&b, sat_k0))
                            : base_off;
                  } else if (count == 1) {
                     x = r[i].offset_def;
                  } else {
                     const uint32_t adj = (uint32_t)(r[i].offset.constant -
                                                     r[first].offset.constant);
                     x = adj ? nir_iadd_imm(&b, r[first].offset_def, adj)
                             : r[first].offset_def;
                  }
                  nir_def *addr = nir_iadd(&b, r[i].base, nir_u2u64(&b, x));
                  nir_def *v = g16_emit_global_load(&b, constant, load_comps,
                                                    load_bits, addr, align_mul,
                                                    align_offset, access);
                  nir_def *elems[16];
                  g16_unpack_elements(&b, v, load_bits, bit_size, count, elems);

                  nir_def *rem = NULL;
                  uint32_t rem_base = 0;
                  if (r[i].bound && !is_const) {
                     if (w >= 0 && wins[w].rem) {
                        rem = wins[w].rem;
                        rem_base =
                           r[i].offset.constant - r[wins[w].anchor].offset.constant;
                     } else {
                        rem = nir_usub_sat(&b, r[i].bound, x);
                     }
                  }
                  for (unsigned j = 0; j < count; j++) {
                     nir_def *val = elems[j];
                     if (rem) {
                        val = bounds_check(
                           &b, val, nir_imm_int(&b, rem_base + elem_B * (j + 1)),
                           rem);
                     } else if (r[i].bound) {
                        val = bounds_check(
                           &b, val,
                           nir_imm_int(&b, r[i].offset.constant + elem_B * (j + 1)),
                           r[i].bound);
                     }
                     struct m5_word_replace rep = {
                        .load = r[i + j].load,
                        .word = val,
                     };
                     util_dynarray_append(&replacements, rep);
                  }
               }
               progress = true;
               cg = covered_end;
            }
            g = g_end;
         }
         /* Apply duplicate-load replacements first, then merged-load
          * replacements so all uses of deduplicated reads forward cleanly to
          * the merged vector element when their anchor was merged. */
         util_dynarray_foreach(&dup_replacements, struct m5_word_replace, rep) {
            nir_def_replace(&rep->load->def, rep->word);
         }
         util_dynarray_foreach(&replacements, struct m5_word_replace, rep) {
            nir_def_replace(&rep->load->def, rep->word);
         }
      }
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   _mesa_hash_table_destroy(ranges, NULL);
   util_dynarray_fini(&replacements);
   util_dynarray_fini(&dup_replacements);
   util_dynarray_fini(&reads);
   return any;
}

struct g16_word_read {
   struct m5_word_read w;
   /* Original 32-bit offset SSA def before peeling any outer uadd_sat. */
   nir_def *raw_offset_def;
   /* Constant part of w.offset_def (after peeling outer uadd_sat). */
   uint32_t unsat_const;
};

static int
g16_bounded_read_cmp(const void *pa, const void *pb)
{
   const struct g16_word_read *ga = pa, *gb = pb;
   const struct m5_word_read *a = &ga->w, *b = &gb->w;
   const nir_intrinsic_instr *x = a->load, *y = b->load;
#define G16_CMP(u, v) if ((u) != (v)) return (u) < (v) ? -1 : 1
   G16_CMP(x->intrinsic, y->intrinsic);
   G16_CMP(x->def.bit_size, y->def.bit_size);
   G16_CMP(a->base->index, b->base->index);
   G16_CMP(a->bound ? a->bound->index + 1 : 0, b->bound ? b->bound->index + 1 : 0);
   G16_CMP(nir_intrinsic_access(x), nir_intrinsic_access(y));
   int tcmp = m5_bounded_offset_cmp_terms(&a->offset, &b->offset);
   if (tcmp)
      return tcmp;
   G16_CMP(a->offset.constant, b->offset.constant);
   G16_CMP(x->instr.index, y->instr.index);
#undef G16_CMP
   return 0;
}

static bool
g16_bounded_reads_same_record(const struct g16_word_read *a,
                              const struct g16_word_read *b)
{
   return a->w.load->def.bit_size == b->w.load->def.bit_size &&
          m5_word_reads_same_record(&a->w, &b->w);
}

static bool
g16_bounded_reads_adjacent(const struct g16_word_read *a,
                           const struct g16_word_read *b)
{
   const uint32_t elem_B = a->w.load->def.bit_size / 8;
   return g16_bounded_reads_same_record(a, b) &&
          a->w.offset.constant <= UINT32_MAX - elem_B &&
          b->w.offset.constant == a->w.offset.constant + elem_B;
}

static void
g16_choose_load_shape(unsigned elem_bits, unsigned align, unsigned *count_inout,
                      unsigned *load_bits_out, unsigned *load_comps_out)
{
   unsigned count = *count_inout;
   if (elem_bits == 32) {
      count = MIN2(count, 4);
      *load_bits_out = 32;
      *load_comps_out = count;
   } else if (elem_bits == 16) {
      if (align >= 4 && count >= 8) {
         count = 8;
         *load_bits_out = 32;
         *load_comps_out = 4;
      } else if (align >= 4 && count >= 6) {
         count = 6;
         *load_bits_out = 32;
         *load_comps_out = 3;
      } else {
         count = MIN2(count, 4);
         *load_bits_out = 16;
         *load_comps_out = count;
      }
   } else {
      assert(elem_bits == 8);
      if (align >= 4 && count >= 16) {
         count = 16;
         *load_bits_out = 32;
         *load_comps_out = 4;
      } else if (align >= 4 && count >= 12) {
         count = 12;
         *load_bits_out = 32;
         *load_comps_out = 3;
      } else if (align >= 4 && count >= 8) {
         count = 8;
         *load_bits_out = 32;
         *load_comps_out = 2;
      } else if (align >= 2 && count >= 8) {
         count = 8;
         *load_bits_out = 16;
         *load_comps_out = 4;
      } else if (align >= 4 && count >= 4) {
         count = 4;
         *load_bits_out = 32;
         *load_comps_out = 1;
      } else {
         count = MIN2(count, 4);
         *load_bits_out = 8;
         *load_comps_out = count;
      }
   }
   *count_inout = count;
}

static void
g16_unpack_elements(nir_builder *b, nir_def *v, unsigned load_bits,
                    unsigned elem_bits, unsigned count, nir_def **out)
{
   if (load_bits == elem_bits) {
      for (unsigned j = 0; j < count; j++)
         out[j] = nir_channel(b, v, j);
      return;
   }

   const unsigned ratio = load_bits / elem_bits;
   const unsigned comps = count / ratio;
   for (unsigned c = 0; c < comps; c++) {
      nir_def *word = nir_channel(b, v, c);
      if (load_bits == 32 && elem_bits == 16) {
         out[2 * c + 0] = nir_unpack_32_2x16_split_x(b, word);
         out[2 * c + 1] = nir_unpack_32_2x16_split_y(b, word);
      } else {
         for (unsigned k = 0; k < ratio; k++) {
            nir_def *shifted = k ? nir_ushr_imm(b, word, k * elem_bits) : word;
            out[c * ratio + k] =
               elem_bits == 8 ? nir_u2u8(b, shifted) : nir_u2u16(b, shifted);
         }
      }
   }
}

static nir_def *
g16_emit_global_load(nir_builder *b, bool constant, unsigned comps,
                     unsigned bit_size, nir_def *addr, unsigned align_mul,
                     unsigned align_offset, enum gl_access_qualifier access)
{
   return constant
      ? nir_load_global_constant(b, comps, bit_size, addr,
                                 .align_mul = align_mul,
                                 .align_offset = align_offset, .access = access)
      : nir_load_global(b, comps, bit_size, addr,
                        .align_mul = align_mul,
                        .align_offset = align_offset, .access = access);
}

static nir_def *
bound_offset(nir_builder *b, nir_def *valid, nir_scalar offset,
             unsigned load_size);

/*
 * Targets without DRM_ASAHI_FEATURE_SOFT_FAULTS: merge adjacent scalar buffer
 * loads (8-, 16-, and 32-bit, up to 16 B) that nir_lower_explicit_io scalarized
 * for bounded global addressing or whose offsets only became adjacent after CSE
 * and algebraic optimization.
 *
 * Fault-safety without soft faults (100% branchless):
 * - Unbounded loads: emit one vector load at base + u2u64(x).
 * - Bounded loads where only nullDescriptor requires bounds checking
 *   (robustness == DISABLED): check whole_valid = (x < usub_sat(bound, total_B - 1))
 *   once and redirect out-of-bounds loads to AGX_ZERO_PAGE_ADDRESS. Every byte
 *   read on the valid path lies strictly in [base, base + bound).
 * - Bounded loads under robustBufferAccess / robustBufferAccess2: without soft
 *   faults we enforce minStorageBufferOffsetAlignment = 16 and
 *   minUniformBufferOffsetAlignment = 64, and every buffer BO is mapped in
 *   16 KiB UAT pages. When total_B is a power of two <= 16 and x is statically
 *   proven aligned to total_B (whenever x < bound), [base + x, base + x + total_B)
 *   lies wholly within one mapped 16 KiB page. We check any_valid = (x < bound)
 *   once, redirect OOB to AGX_ZERO_PAGE_ADDRESS, and mask each element
 *   branchlessly against rem = usub_sat(bound, x). Non-page-aligned runs are
 *   trimmed to the largest page-safe power-of-two width (or left scalar), so no
 *   merged load can ever cross an unmapped page.
 */
static struct m5_bounded_offset
g16_bounded_offset(nir_scalar s, unsigned depth, nir_def **unsat_base_out,
                   uint32_t *sat_const_out)
{
   *unsat_base_out = s.def;
   *sat_const_out = 0;
   uint32_t sat_k = 0;
   nir_scalar cur = s;
   while (depth && is_op(cur, nir_op_uadd_sat)) {
      nir_scalar a = nir_scalar_chase_alu_src(cur, 0);
      nir_scalar b = nir_scalar_chase_alu_src(cur, 1);
      if (!nir_scalar_is_const(a) && !nir_scalar_is_const(b))
         break;
      uint32_t k = nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
      if (UINT32_MAX - sat_k < k)
         return (struct m5_bounded_offset){0};
      sat_k += k;
      cur = nir_scalar_is_const(a) ? b : a;
      depth--;
   }
   struct m5_bounded_offset v = m5_bounded_offset(cur, depth);
   if (!v.valid || UINT32_MAX - v.constant < sat_k)
      return (struct m5_bounded_offset){0};
   v.constant += sat_k;
   if (cur.def->num_components == 1) {
      *unsat_base_out = cur.def;
      *sat_const_out = sat_k;
   } else if (sat_k) {
      /* Cannot recover scalar unsaturated base cleanly; reject saturated. */
      return (struct m5_bounded_offset){0};
   }
   return v;
}

static bool
g16_load_is_mergeable(const nir_intrinsic_instr *in)
{
   if (!nir_intrinsic_has_access(in))
      return false;
   const enum gl_access_qualifier access = nir_intrinsic_access(in);
   if (access & (ACCESS_VOLATILE | ACCESS_COHERENT))
      return false;
   return true;
}

static bool
g16_offset_aligned(nir_scalar s, uint32_t mask, unsigned depth,
                   bool allow_uadd_sat)
{
   if (!mask)
      return true;
   if (!depth || s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s))
      return (nir_scalar_as_uint(s) & mask) == 0;
   /* Simple 2-source loop induction phi: phi(init, iadd(phi, step)).
    * By induction, if init and step are both multiples of (mask + 1), every
    * iteration value is a multiple of (mask + 1). */
   nir_instr *parent = nir_def_instr(s.def);
   if (parent->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(parent);
      if (exec_list_length(&phi->srcs) == 2 && s.def->num_components == 1) {
         nir_def *srcs[2];
         unsigned idx = 0;
         nir_foreach_phi_src(ps, phi)
            srcs[idx++] = ps->src.ssa;
         for (unsigned i = 0; i < 2; i++) {
            nir_scalar init = nir_scalar_resolved(srcs[i], 0);
            nir_scalar step_expr = nir_scalar_resolved(srcs[1 - i], 0);
            if (!is_op(step_expr, nir_op_iadd))
               continue;
            nir_scalar a = nir_scalar_chase_alu_src(step_expr, 0);
            nir_scalar b = nir_scalar_chase_alu_src(step_expr, 1);
            nir_scalar step;
            if (a.def == s.def)
               step = b;
            else if (b.def == s.def)
               step = a;
            else
               continue;
            if (g16_offset_aligned(init, mask, depth - 1, false) &&
                g16_offset_aligned(step, mask, depth - 1, false))
               return true;
         }
      }
      return false;
   }
   /* When the bound-tested expression satisfies s < bound <= UINT32_MAX,
    * uadd_sat(a, k) did not saturate, so s == a + k and a <= s < UINT32_MAX.
    * Only propagate allow_uadd_sat across value-preserving / monotone-upper
    * forms (uadd_sat, mov, bcsel); never into wrapping or transforming ops
    * where a saturated inner uadd_sat (UINT32_MAX) could wrap back below bound. */
   if (allow_uadd_sat && is_op(s, nir_op_uadd_sat)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) || nir_scalar_is_const(b)) {
         uint32_t k = nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
         if (k & mask)
            return false;
         return g16_offset_aligned(nir_scalar_is_const(a) ? b : a,
                                   mask, depth - 1, true);
      }
      return false;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_mov)
      return g16_offset_aligned(nir_scalar_chase_alu_src(s, 0), mask,
                                depth - 1, allow_uadd_sat);
   nir_scalar x = nir_scalar_chase_alu_src(s, 0);
   nir_scalar y;
   switch (op) {
   case nir_op_iadd: case nir_op_isub: case nir_op_ior: case nir_op_ixor:
      y = nir_scalar_chase_alu_src(s, 1);
      return g16_offset_aligned(x, mask, depth - 1, false) &&
             g16_offset_aligned(y, mask, depth - 1, false);
   case nir_op_imul: case nir_op_amul:
      y = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(y)) {
         uint32_t k = nir_scalar_as_uint(y);
         return k == 0 ||
                g16_offset_aligned(x, mask >> (ffs(k) - 1), depth - 1, false);
      }
      if (nir_scalar_is_const(x)) {
         uint32_t k = nir_scalar_as_uint(x);
         return k == 0 ||
                g16_offset_aligned(y, mask >> (ffs(k) - 1), depth - 1, false);
      }
      return g16_offset_aligned(x, mask, depth - 1, false) ||
             g16_offset_aligned(y, mask, depth - 1, false);
   case nir_op_iand:
      y = nir_scalar_chase_alu_src(s, 1);
      return g16_offset_aligned(x, mask, depth - 1, false) ||
             g16_offset_aligned(y, mask, depth - 1, false);
   case nir_op_ishl:
      y = nir_scalar_chase_alu_src(s, 1);
      return nir_scalar_is_const(y) &&
             g16_offset_aligned(x, mask >> (nir_scalar_as_uint(y) & 31),
                                depth - 1, false);
   case nir_op_ushr: {
      y = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(y))
         return false;
      unsigned shift = nir_scalar_as_uint(y) & 31;
      if (shift >= 32 || (mask << shift) >> shift != mask)
         return false;
      uint32_t wide_mask = (mask << shift) | ((1u << shift) - 1u);
      return g16_offset_aligned(x, wide_mask, depth - 1, false);
   }
   case nir_op_bcsel:
      return g16_offset_aligned(nir_scalar_chase_alu_src(s, 1), mask,
                                depth - 1, allow_uadd_sat) &&
             g16_offset_aligned(nir_scalar_chase_alu_src(s, 2), mask,
                                depth - 1, allow_uadd_sat);
   default:
      return false;
   }
}

static bool
g16_offset_aligned_in_bounds(nir_scalar s, uint32_t mask, unsigned depth)
{
   return g16_offset_aligned(s, mask, depth, true);
}

static bool
g16_bounded_can_move(nir_instr *first, nir_instr *last, bool readonly)
{
   for (nir_instr *instr = nir_instr_next(first); instr != last;
        instr = nir_instr_next(instr)) {
      if (instr->type == nir_instr_type_call || instr->type == nir_instr_type_jump)
         return false;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (nir_intrinsic_infos[in->intrinsic].flags &
             NIR_INTRINSIC_CAN_ELIMINATE) {
            if (nir_intrinsic_has_access(in) &&
                (nir_intrinsic_access(in) & (ACCESS_VOLATILE | ACCESS_COHERENT)))
               return false;
            continue;
         }
         /* Disjoint address spaces (shared, local temps, scratch) cannot alias
          * global/SSBO buffer loads. */
         if (in->intrinsic == nir_intrinsic_store_deref) {
            nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
            if (deref &&
                !(deref->modes & ~(nir_var_mem_shared | nir_var_function_temp |
                                   nir_var_shader_temp)))
               continue;
         }
         if (in->intrinsic == nir_intrinsic_store_shared ||
             in->intrinsic == nir_intrinsic_store_scratch)
            continue;
         /* A readonly (non-writeable) buffer cannot be modified by ordinary
          * stores in this invocation; barriers/atomics/calls/jumps still stop it. */
         if (readonly &&
             (in->intrinsic == nir_intrinsic_store_global ||
              in->intrinsic == nir_intrinsic_store_ssbo ||
              in->intrinsic == nir_intrinsic_store_deref))
            continue;
         return false;
      }
   }
   return true;
}

struct g16_merge_unit {
   unsigned start;
   unsigned count;
   unsigned first;
   bool same_sat_base;
   bool page_safe;
};

static bool
g16_unit_offset_aligned(const struct g16_word_read *r, uint32_t total_B)
{
   if (total_B != 4 && total_B != 8 && total_B != 16)
      return false;
   const uint32_t mask = total_B - 1;
   /* r->w.offset_def has constant r->unsat_const; actual offset is
    * r->w.offset_def + (r->w.offset.constant - r->unsat_const). */
   const uint32_t sat_k = r->w.offset.constant - r->unsat_const;
   if (sat_k & mask)
      return false;
   return g16_offset_aligned_in_bounds(
      nir_scalar_resolved(r->w.offset_def, 0), mask, 12);
}

/* Prove that merging r[0..count-1] cannot diverge from separate scalar loads
 * due to 32-bit unsigned offset wrap before zero-extension to 64-bit.
 *
 * Applies to ALL unbounded loads (load_global, load_global_constant, and
 * load_global_constant_offset) as well as bounded loads:
 * - Constant offsets: [c0, c0 + total_B - 1] <= UINT32_MAX (and c0 + total_B
 *   <= UINT32_MAX for bounded loads, matching scalar bounded lowering).
 * - Bounded loads sharing a common uadd_sat base (all lanes derived via
 *   uadd_sat(base, sat_k0 + j * elem_B) with sat_k0 + span <= UINT32_MAX):
 *   overflowing lanes saturate to UINT32_MAX (>= bound) on both paths.
 * - Power-of-two aligned base + constant within one aligned power-of-two
 *   window [c0, c0 + total_B - 1] (unconditional, without uadd_sat).
 * - Explicit iadd.nuw on the highest lane matching r[0] + span (or shared-base
 *   iadd.nuw(base, k0) and iadd.nuw(base, k0 + span)). */
static bool
g16_group_no_wrap(nir_shader *nir, struct hash_table *ranges,
                  const struct g16_word_read *r, unsigned count,
                  bool *same_sat_base_out)
{
   *same_sat_base_out = false;
   if (count <= 1)
      return true;

   const uint32_t elem_B = r[0].w.load->def.bit_size / 8;
   const uint32_t total_B = count * elem_B;
   const uint32_t span = (count - 1) * elem_B;
   const uint32_t end_off = total_B - 1;
   const uint32_t c0 = r[0].w.offset.constant;
   const bool is_const = m5_offset_is_const(&r[0].w.offset);

   if (is_const) {
      if (r[0].w.bound)
         return c0 <= UINT32_MAX - total_B;
      return c0 <= UINT32_MAX - end_off;
   }

   if (r[0].w.bound) {
      const uint32_t sat_k0 = c0 - r[0].unsat_const;
      bool same_sat_base = sat_k0 <= UINT32_MAX - span;
      for (unsigned j = 1; same_sat_base && j < count; j++) {
         if (r[j].w.offset_def != r[0].w.offset_def ||
             r[j].unsat_const != r[0].unsat_const)
            same_sat_base = false;
      }
      if (same_sat_base) {
         *same_sat_base_out = true;
         return true;
      }
   }

   /* Reject mixing peeled uadd_sat offsets with wrapping arithmetic. */
   for (unsigned j = 0; j < count; j++) {
      if (r[j].w.offset.constant != r[j].unsat_const)
         return false;
   }

   if (m5_offset_add_no_wrap_ex(nir, ranges,
                                nir_scalar_resolved(r[0].raw_offset_def, 0),
                                end_off, 12))
      return true;

   nir_scalar last = nir_scalar_resolved(r[count - 1].raw_offset_def, 0);
   if (is_op(last, nir_op_iadd) &&
       nir_instr_as_alu(nir_def_instr(last.def))->no_unsigned_wrap) {
      nir_scalar a = nir_scalar_chase_alu_src(last, 0);
      nir_scalar b = nir_scalar_chase_alu_src(last, 1);
      nir_scalar last_base;
      uint32_t last_k;
      if (nir_scalar_is_const(b)) {
         last_base = a;
         last_k = nir_scalar_as_uint(b);
      } else if (nir_scalar_is_const(a)) {
         last_base = b;
         last_k = nir_scalar_as_uint(a);
      } else {
         return false;
      }

      nir_scalar first = nir_scalar_resolved(r[0].raw_offset_def, 0);
      if (nir_scalar_equal(last_base, first) && last_k == span)
         return true;

      if (is_op(first, nir_op_iadd) &&
          nir_instr_as_alu(nir_def_instr(first.def))->no_unsigned_wrap) {
         nir_scalar fa = nir_scalar_chase_alu_src(first, 0);
         nir_scalar fb = nir_scalar_chase_alu_src(first, 1);
         nir_scalar first_base;
         uint32_t first_k;
         if (nir_scalar_is_const(fb)) {
            first_base = fa;
            first_k = nir_scalar_as_uint(fb);
         } else if (nir_scalar_is_const(fa)) {
            first_base = fb;
            first_k = nir_scalar_as_uint(fa);
         } else {
            return false;
         }
         if (nir_scalar_equal(last_base, first_base) &&
             first_k <= UINT32_MAX - span &&
             last_k == first_k + span)
            return true;
      }
   }

   return false;
}

bool
hk_nir_g16_merge_bounded_loads(nir_shader *nir,
                               VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
                               VkPipelineRobustnessBufferBehaviorEXT ubo_robust)
{
   bool any = false;
   struct util_dynarray reads, planned, replacements;
   util_dynarray_init(&reads, NULL);
   util_dynarray_init(&planned, NULL);
   util_dynarray_init(&replacements, NULL);
   struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_function_impl(impl, nir) {
      bool progress = false;
      nir_index_ssa_defs(impl);
      nir_index_instrs(impl);

      nir_foreach_block(block, impl) {
         util_dynarray_clear(&reads);
         util_dynarray_clear(&planned);
         util_dynarray_clear(&replacements);

         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->num_components != 1 || !g16_load_is_mergeable(in))
               continue;
            const unsigned bit_size = in->def.bit_size;
            if (bit_size != 8 && bit_size != 16 && bit_size != 32)
               continue;
            const unsigned elem_B = bit_size / 8;
            struct g16_word_read r = {.w = {.load = in}};
            switch (in->intrinsic) {
            case nir_intrinsic_load_global_bounded:
            case nir_intrinsic_load_global_constant_bounded:
               r.w.bound = in->src[2].ssa;
               FALLTHROUGH;
            case nir_intrinsic_load_global_constant_offset:
               r.w.base = in->src[0].ssa;
               r.w.offset_def = in->src[1].ssa;
               break;
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
               if (!m5_split_address(in->src[0].ssa, &r.w.base, &r.w.offset_def))
                  continue;
               break;
            default:
               continue;
            }
            if (nir_intrinsic_align(in) < elem_B || r.w.offset_def->bit_size != 32)
               continue;
            if (r.w.bound && r.w.bound->bit_size != 32)
               continue;
            r.raw_offset_def = r.w.offset_def;
            nir_def *unsat_base = r.w.offset_def;
            uint32_t sat_k = 0;
            if (r.w.bound) {
               r.w.offset = g16_bounded_offset(
                  nir_scalar_resolved(r.w.offset_def, 0), 12, &unsat_base,
                  &sat_k);
            } else {
               r.w.offset = m5_bounded_offset(
                  nir_scalar_resolved(r.w.offset_def, 0), 12);
            }
            if (r.w.offset.valid && r.w.offset.constant >= sat_k) {
               r.w.offset_def = unsat_base;
               r.unsat_const = r.w.offset.constant - sat_k;
               util_dynarray_append(&reads, r);
            }
         }

         unsigned n = util_dynarray_num_elements(&reads, struct g16_word_read);
         if (n < 2)
            continue;
         struct g16_word_read *r = reads.data;
         qsort(r, n, sizeof(*r), g16_bounded_read_cmp);

         /* Phase 1: plan all merges while the block is intact. */
         for (unsigned g = 0; g < n;) {
            unsigned g_end = g + 1;
            while (g_end < n && g16_bounded_reads_same_record(&r[g], &r[g_end]))
               g_end++;

            const unsigned bit_size = r[g].w.load->def.bit_size;
            const unsigned elem_B = bit_size / 8;
            const bool grp_constant =
               r[g].w.load->intrinsic == nir_intrinsic_load_global_constant ||
               r[g].w.load->intrinsic == nir_intrinsic_load_global_constant_offset ||
               r[g].w.load->intrinsic == nir_intrinsic_load_global_constant_bounded;
            const VkPipelineRobustnessBufferBehaviorEXT grp_rob =
               grp_constant ? ubo_robust : ssbo_robust;
            const bool grp_per_comp =
               r[g].w.bound != NULL &&
               grp_rob != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;

            for (unsigned i = g; i < g_end;) {
               const unsigned align = nir_intrinsic_align(r[i].w.load);
               unsigned max_count = 4;
               if (bit_size == 16)
                  max_count = align >= 4 ? 8 : 4;
               else if (bit_size == 8)
                  max_count = align >= 4 ? 16 : (align >= 2 ? 8 : 4);

               unsigned count = 1;
               while (i + count < g_end && count < max_count &&
                      g16_bounded_reads_adjacent(&r[i + count - 1], &r[i + count]))
                  count++;

               unsigned load_bits = bit_size, load_comps = 1;
               if (count > 1)
                  g16_choose_load_shape(bit_size, align, &count, &load_bits,
                                        &load_comps);

               unsigned first = i;
               bool same_sat_base = false;
               bool page_safe = false;
               while (count > 1) {
                  first = i;
                  unsigned last = i;
                  for (unsigned j = i + 1; j < i + count; j++) {
                     if (r[j].w.load->instr.index < r[first].w.load->instr.index)
                        first = j;
                     if (r[j].w.load->instr.index > r[last].w.load->instr.index)
                        last = j;
                  }
                  const bool readonly =
                     (nir_intrinsic_access(r[i].w.load) & ACCESS_NON_WRITEABLE) ||
                     grp_constant;
                  page_safe =
                     !r[i].w.bound ||
                     g16_unit_offset_aligned(&r[i], count * elem_B);
                  const bool page_ok = !grp_per_comp || page_safe;
                  if (page_ok &&
                      g16_group_no_wrap(nir, ranges, &r[i], count, &same_sat_base) &&
                      g16_bounded_can_move(&r[first].w.load->instr,
                                           &r[last].w.load->instr, readonly))
                     break;
                  count--;
                  if (count > 1)
                     g16_choose_load_shape(bit_size, align, &count, &load_bits,
                                           &load_comps);
               }

               if (count > 1) {
                  struct g16_merge_unit u = {
                     .start = i,
                     .count = count,
                     .first = first,
                     .same_sat_base = same_sat_base,
                     .page_safe = page_safe,
                  };
                  util_dynarray_append(&planned, u);
               }
               i += count;
            }
            g = g_end;
         }

         if (util_dynarray_num_elements(&planned, struct g16_merge_unit) == 0)
            continue;

         /* Phase 2: emit each merged load and queue replacements. */
         util_dynarray_foreach(&planned, struct g16_merge_unit, u) {
            const unsigned i = u->start;
            unsigned count = u->count;
            nir_intrinsic_instr *low = r[i].w.load;
            const unsigned bit_size = low->def.bit_size;
            const unsigned elem_B = bit_size / 8;
            const unsigned align_mul = nir_intrinsic_align_mul(low);
            const unsigned align_offset = nir_intrinsic_align_offset(low);
            const unsigned align = nir_intrinsic_align(low);
            enum gl_access_qualifier access = nir_intrinsic_access(low);
            const bool constant =
               low->intrinsic == nir_intrinsic_load_global_constant ||
               low->intrinsic == nir_intrinsic_load_global_constant_offset ||
               low->intrinsic == nir_intrinsic_load_global_constant_bounded;
            if (r[i].w.bound && constant)
               access |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

            unsigned load_bits = bit_size, load_comps = count;
            g16_choose_load_shape(bit_size, align, &count, &load_bits,
                                  &load_comps);
            const uint32_t total_B = count * elem_B;
            assert(total_B == load_comps * (load_bits / 8) && total_B <= 16);

            nir_builder b =
               nir_builder_at(nir_before_instr(&r[u->first].w.load->instr));
            nir_def *x;
            if (u->same_sat_base) {
               const uint32_t sat_k0 = r[i].w.offset.constant - r[i].unsat_const;
               x = sat_k0
                  ? nir_uadd_sat(&b, r[u->first].w.offset_def,
                                 nir_imm_int(&b, sat_k0))
                  : r[u->first].w.offset_def;
            } else {
               const uint32_t adj =
                  r[i].w.offset.constant - r[u->first].w.offset.constant;
               x = adj ? nir_iadd_imm(&b, r[u->first].raw_offset_def, adj)
                       : r[u->first].raw_offset_def;
            }
            nir_def *elems[16];

            if (!r[i].w.bound) {
               nir_def *addr = nir_iadd(&b, r[i].w.base, nir_u2u64(&b, x));
               nir_def *v = g16_emit_global_load(&b, constant, load_comps,
                                                 load_bits, addr, align_mul,
                                                 align_offset, access);
               g16_unpack_elements(&b, v, load_bits, bit_size, count, elems);
            } else {
               const VkPipelineRobustnessBufferBehaviorEXT rob =
                  constant ? ubo_robust : ssbo_robust;
               const bool needs_per_component =
                  rob != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
               const bool pow2_size =
                  total_B == 4 || total_B == 8 || total_B == 16;
               const bool page_safe = pow2_size && u->page_safe;

               if (!needs_per_component) {
                  nir_def *adj_bound =
                     nir_usub_sat(&b, r[i].w.bound, nir_imm_int(&b, total_B - 1));
                  nir_def *whole_valid = nir_ult(&b, x, adj_bound);
                  nir_def *vbase = nir_bcsel(
                     &b, whole_valid, r[i].w.base,
                     nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
                  nir_def *voff =
                     bound_offset(&b, whole_valid, nir_scalar_resolved(x, 0), total_B);
                  nir_def *fast_addr = nir_iadd(&b, vbase, nir_u2u64(&b, voff));
                  nir_def *fast_v = g16_emit_global_load(
                     &b, constant, load_comps, load_bits, fast_addr, align_mul,
                     align_offset, access);
                  g16_unpack_elements(&b, fast_v, load_bits, bit_size, count,
                                      elems);
               } else if (page_safe) {
                  nir_def *any_valid = nir_ult(&b, x, r[i].w.bound);
                  nir_def *rem = nir_usub_sat(&b, r[i].w.bound, x);
                  nir_def *vbase = nir_bcsel(
                     &b, any_valid, r[i].w.base,
                     nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
                  nir_def *voff =
                     bound_offset(&b, any_valid, nir_scalar_resolved(x, 0), total_B);
                  nir_def *fast_addr = nir_iadd(&b, vbase, nir_u2u64(&b, voff));
                  nir_def *fast_v = g16_emit_global_load(
                     &b, constant, load_comps, load_bits, fast_addr, align_mul,
                     align_offset, access);
                  g16_unpack_elements(&b, fast_v, load_bits, bit_size, count,
                                      elems);
                  for (unsigned j = 0; j < count; j++) {
                     const uint32_t need = (j + 1) * elem_B;
                     if (need == 1) {
                        /* When any_valid == false, fast_v already read zero
                         * from AGX_ZERO_PAGE_ADDRESS; when any_valid == true,
                         * rem >= 1 is guaranteed. */
                        continue;
                     }
                     elems[j] =
                        bounds_check(&b, elems[j], nir_imm_int(&b, need), rem);
                  }
               } else {
                  /* Non-page-aligned (e.g. 2B-aligned q6_K or 12B load): keep
                   * the scalar loads untouched to avoid control-flow bloat in
                   * inner loops. */
                  continue;
               }
            }

            for (unsigned j = 0; j < count; j++) {
               struct m5_word_replace rep = {
                  .load = r[i + j].w.load,
                  .word = elems[j],
               };
               util_dynarray_append(&replacements, rep);
            }
            progress = true;
         }

         util_dynarray_foreach(&replacements, struct m5_word_replace, rep) {
            nir_def_replace(&rep->load->def, rep->word);
         }
      }
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   _mesa_hash_table_destroy(ranges, NULL);
   util_dynarray_fini(&replacements);
   util_dynarray_fini(&planned);
   util_dynarray_fini(&reads);
   return any;
}

struct hk_scalar_store_if {
   nir_if *nif;
   nir_intrinsic_instr *store;
   nir_def *base;
   nir_scalar bound;
   nir_scalar offset_s;
   bool has_const_offset;
   uint32_t const_offset;
   nir_def *addr;
   nir_def *val;
   struct m5_bounded_offset offset;
   unsigned bit_size;
   enum gl_access_qualifier access;
};

static bool
hk_split_store_address(nir_def *addr, nir_def **base, nir_scalar *offset_s,
                       bool *has_const, uint32_t *const_off)
{
   nir_scalar s = nir_scalar_resolved(addr, 0);
   if (addr->bit_size != 64)
      return false;
   if (is_op(s, nir_op_iadd)) {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar u = nir_scalar_chase_alu_src(s, i);
         nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
         if (is_op(u, nir_op_u2u64) && other.def->num_components == 1) {
            nir_scalar off = nir_scalar_chase_alu_src(u, 0);
            if (off.def->bit_size == 32 && !is_op(other, nir_op_u2u64)) {
               *base = other.def;
               *offset_s = off;
               *has_const = false;
               *const_off = 0;
               return true;
            }
         }
         if (nir_scalar_is_const(u) && other.def->num_components == 1) {
            uint64_t c = nir_scalar_as_uint(u);
            if (c <= UINT32_MAX) {
               *base = other.def;
               *offset_s = (nir_scalar){0};
               *has_const = true;
               *const_off = (uint32_t)c;
               return true;
            }
         }
      }
      return false;
   }
   /* Folded base + 0. */
   if (addr->num_components == 1) {
      *base = addr;
      *offset_s = (nir_scalar){0};
      *has_const = true;
      *const_off = 0;
      return true;
   }
   return false;
}

static bool
hk_match_bounded_scalar_store_if(nir_if *nif, struct hk_scalar_store_if *out)
{
   /* Require single-block then with one scalar store_global and empty else. */
   if (exec_list_length(&nif->else_list) != 1 ||
       exec_list_length(&nif->then_list) != 1)
      return false;
   nir_block *eb = nir_if_first_else_block(nif);
   if (!exec_list_is_empty(&eb->instr_list))
      return false;
   nir_block *tb = nir_if_first_then_block(nif);
   if (exec_list_length(&tb->instr_list) != 1)
      return false;
   nir_instr *only = nir_block_first_instr(tb);
   if (only->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *st = nir_instr_as_intrinsic(only);
   if (st->intrinsic != nir_intrinsic_store_global)
      return false;

   nir_def *val = st->src[0].ssa;
   const unsigned bit_size = val->bit_size;
   if (val->num_components != 1 ||
       (bit_size != 8 && bit_size != 16 && bit_size != 32) ||
       nir_intrinsic_write_mask(st) != 1)
      return false;
   const unsigned elem_B = bit_size / 8;
   const enum gl_access_qualifier access = nir_intrinsic_access(st);
   if ((access & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
       nir_intrinsic_align(st) < elem_B)
      return false;

   nir_def *base = NULL;
   nir_scalar addr_off = {0};
   bool has_const = false;
   uint32_t const_off = 0;
   if (!hk_split_store_address(st->src[1].ssa, &base, &addr_off,
                               &has_const, &const_off))
      return false;

   struct m5_bounded_offset off;
   if (has_const) {
      off = (struct m5_bounded_offset){.constant = const_off, .valid = true};
   } else {
      off = m5_bounded_offset(addr_off, 12);
      if (!off.valid)
         return false;
   }

   nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
   if (!is_op(cond, nir_op_ult))
      return false;
   nir_scalar lhs = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);
   if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32)
      return false;

   nir_scalar bound = {0};
   bool ok = false;
   if (elem_B == 1) {
      if (has_const) {
         if (nir_scalar_is_const(lhs) && nir_scalar_as_uint(lhs) == const_off) {
            bound = rhs;
            ok = true;
         }
      } else if (nir_scalar_equal(lhs, addr_off)) {
         bound = rhs;
         ok = true;
      }
   } else {
      if (has_const) {
         if (const_off <= UINT32_MAX - (elem_B - 1) &&
             nir_scalar_is_const(lhs) &&
             nir_scalar_as_uint(lhs) == const_off + (elem_B - 1)) {
            bound = rhs;
            ok = true;
         } else if (nir_scalar_is_const(lhs) &&
                    nir_scalar_as_uint(lhs) == const_off &&
                    is_op(rhs, nir_op_usub_sat)) {
            nir_scalar a = nir_scalar_chase_alu_src(rhs, 0);
            nir_scalar b = nir_scalar_chase_alu_src(rhs, 1);
            if (nir_scalar_is_const(b) &&
                nir_scalar_as_uint(b) == elem_B - 1) {
               bound = a;
               ok = true;
            }
         }
      } else if (nir_scalar_equal(lhs, addr_off) &&
                 is_op(rhs, nir_op_usub_sat)) {
         nir_scalar a = nir_scalar_chase_alu_src(rhs, 0);
         nir_scalar b = nir_scalar_chase_alu_src(rhs, 1);
         if (nir_scalar_is_const(b) &&
             nir_scalar_as_uint(b) == elem_B - 1) {
            bound = a;
            ok = true;
         }
      } else if (is_op(lhs, nir_op_iadd) || is_op(lhs, nir_op_uadd_sat)) {
         nir_scalar a = nir_scalar_chase_alu_src(lhs, 0);
         nir_scalar b = nir_scalar_chase_alu_src(lhs, 1);
         if ((nir_scalar_is_const(a) &&
              nir_scalar_as_uint(a) == elem_B - 1 &&
              nir_scalar_equal(b, addr_off)) ||
             (nir_scalar_is_const(b) &&
              nir_scalar_as_uint(b) == elem_B - 1 &&
              nir_scalar_equal(a, addr_off))) {
            bound = rhs;
            ok = true;
         } else if (is_op(lhs, nir_op_iadd) &&
                    off.constant <= UINT32_MAX - (elem_B - 1)) {
            /* nir_opt_algebraic folds iadd(iadd(T, c), elem_B - 1) into
             * iadd(T, c + elem_B - 1). */
            struct m5_bounded_offset lhs_off = m5_bounded_offset(lhs, 12);
            if (lhs_off.valid &&
                m5_bounded_offset_same_terms(&lhs_off, &off) &&
                lhs_off.constant == off.constant + (elem_B - 1)) {
               bound = rhs;
               ok = true;
            }
         }
      }
   }
   if (!ok)
      return false;

   *out = (struct hk_scalar_store_if){
      .nif = nif,
      .store = st,
      .base = base,
      .bound = bound,
      .offset_s = addr_off,
      .has_const_offset = has_const,
      .const_offset = const_off,
      .addr = st->src[1].ssa,
      .val = val,
      .offset = off,
      .bit_size = bit_size,
      .access = access,
   };
   return true;
}

static bool
hk_block_is_pure_alu(nir_block *blk)
{
   nir_foreach_instr(instr, blk) {
      if (instr->type != nir_instr_type_alu &&
          instr->type != nir_instr_type_load_const &&
          instr->type != nir_instr_type_undef)
         return false;
   }
   return true;
}

static bool
hk_merge_bounded_scalar_stores_cf_list(struct exec_list *cf_list)
{
   bool progress = false;

   /* Recurse into nested control flow first. */
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hk_merge_bounded_scalar_stores_cf_list(&nif->then_list);
         progress |= hk_merge_bounded_scalar_stores_cf_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hk_merge_bounded_scalar_stores_cf_list(&loop->body);
      }
   }

   for (nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(cf_list), node);
        node && !exec_node_is_tail_sentinel(&node->node);) {
      if (node->type != nir_cf_node_if) {
         node = nir_cf_node_next(node);
         continue;
      }

      struct hk_scalar_store_if run[4];
      if (!hk_match_bounded_scalar_store_if(nir_cf_node_as_if(node), &run[0])) {
         node = nir_cf_node_next(node);
         continue;
      }

      const unsigned elem_B = run[0].bit_size / 8;
      unsigned count = 1;
      nir_block *between[4] = {NULL};

      while (count < 4) {
         nir_cf_node *blk_node = nir_cf_node_next(&run[count - 1].nif->cf_node);
         if (!blk_node || blk_node->type != nir_cf_node_block)
            break;
         nir_block *mid = nir_cf_node_as_block(blk_node);
         if (!hk_block_is_pure_alu(mid))
            break;
         nir_cf_node *next_if_node = nir_cf_node_next(blk_node);
         if (!next_if_node || next_if_node->type != nir_cf_node_if)
            break;
         struct hk_scalar_store_if cand;
         if (!hk_match_bounded_scalar_store_if(nir_cf_node_as_if(next_if_node), &cand))
            break;
         if (cand.base != run[0].base ||
             !nir_scalar_equal(cand.bound, run[0].bound) ||
             cand.bit_size != run[0].bit_size || cand.access != run[0].access ||
             !m5_bounded_offset_same_terms(&cand.offset, &run[0].offset) ||
             run[count - 1].offset.constant > UINT32_MAX - elem_B ||
             cand.offset.constant != run[count - 1].offset.constant + elem_B)
            break;
         between[count] = mid;
         run[count++] = cand;
      }

      if (count < 2) {
         node = nir_cf_node_next(node);
         continue;
      }

      /* Hoist pure ALU/const defs from intermediate blocks before run[0].nif
       * so both the fast vector path and fallback scalar ifs see them. */
      for (unsigned k = 1; k < count; k++) {
         nir_foreach_instr_safe(instr, between[k]) {
            nir_instr_move(nir_before_cf_node(&run[0].nif->cf_node), instr);
         }
      }

      nir_block *prev_blk =
         nir_cf_node_as_block(nir_cf_node_prev(&run[0].nif->cf_node));
      nir_instr *anchor = nir_block_last_instr(prev_blk);

      nir_cf_list orig_ifs;
      nir_cf_extract(&orig_ifs, nir_before_cf_node(&run[0].nif->cf_node),
                     nir_after_cf_node(&run[count - 1].nif->cf_node));

      nir_builder b = nir_builder_at(
         anchor ? nir_after_instr(anchor) : nir_before_block(prev_blk));
      const unsigned total_B = count * elem_B;
      nir_def *bound_def =
         nir_channel(&b, run[0].bound.def, run[0].bound.comp);
      nir_def *off0_def =
         run[0].has_const_offset
            ? nir_imm_int(&b, run[0].const_offset)
            : nir_channel(&b, run[0].offset_s.def, run[0].offset_s.comp);
      nir_def *limit =
         total_B > 1
            ? nir_usub_sat(&b, bound_def, nir_imm_int(&b, total_B - 1))
            : bound_def;
      nir_if *fast_if = nir_push_if(&b, nir_ult(&b, off0_def, limit));
      {
         nir_def *vals[4];
         for (unsigned k = 0; k < count; k++)
            vals[k] = run[k].val;
         nir_def *vec_val = nir_vec(&b, vals, count);
         nir_store_global(&b, vec_val, run[0].addr,
                          .write_mask = BITFIELD_MASK(count),
                          .align_mul = nir_intrinsic_align_mul(run[0].store),
                          .align_offset = nir_intrinsic_align_offset(run[0].store),
                          .access = run[0].access);
      }
      nir_push_else(&b, fast_if);
      nir_cf_reinsert(&orig_ifs, nir_after_cf_list(&fast_if->else_list));
      nir_pop_if(&b, fast_if);

      progress = true;
      node = nir_cf_node_next(&fast_if->cf_node);
   }

   return progress;
}

/* Merge consecutive scalar bounded store_global `if (off_j + elem_B - 1 < bound)`
 * blocks (e.g. from robust SSBO stores that could not be pre-vectorized due to
 * 4-byte alignment or deferred sparse store guards) into a single fast-path
 * vector store guarded by `off0 < usub_sat(bound, total_B - 1)`, keeping the
 * original scalar checks in the else branch so arbitrary wrap and partial-tail
 * robustness2 semantics remain bit-exact. */
bool
hk_nir_merge_bounded_scalar_stores(nir_shader *nir)
{
   bool any = false;
   nir_foreach_function_impl(impl, nir) {
      nir_index_ssa_defs(impl);
      bool progress = hk_merge_bounded_scalar_stores_cf_list(&impl->body);
      any |= nir_progress(progress, impl, nir_metadata_none);
   }
   return any;
}

static bool
is_shiftable_amul(nir_scalar s)
{
   if (!is_op(s, nir_op_amul))
      return false;

   for (unsigned i = 0; i < 2; i++) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      if (nir_scalar_is_const(c)) {
         uint64_t val = nir_scalar_as_uint(c);
         if (util_is_power_of_two_nonzero(val) && val <= 16)
            return true;
      }
   }

   return false;
}

/*
 * G16G (no DRM_ASAHI_FEATURE_SOFT_FAULTS): uniform loop-versioned struct
 * bounds coalescing for bounded buffer loads.
 *
 * When a compute loop contains multiple bounded loads from the same AoS array
 * element (offset = amul(ib, stride) + local, with provable local + load_size
 * <= stride <= 4096 < AGX_ZERO_PAGE_SIZE), checking bound % stride == 0 once
 * before the loop guarantees that no partial tail struct can exist:
 *   - ib < bound / stride  => every field in [ib * stride, (ib + 1) * stride)
 *                             lies strictly inside [0, bound).
 *   - ib >= bound / stride => every field is out of bounds and reads zero from
 *                             AGX_ZERO_PAGE_ADDRESS + local (< 16 KiB).
 *
 * The fast loop shares one (block_valid, vbase, vblock) across all loads of
 * the same struct element (eliminating per-load bounds selects and per-lane
 * vector tail masks while leaving g16_merge_bounded_loads free to merge
 * adjacent fields into unbounded vector loads). Any unaligned buffer size
 * executes the unmodified fallback loop, preserving exact robustBufferAccess /
 * robustBufferAccess2 / nullDescriptor semantics for every descriptor size.
 */
struct g16_bound_key {
   bool is_desc;
   bool is_hoisted_load;
   nir_def *outside_def;
   unsigned outside_comp;
   nir_def *load_base;
   nir_def *load_off;
   unsigned desc_set;
   uint32_t desc_offset;
   unsigned comp;
   unsigned num_comps;
   unsigned bit_size;
   unsigned align_mul;
   unsigned align_offset;
   enum gl_access_qualifier access;
};

static bool
g16_bound_keys_equal(const struct g16_bound_key *a,
                     const struct g16_bound_key *b)
{
   if (a->is_desc != b->is_desc || a->is_hoisted_load != b->is_hoisted_load)
      return false;
   if (a->is_hoisted_load)
      return a->load_base == b->load_base && a->load_off == b->load_off &&
             a->comp == b->comp && a->bit_size == b->bit_size;
   if (!a->is_desc)
      return a->outside_def == b->outside_def &&
             a->outside_comp == b->outside_comp;
   return a->desc_set == b->desc_set && a->desc_offset == b->desc_offset &&
          a->comp == b->comp && a->bit_size == b->bit_size;
}

static bool
g16_parse_invariant_bound(nir_def *bound, const struct set *loop_blocks,
                          nir_block *before_loop, struct g16_bound_key *out)
{
   if (bound->bit_size != 32 || bound->num_components != 1)
      return false;

   if (!_mesa_set_search(loop_blocks, nir_def_block(bound))) {
      if (nir_def_is_divergent_at_use_block(bound, before_loop))
         return false;
      *out = (struct g16_bound_key){
         .is_desc = false,
         .outside_def = bound,
         .outside_comp = 0,
      };
      return true;
   }

   nir_scalar s = nir_scalar_resolved(bound, 0);
   if (s.def->bit_size != 32)
      return false;

   if (!_mesa_set_search(loop_blocks, nir_def_block(s.def))) {
      if (nir_def_is_divergent_at_use_block(s.def, before_loop))
         return false;
      *out = (struct g16_bound_key){
         .is_desc = false,
         .outside_def = s.def,
         .outside_comp = s.comp,
      };
      return true;
   }

   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(s.def);
   if (!intr || intr->intrinsic != nir_intrinsic_load_global_constant_offset)
      return false;
   if (!(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
      return false;

   nir_def *lbase = intr->src[0].ssa;
   nir_def *loff = intr->src[1].ssa;
   if (!_mesa_set_search(loop_blocks, nir_def_block(lbase)) &&
       !_mesa_set_search(loop_blocks, nir_def_block(loff)) &&
       !nir_def_is_divergent_at_use_block(lbase, before_loop) &&
       !nir_def_is_divergent_at_use_block(loff, before_loop)) {
      *out = (struct g16_bound_key){
         .is_hoisted_load = true,
         .load_base = lbase,
         .load_off = loff,
         .comp = s.comp,
         .num_comps = intr->def.num_components,
         .bit_size = intr->def.bit_size,
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr),
         .access = nir_intrinsic_access(intr),
      };
      return true;
   }

   nir_intrinsic_instr *ds = nir_def_as_intrinsic_or_null(lbase);
   if (!ds || ds->intrinsic != nir_intrinsic_load_descriptor_set_agx)
      return false;

   nir_scalar off = nir_scalar_resolved(loff, 0);
   if (!nir_scalar_is_const(off))
      return false;

   *out = (struct g16_bound_key){
      .is_desc = true,
      .desc_set = nir_intrinsic_desc_set(ds),
      .desc_offset = (uint32_t)nir_scalar_as_uint(off),
      .comp = s.comp,
      .num_comps = intr->def.num_components,
      .bit_size = intr->def.bit_size,
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr),
      .access = nir_intrinsic_access(intr),
   };
   return true;
}

static uint64_t
g16_u32_upper_bound(nir_shader *shader, struct hash_table *ranges,
                    nir_scalar s, unsigned depth)
{
   if (s.def->bit_size > 32)
      return UINT32_MAX;
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);

   if (depth && nir_scalar_is_alu(s)) {
      switch (nir_scalar_alu_op(s)) {
      case nir_op_mov:
         return g16_u32_upper_bound(shader, ranges,
                                    nir_scalar_chase_alu_src(s, 0), depth - 1);
      case nir_op_u2u32: {
         nir_scalar src = nir_scalar_chase_alu_src(s, 0);
         if (src.def->bit_size > 32)
            return UINT32_MAX;
         uint64_t mask = src.def->bit_size < 32
                            ? ((UINT64_C(1) << src.def->bit_size) - 1)
                            : UINT32_MAX;
         return MIN2(mask, g16_u32_upper_bound(shader, ranges, src, depth - 1));
      }
      case nir_op_iand: {
         uint64_t x = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         uint64_t y = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         return MIN2(x, y);
      }
      case nir_op_ior: {
         uint64_t x = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         uint64_t y = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         unsigned bits = util_last_bit64(x | y);
         return bits >= 32 ? UINT32_MAX : (bits ? ((UINT64_C(1) << bits) - 1) : 0);
      }
      case nir_op_ushr: {
         if (s.def->bit_size != 32)
            break;
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(sh))
            return UINT32_MAX;
         uint64_t x = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         return x >> (nir_scalar_as_uint(sh) & 31);
      }
      case nir_op_ishl: {
         if (s.def->bit_size != 32)
            break;
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(sh))
            return UINT32_MAX;
         unsigned k = nir_scalar_as_uint(sh) & 31;
         uint64_t x = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         if (x > (UINT32_MAX >> k))
            return UINT32_MAX;
         return x << k;
      }
      case nir_op_iadd:
      case nir_op_uadd_sat: {
         if (s.def->bit_size != 32)
            break;
         uint64_t x = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         uint64_t y = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         return x > UINT32_MAX - y ? UINT32_MAX : x + y;
      }
      case nir_op_imul:
      case nir_op_amul: {
         if (s.def->bit_size != 32)
            break;
         uint64_t x = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         uint64_t y = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         if (x && y > UINT32_MAX / x)
            return UINT32_MAX;
         return x * y;
      }
      case nir_op_ubitfield_extract: {
         if (s.def->bit_size != 32)
            break;
         nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
         if (!nir_scalar_is_const(bits))
            return UINT32_MAX;
         unsigned w = nir_scalar_as_uint(bits);
         return w >= 32 ? UINT32_MAX : (w ? ((UINT64_C(1) << w) - 1) : 0);
      }
      case nir_op_bcsel: {
         uint64_t x = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         uint64_t y = g16_u32_upper_bound(
            shader, ranges, nir_scalar_chase_alu_src(s, 2), depth - 1);
         return MAX2(x, y);
      }
      default:
         break;
      }
   }

   if (depth && nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      if (intr->intrinsic == nir_intrinsic_read_invocation ||
          intr->intrinsic == nir_intrinsic_read_first_invocation) {
         return g16_u32_upper_bound(
            shader, ranges, nir_scalar_resolved(intr->src[0].ssa, s.comp),
            depth - 1);
      }
   }

   return nir_unsigned_upper_bound(shader, ranges, s);
}

struct g16_scaled_term {
   nir_scalar base;
   uint32_t scale;
   nir_def *orig_def;
   bool is_amul;
};

static bool
g16_collect_add_terms(nir_shader *shader, struct hash_table *ranges,
                      nir_scalar s, uint32_t scale, unsigned depth,
                      struct g16_scaled_term *terms, unsigned *count,
                      uint64_t *const_sum)
{
   if (nir_scalar_is_const(s)) {
      uint64_t v = nir_scalar_as_uint(s);
      if (v > UINT32_MAX / scale)
         return false;
      uint64_t sv = v * scale;
      if (*const_sum > UINT32_MAX - sv)
         return false;
      *const_sum += sv;
      return true;
   }
   if (depth && (is_op(s, nir_op_iadd) ||
                 (scale == 1 && is_op(s, nir_op_uadd_sat)))) {
      return g16_collect_add_terms(shader, ranges,
                                   nir_scalar_chase_alu_src(s, 0), scale,
                                   depth - 1, terms, count, const_sum) &&
             g16_collect_add_terms(shader, ranges,
                                   nir_scalar_chase_alu_src(s, 1), scale,
                                   depth - 1, terms, count, const_sum);
   }
   if (depth && is_op(s, nir_op_ior) && s.def->bit_size == 32) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      for (unsigned side = 0; side < 2; side++) {
         nir_scalar sh = side == 0 ? s0 : s1;
         nir_scalar other = side == 0 ? s1 : s0;
         if (is_op(sh, nir_op_ishl) && sh.def->bit_size == 32) {
            nir_scalar k = nir_scalar_chase_alu_src(sh, 1);
            if (nir_scalar_is_const(k)) {
               unsigned bits = nir_scalar_as_uint(k) & 31;
               if (bits >= 1 && bits <= 12 &&
                   g16_u32_upper_bound(shader, ranges, other, 4) <
                      (UINT64_C(1) << bits)) {
                  return g16_collect_add_terms(shader, ranges, sh, scale,
                                               depth - 1, terms, count,
                                               const_sum) &&
                         g16_collect_add_terms(shader, ranges, other, scale,
                                               depth - 1, terms, count,
                                               const_sum);
               }
            }
         }
      }
   }
   if (depth && s.def->bit_size == 32 &&
       (is_op(s, nir_op_amul) || is_op(s, nir_op_imul) ||
        is_op(s, nir_op_ishl))) {
      nir_scalar base = {0};
      uint64_t mul = 0;
      bool is_amul = false;
      if (is_op(s, nir_op_ishl)) {
         nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
            unsigned k = nir_scalar_as_uint(s1) & 31;
            if (k >= 1 && k <= 12) {
               base = s0;
               mul = UINT64_C(1) << k;
            }
         }
      } else {
         nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
            base = s0;
            mul = nir_scalar_as_uint(s1);
         } else if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
            base = s1;
            mul = nir_scalar_as_uint(s0);
         }
         is_amul = is_op(s, nir_op_amul);
      }
      if (mul > 0 && mul <= 4096 && scale <= 4096 / mul) {
         uint32_t new_scale = (uint32_t)(scale * mul);
         /* Distribute across inner add/ior/shift/mul if present. */
         if (is_op(base, nir_op_iadd) || is_op(base, nir_op_ior) ||
             is_op(base, nir_op_ishl) || is_op(base, nir_op_imul) ||
             is_op(base, nir_op_amul)) {
            unsigned saved_count = *count;
            uint64_t saved_const = *const_sum;
            if (g16_collect_add_terms(shader, ranges, base, new_scale,
                                      depth - 1, terms, count, const_sum))
               return true;
            *count = saved_count;
            *const_sum = saved_const;
         }
         if (*count >= 6)
            return false;
         terms[(*count)++] = (struct g16_scaled_term){
            .base = base,
            .scale = new_scale,
            .orig_def = (scale == 1 && s.def->num_components == 1) ? s.def : NULL,
            .is_amul = (scale == 1) && is_amul,
         };
         return true;
      }
   }
   if (*count >= 6)
      return false;
   terms[(*count)++] = (struct g16_scaled_term){
      .base = s,
      .scale = scale,
      .orig_def = (scale == 1 && s.def->num_components == 1) ? s.def : NULL,
      .is_amul = false,
   };
   return true;
}

struct g16_struct_load {
   nir_intrinsic_instr *intr;
   nir_block *block;
   nir_block *anchor_block;
   nir_def *anchor_def;
   nir_def *base;
   struct g16_bound_key bound;
   nir_scalar ib;
   nir_def *amul_def;
   uint32_t stride;
   struct g16_scaled_term local_terms[6];
   unsigned num_local_terms;
   uint32_t local_const;
   unsigned req_idx;
   unsigned instr_index;
   bool is_amul;
};

static bool
g16_extract_struct_load(nir_shader *shader, struct hash_table *ranges,
                        const struct set *loop_blocks, nir_block *before_loop,
                        nir_intrinsic_instr *intr, struct g16_struct_load *out)
{
   if (intr->intrinsic != nir_intrinsic_load_global_bounded &&
       intr->intrinsic != nir_intrinsic_load_global_constant_bounded)
      return false;

   nir_def *offset = intr->src[1].ssa;
   nir_def *bound = intr->src[2].ssa;
   if (offset->bit_size != 32 || offset->num_components != 1)
      return false;

   struct g16_bound_key bkey;
   if (!g16_parse_invariant_bound(bound, loop_blocks, before_loop, &bkey))
      return false;

   const unsigned load_size = intr->num_components * (intr->def.bit_size / 8);
   if (load_size == 0 || load_size > 16)
      return false;

   struct g16_scaled_term terms[6];
   unsigned count = 0;
   uint64_t const_sum = 0;
   if (!g16_collect_add_terms(shader, ranges, nir_scalar_resolved(offset, 0), 1,
                              6, terms, &count, &const_sum) ||
       count == 0)
      return false;

   int best = -1;
   uint32_t best_stride = 0;
   for (unsigned i = 0; i < count; i++) {
      uint32_t stride = terms[i].scale;
      if (stride < 16 || stride > 4096 || stride <= best_stride)
         continue;
      if (terms[i].base.def->bit_size != 32)
         continue;
      if (!util_is_power_of_two_nonzero(stride)) {
         uint64_t ib_ub = g16_u32_upper_bound(shader, ranges, terms[i].base, 6);
         if (ib_ub > (UINT32_MAX - (stride - 1)) / stride)
            continue;
      }
      /* Check if remaining terms fit strictly inside [0, stride - load_size]. */
      uint64_t local_ub = const_sum;
      bool fits = local_ub + load_size <= stride;
      for (unsigned j = 0; j < count && fits; j++) {
         if ((int)j == (int)i)
            continue;
         uint64_t ub = g16_u32_upper_bound(shader, ranges, terms[j].base, 6);
         if (ub > stride / terms[j].scale) {
            fits = false;
            break;
         }
         ub *= terms[j].scale;
         if (ub > stride || local_ub > stride - ub ||
             local_ub + ub + load_size > stride)
            fits = false;
         else
            local_ub += ub;
      }
      if (fits) {
         best = (int)i;
         best_stride = stride;
      }
   }

   if (best < 0)
      return false;

   nir_def *base = intr->src[0].ssa;
   nir_def *key_def = terms[best].orig_def ? terms[best].orig_def : terms[best].base.def;
   nir_block *base_blk = nir_def_block(base);
   nir_block *key_blk = nir_def_block(key_def);
   nir_block *anchor_blk = intr->instr.block;
   nir_def *anchor_def = NULL;
   if (base_blk == key_blk && _mesa_set_search(loop_blocks, key_blk)) {
      anchor_blk = key_blk;
      anchor_def = nir_def_instr(base)->index > nir_def_instr(key_def)->index
                      ? base
                      : key_def;
   } else if (_mesa_set_search(loop_blocks, key_blk) &&
              nir_block_dominates(base_blk, key_blk)) {
      anchor_blk = key_blk;
      anchor_def = key_def;
   } else if (_mesa_set_search(loop_blocks, base_blk) &&
              nir_block_dominates(key_blk, base_blk)) {
      anchor_blk = base_blk;
      anchor_def = base;
   }

   *out = (struct g16_struct_load){
      .intr = intr,
      .block = intr->instr.block,
      .anchor_block = anchor_blk,
      .anchor_def = anchor_def,
      .base = base,
      .bound = bkey,
      .ib = terms[best].base,
      .amul_def = terms[best].orig_def,
      .stride = best_stride,
      .local_const = (uint32_t)const_sum,
      .instr_index = intr->instr.index,
      .is_amul = terms[best].is_amul,
   };
   for (unsigned j = 0; j < count; j++) {
      if ((int)j == best)
         continue;
      out->local_terms[out->num_local_terms++] = terms[j];
   }
   return true;
}

static int
g16_struct_load_cmp(const void *pa, const void *pb)
{
   const struct g16_struct_load *a = pa, *b = pb;
   if (a->anchor_block != b->anchor_block)
      return a->anchor_block->index < b->anchor_block->index ? -1 : 1;
   unsigned a_ad = a->anchor_def ? a->anchor_def->index + 1 : 0;
   unsigned b_ad = b->anchor_def ? b->anchor_def->index + 1 : 0;
   if (a_ad != b_ad)
      return a_ad < b_ad ? -1 : 1;
   if (a->base->index != b->base->index)
      return a->base->index < b->base->index ? -1 : 1;
   if (a->req_idx != b->req_idx)
      return a->req_idx < b->req_idx ? -1 : 1;
   if (a->ib.def->index != b->ib.def->index)
      return a->ib.def->index < b->ib.def->index ? -1 : 1;
   if (a->ib.comp != b->ib.comp)
      return (int)a->ib.comp - (int)b->ib.comp;
   return a->instr_index < b->instr_index ? -1 : 1;
}

struct g16_align_req {
   struct g16_bound_key bound;
   uint32_t stride;
   uint64_t max_end;
   nir_def *bound_val;
   nir_def *n_blocks;
};

struct g16_load_replacement {
   nir_intrinsic_instr *orig;
   nir_def *val;
};

/*
 * G16G (no DRM_ASAHI_FEATURE_SOFT_FAULTS): workgroup-uniform pre-loop bounds
 * proving for compute loops with affine induction variables.
 *
 * When a compute shader has a fixed workgroup size and a loop's trip count is
 * bounded by a workgroup-uniform limit, every load_global_bounded offset built
 * from workgroup-uniform values, bounded thread/subgroup IDs, and affine loop
 * phis has a workgroup-uniform 64-bit upper bound computable once before the
 * loop. Guarding a cloned fast loop with (no 32-bit unsigned wrap) &&
 * (max_end_u64 <= bound) per descriptor lets every proved load in the fast
 * loop lower to an unbounded vectorizable global load with zero in-loop bounds
 * selects, while edge workgroups, unaligned/tiny buffers, and null descriptors
 * take the unmodified robust fallback loop.
 */
struct g16_iv_phi {
   nir_phi_instr *phi;
   nir_def *init;
   nir_def *next;
   uint32_t step;
   nir_def *ub64;
};

struct g16_ub_ctx {
   nir_shader *nir;
   const struct set *loop_blocks;
   struct g16_iv_phi ivs[8];
   unsigned num_ivs;
   struct hash_table *u_cache;
   struct hash_table *ub_cache;
   struct set *nowrap_checked;
   struct util_dynarray pending_nowrap;
   bool nowrap_flushed;
   nir_def *valid_cond;
   bool failed;
};

static bool
g16_is_wg_uniform(nir_def *def, const struct set *loop_blocks, unsigned depth)
{
   if (depth > 32)
      return false;

   const bool in_loop = _mesa_set_search(loop_blocks, nir_def_block(def)) != NULL;
   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_root_agx:
      case nir_intrinsic_load_descriptor_set_agx:
      case nir_intrinsic_load_preamble:
         return true;
      case nir_intrinsic_load_push_constant:
         return g16_is_wg_uniform(intr->src[0].ssa, loop_blocks, depth + 1);
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant_offset:
         if (in_loop &&
             intr->intrinsic == nir_intrinsic_load_global_constant_offset &&
             !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
            return false;
         return g16_is_wg_uniform(intr->src[0].ssa, loop_blocks, depth + 1) &&
                g16_is_wg_uniform(intr->src[1].ssa, loop_blocks, depth + 1);
      case nir_intrinsic_load_global_constant:
         if (in_loop && !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
            return false;
         return g16_is_wg_uniform(intr->src[0].ssa, loop_blocks, depth + 1);
      case nir_intrinsic_load_global_constant_bounded:
         if (in_loop)
            return false;
         return g16_is_wg_uniform(intr->src[0].ssa, loop_blocks, depth + 1) &&
                g16_is_wg_uniform(intr->src[1].ssa, loop_blocks, depth + 1) &&
                g16_is_wg_uniform(intr->src[2].ssa, loop_blocks, depth + 1);
      default:
         return false;
      }
   }
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (in_loop) {
         switch (alu->op) {
         case nir_op_idiv:
         case nir_op_udiv:
         case nir_op_imod:
         case nir_op_irem:
         case nir_op_umod:
            return false;
         default:
            break;
         }
      }
      unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < nsrc; i++) {
         if (!g16_is_wg_uniform(alu->src[i].src.ssa, loop_blocks, depth + 1))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

static nir_def *
g16_emit_wg_uniform(nir_builder *b, nir_def *def, struct g16_ub_ctx *ctx)
{
   if (!_mesa_set_search(ctx->loop_blocks, nir_def_block(def)))
      return def;

   struct hash_entry *he = _mesa_hash_table_search(ctx->u_cache, def);
   if (he)
      return he->data;

   nir_instr *instr = nir_def_instr(def);
   nir_def *res = NULL;
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      res = nir_build_imm(b, lc->def.num_components, lc->def.bit_size,
                          lc->value);
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      nir_intrinsic_instr *clone =
         nir_intrinsic_instr_create(b->shader, intr->intrinsic);
      clone->num_components = intr->num_components;
      memcpy(clone->const_index, intr->const_index, sizeof(intr->const_index));
      nir_def_init(&clone->instr, &clone->def, intr->def.num_components,
                   intr->def.bit_size);
      unsigned nsrc = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < nsrc; i++) {
         nir_def *s = g16_emit_wg_uniform(b, intr->src[i].ssa, ctx);
         if (!s)
            return NULL;
         clone->src[i] = nir_src_for_ssa(s);
      }
      nir_builder_instr_insert(b, &clone->instr);
      res = &clone->def;
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_alu_instr *clone = nir_alu_instr_create(b->shader, alu->op);
      clone->fp_math_ctrl = alu->fp_math_ctrl;
      clone->no_signed_wrap = alu->no_signed_wrap;
      clone->no_unsigned_wrap = alu->no_unsigned_wrap;
      nir_def_init(&clone->instr, &clone->def, alu->def.num_components,
                   alu->def.bit_size);
      unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < nsrc; i++) {
         nir_def *s = g16_emit_wg_uniform(b, alu->src[i].src.ssa, ctx);
         if (!s)
            return NULL;
         clone->src[i].src = nir_src_for_ssa(s);
         memcpy(clone->src[i].swizzle, alu->src[i].swizzle,
                sizeof(alu->src[i].swizzle));
      }
      nir_builder_instr_insert(b, &clone->instr);
      res = &clone->def;
   }

   if (res)
      _mesa_hash_table_insert(ctx->u_cache, def, res);
   return res;
}

static void
g16_and_cond(nir_builder *b, struct g16_ub_ctx *ctx, nir_def *cond)
{
   if (nir_src_is_const(nir_src_for_ssa(cond))) {
      if (!nir_src_as_bool(nir_src_for_ssa(cond)))
         ctx->failed = true;
      return;
   }
   ctx->valid_cond =
      ctx->valid_cond ? nir_iand(b, ctx->valid_cond, cond) : cond;
}

static bool
g16_const_u64(nir_def *d, uint64_t *out)
{
   nir_scalar s = nir_scalar_resolved(d, 0);
   if (!nir_scalar_is_const(s))
      return false;
   *out = nir_scalar_as_uint(s);
   return true;
}

static nir_def *
g16_u64_strip_const(nir_def *v, uint64_t *const_out)
{
   uint64_t total = 0;
   for (unsigned iter = 0; iter < 8; iter++) {
      uint64_t cv;
      if (g16_const_u64(v, &cv)) {
         if (total > UINT64_MAX - cv)
            break;
         *const_out = total + cv;
         return NULL;
      }
      nir_scalar s = nir_scalar_resolved(v, 0);
      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iadd)
         break;
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s1)) {
         uint64_t c = nir_scalar_as_uint(s1);
         if (total > UINT64_MAX - c)
            break;
         total += c;
         v = s0.def;
      } else if (nir_scalar_is_const(s0)) {
         uint64_t c = nir_scalar_as_uint(s0);
         if (total > UINT64_MAX - c)
            break;
         total += c;
         v = s1.def;
      } else {
         break;
      }
   }
   *const_out = total;
   return v;
}

static nir_def *
g16_u64_add(nir_builder *b, nir_def *x, nir_def *y)
{
   uint64_t cx, cy;
   if (g16_const_u64(x, &cx) && g16_const_u64(y, &cy))
      return nir_imm_int64(b, cx > UINT64_MAX - cy ? UINT64_MAX : cx + cy);
   if (g16_const_u64(y, &cy)) {
      if (cy == 0)
         return x;
      uint64_t bx = 0;
      nir_def *base = g16_u64_strip_const(x, &bx);
      if (!base)
         return nir_imm_int64(b, bx > UINT64_MAX - cy ? UINT64_MAX : bx + cy);
      if (bx > 0 && bx <= UINT64_MAX - cy)
         return nir_iadd_imm(b, base, bx + cy);
   }
   if (g16_const_u64(x, &cx)) {
      if (cx == 0)
         return y;
      uint64_t by = 0;
      nir_def *base = g16_u64_strip_const(y, &by);
      if (!base)
         return nir_imm_int64(b, by > UINT64_MAX - cx ? UINT64_MAX : by + cx);
      if (by > 0 && by <= UINT64_MAX - cx)
         return nir_iadd_imm(b, base, by + cx);
   }
   return nir_iadd(b, x, y);
}

static nir_def *
g16_u64_mul(nir_builder *b, nir_def *x, nir_def *y)
{
   uint64_t cx, cy;
   if (g16_const_u64(x, &cx) && g16_const_u64(y, &cy)) {
      uint64_t p = (cx != 0 && cy > UINT64_MAX / cx) ? UINT64_MAX : cx * cy;
      return nir_imm_int64(b, p);
   }
   if (g16_const_u64(y, &cy)) {
      if (cy == 0) return nir_imm_int64(b, 0);
      if (cy == 1) return x;
   }
   if (g16_const_u64(x, &cx)) {
      if (cx == 0) return nir_imm_int64(b, 0);
      if (cx == 1) return y;
   }
   return nir_imul(b, x, y);
}

static nir_def *
g16_u64_shl(nir_builder *b, nir_def *x, unsigned k)
{
   if (k == 0)
      return x;
   uint64_t cx;
   if (g16_const_u64(x, &cx)) {
      uint64_t s = (k >= 64 || cx > (UINT64_MAX >> k)) ? UINT64_MAX : (cx << k);
      return nir_imm_int64(b, s);
   }
   return nir_ishl_imm(b, x, k);
}

static nir_def *
g16_u64_shr(nir_builder *b, nir_def *x, unsigned k)
{
   if (k == 0)
      return x;
   uint64_t cx;
   if (g16_const_u64(x, &cx))
      return nir_imm_int64(b, cx >> k);
   return nir_ushr_imm(b, x, k);
}

static nir_def *
g16_u64_min(nir_builder *b, nir_def *x, nir_def *y)
{
   uint64_t cx, cy;
   if (g16_const_u64(x, &cx) && g16_const_u64(y, &cy))
      return nir_imm_int64(b, MIN2(cx, cy));
   if (x == y)
      return x;
   return nir_umin(b, x, y);
}

/* Computes an unconditional static upper bound on a 64-bit NIR SSA value
 * without relying on pending u32 no-wrap guards. Returns false if any
 * subexpression could overflow uint64_t (or uses an unhandled op). */
static bool
g16_u64_static_max_rec(nir_def *v64, unsigned depth, unsigned *budget,
                       uint64_t *out_max)
{
   if (depth > 16 || *budget == 0)
      return false;
   (*budget)--;
   uint64_t cv;
   if (g16_const_u64(v64, &cv)) {
      *out_max = cv;
      return true;
   }
   nir_scalar s = nir_scalar_resolved(v64, 0);
   if (!nir_scalar_is_alu(s))
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_mov:
      return g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                    depth + 1, budget, out_max);
   case nir_op_u2u64: {
      unsigned bits = nir_scalar_chase_alu_src(s, 0).def->bit_size;
      *out_max = bits >= 64 ? UINT64_MAX : ((UINT64_C(1) << bits) - 1);
      return true;
   }
   case nir_op_iadd: {
      uint64_t m0, m1;
      if (!g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                  depth + 1, budget, &m0) ||
          !g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 1).def,
                                  depth + 1, budget, &m1) ||
          m0 > UINT64_MAX - m1)
         return false;
      *out_max = m0 + m1;
      return true;
   }
   case nir_op_imul: {
      uint64_t m0, m1;
      if (!g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                  depth + 1, budget, &m0) ||
          !g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 1).def,
                                  depth + 1, budget, &m1) ||
          (m0 != 0 && m1 > UINT64_MAX / m0))
         return false;
      *out_max = m0 * m1;
      return true;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      unsigned k = nir_scalar_as_uint(sh) & 63;
      uint64_t m0;
      if (!g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                  depth + 1, budget, &m0) ||
          (k > 0 && m0 > (UINT64_MAX >> k)))
         return false;
      *out_max = m0 << k;
      return true;
   }
   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      unsigned k = nir_scalar_as_uint(sh) & 63;
      uint64_t m0;
      if (!g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                  depth + 1, budget, &m0))
         return false;
      *out_max = m0 >> k;
      return true;
   }
   case nir_op_udiv: {
      nir_scalar dv = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(dv) || nir_scalar_as_uint(dv) == 0)
         return false;
      uint64_t m0;
      if (!g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                  depth + 1, budget, &m0))
         return false;
      *out_max = m0 / nir_scalar_as_uint(dv);
      return true;
   }
   case nir_op_umin: {
      uint64_t m0, m1;
      if (!g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                  depth + 1, budget, &m0) ||
          !g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 1).def,
                                  depth + 1, budget, &m1))
         return false;
      *out_max = MIN2(m0, m1);
      return true;
   }
   case nir_op_umax: {
      uint64_t m0, m1;
      if (!g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 0).def,
                                  depth + 1, budget, &m0) ||
          !g16_u64_static_max_rec(nir_scalar_chase_alu_src(s, 1).def,
                                  depth + 1, budget, &m1))
         return false;
      *out_max = MAX2(m0, m1);
      return true;
   }
   default:
      return false;
   }
}

static bool
g16_u64_static_max(nir_def *v64, uint64_t *out_max)
{
   unsigned budget = 128;
   return g16_u64_static_max_rec(v64, 0, &budget, out_max);
}

static nir_def *
g16_u64_max(nir_builder *b, nir_def *x, nir_def *y)
{
   uint64_t cx, cy;
   if (g16_const_u64(x, &cx) && g16_const_u64(y, &cy))
      return nir_imm_int64(b, MAX2(cx, cy));
   if (x == y)
      return x;
   uint64_t bx = 0, by = 0, mx = 0, my = 0;
   nir_def *rx = g16_u64_strip_const(x, &bx);
   nir_def *ry = g16_u64_strip_const(y, &by);
   if (rx && rx == ry && g16_u64_static_max(x, &mx) &&
       g16_u64_static_max(y, &my))
      return bx >= by ? x : y;
   return nir_umax(b, x, y);
}

static bool
g16_u64_is_u32_bounded_rec(nir_def *v64, const struct g16_ub_ctx *ctx,
                           unsigned depth, unsigned *budget)
{
   if (depth > 8 || *budget == 0)
      return false;
   (*budget)--;
   uint64_t cv;
   if (g16_const_u64(v64, &cv))
      return cv <= UINT32_MAX;
   if (ctx && ctx->nowrap_checked && _mesa_set_search(ctx->nowrap_checked, v64))
      return true;
   nir_scalar s = nir_scalar_resolved(v64, 0);
   if (!nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_u2u64 && nir_scalar_chase_alu_src(s, 0).def->bit_size <= 32)
      return true;
   if (op == nir_op_ushr || op == nir_op_udiv)
      return g16_u64_is_u32_bounded_rec(nir_scalar_chase_alu_src(s, 0).def, ctx,
                                        depth + 1, budget);
   if (op == nir_op_umin)
      return g16_u64_is_u32_bounded_rec(nir_scalar_chase_alu_src(s, 0).def, ctx,
                                        depth + 1, budget) ||
             g16_u64_is_u32_bounded_rec(nir_scalar_chase_alu_src(s, 1).def, ctx,
                                        depth + 1, budget);
   return false;
}

static bool
g16_u64_is_u32_bounded(nir_def *v64, const struct g16_ub_ctx *ctx, unsigned depth)
{
   unsigned budget = 32;
   return g16_u64_is_u32_bounded_rec(v64, ctx, depth, &budget);
}

/* Returns true if hi >= lo holds mathematically for all unsigned 64-bit inputs
 * (assuming no 64-bit wrap on hi's subexpressions, which is enforced before
 * emitting the checks). Strictly bounded by *budget to stay O(1) on deep DAGs. */
static bool
g16_u64_dominates_rec(nir_def *hi, nir_def *lo, unsigned depth, unsigned *budget)
{
   if (hi == lo)
      return true;
   uint64_t ch, cl;
   if (g16_const_u64(hi, &ch) && g16_const_u64(lo, &cl))
      return ch >= cl;
   if (depth > 8 || *budget == 0)
      return false;
   (*budget)--;

   uint64_t bh = 0, bl = 0;
   nir_def *rh = g16_u64_strip_const(hi, &bh);
   nir_def *rl = g16_u64_strip_const(lo, &bl);
   if (rh && rl && rh == rl)
      return bh >= bl;
   if (rh && rl && bh >= bl && (bh > 0 || bl > 0) &&
       g16_u64_dominates_rec(rh, rl, depth + 1, budget))
      return true;

   nir_scalar sh = nir_scalar_resolved(hi, 0);
   nir_scalar sl = nir_scalar_resolved(lo, 0);
   if (nir_scalar_is_alu(sh) && nir_scalar_alu_op(sh) == nir_op_iadd) {
      nir_def *h0 = nir_scalar_chase_alu_src(sh, 0).def;
      nir_def *h1 = nir_scalar_chase_alu_src(sh, 1).def;
      if (g16_u64_dominates_rec(h0, lo, depth + 1, budget) ||
          g16_u64_dominates_rec(h1, lo, depth + 1, budget))
         return true;
   }
   if (!nir_scalar_is_alu(sh) || !nir_scalar_is_alu(sl))
      return false;
   nir_op oph = nir_scalar_alu_op(sh);
   nir_op opl = nir_scalar_alu_op(sl);
   if (oph != opl)
      return false;

   switch (oph) {
   case nir_op_iadd:
   case nir_op_imul: {
      nir_def *h0 = nir_scalar_chase_alu_src(sh, 0).def;
      nir_def *h1 = nir_scalar_chase_alu_src(sh, 1).def;
      nir_def *l0 = nir_scalar_chase_alu_src(sl, 0).def;
      nir_def *l1 = nir_scalar_chase_alu_src(sl, 1).def;
      return (g16_u64_dominates_rec(h0, l0, depth + 1, budget) &&
              g16_u64_dominates_rec(h1, l1, depth + 1, budget)) ||
             (g16_u64_dominates_rec(h0, l1, depth + 1, budget) &&
              g16_u64_dominates_rec(h1, l0, depth + 1, budget));
   }
   case nir_op_ushr:
   case nir_op_ishl:
   case nir_op_udiv: {
      nir_scalar hk = nir_scalar_chase_alu_src(sh, 1);
      nir_scalar lk = nir_scalar_chase_alu_src(sl, 1);
      if (nir_scalar_is_const(hk) && nir_scalar_is_const(lk) &&
          nir_scalar_as_uint(hk) == nir_scalar_as_uint(lk)) {
         return g16_u64_dominates_rec(nir_scalar_chase_alu_src(sh, 0).def,
                                      nir_scalar_chase_alu_src(sl, 0).def,
                                      depth + 1, budget);
      }
      return false;
   }
   default:
      return false;
   }
}

static bool
g16_u64_dominates(nir_def *hi, nir_def *lo, unsigned depth)
{
   if (hi == lo)
      return true;
   uint64_t hi_max, lo_max;
   if (!g16_u64_static_max(hi, &hi_max) || !g16_u64_static_max(lo, &lo_max))
      return false;
   unsigned budget = 64;
   return g16_u64_dominates_rec(hi, lo, depth, &budget);
}

static void
g16_check_u32_no_wrap(nir_builder *b, struct g16_ub_ctx *ctx, nir_def *v64)
{
   uint64_t cv;
   if (g16_const_u64(v64, &cv)) {
      if (cv > UINT32_MAX)
         ctx->failed = true;
      return;
   }
   if (g16_u64_is_u32_bounded(v64, ctx, 0))
      return;
   if (!ctx->nowrap_flushed && ctx->nowrap_checked)
      _mesa_set_add(ctx->nowrap_checked, v64);
   util_dynarray_append(&ctx->pending_nowrap, v64);
}

static void
g16_flush_pending_nowrap(nir_builder *b, struct g16_ub_ctx *ctx,
                         unsigned start_idx)
{
   unsigned np = util_dynarray_num_elements(&ctx->pending_nowrap, nir_def *);
   nir_def **plist = util_dynarray_begin(&ctx->pending_nowrap);
   for (unsigned i = start_idx; i < np; i++) {
      nir_def *v = plist[i];
      if (!g16_u64_is_u32_bounded(v, ctx, 0)) {
         g16_and_cond(b, ctx, nir_uge(b, nir_imm_int64(b, UINT32_MAX), v));
         if (ctx->nowrap_checked)
            _mesa_set_add(ctx->nowrap_checked, v);
      }
   }
   ctx->pending_nowrap.size = start_idx * sizeof(nir_def *);
}

static bool
g16_block_is_single_break(nir_block *blk)
{
   if (exec_list_is_empty(&blk->instr_list))
      return false;
   nir_instr *first = nir_block_first_instr(blk);
   nir_instr *last = nir_block_last_instr(blk);
   return first == last && first->type == nir_instr_type_jump &&
          nir_instr_as_jump(first)->type == nir_jump_break;
}

static bool
g16_block_is_empty(nir_block *blk)
{
   return exec_list_is_empty(&blk->instr_list);
}

static bool
g16_match_break_if(nir_if *nif, struct g16_ub_ctx *ctx, bool bottom_tested,
                   unsigned *out_iv, nir_def **out_limit, bool *out_signed)
{
   nir_block *tb = nir_if_first_then_block(nif);
   nir_block *eb = nir_if_first_else_block(nif);
   if (tb != nir_if_last_then_block(nif) || eb != nir_if_last_else_block(nif))
      return false;

   bool break_on_true = false;
   if (g16_block_is_single_break(tb) && g16_block_is_empty(eb))
      break_on_true = true;
   else if (g16_block_is_empty(tb) && g16_block_is_single_break(eb))
      break_on_true = false;
   else
      return false;

   nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      break_on_true = !break_on_true;
      cond = nir_scalar_chase_alu_src(cond, 0);
      if (!nir_scalar_is_alu(cond))
         return false;
      op = nir_scalar_alu_op(cond);
   }

   /* Want "continue while iv < limit" (equivalently "break when iv >= limit"). */
   bool is_signed = false;
   bool want_lt_on_continue = false;
   bool swap_args = false;
   if (!break_on_true) {
      if (op == nir_op_ult) {
         want_lt_on_continue = true;
      } else if (op == nir_op_ilt) {
         want_lt_on_continue = true;
         is_signed = true;
      } else {
         return false;
      }
   } else {
      if (op == nir_op_uge) {
         want_lt_on_continue = true;
      } else if (op == nir_op_ige) {
         want_lt_on_continue = true;
         is_signed = true;
      } else if (op == nir_op_ult) {
         want_lt_on_continue = true;
         swap_args = true;
      } else if (op == nir_op_ilt) {
         want_lt_on_continue = true;
         is_signed = true;
         swap_args = true;
      } else {
         return false;
      }
   }
   (void)want_lt_on_continue;

   nir_scalar lhs = nir_scalar_chase_alu_src(cond, swap_args ? 1 : 0);
   nir_scalar rhs = nir_scalar_chase_alu_src(cond, swap_args ? 0 : 1);
   if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32 ||
       lhs.def->num_components != 1 || rhs.def->num_components != 1 ||
       lhs.comp != 0 || rhs.comp != 0)
      return false;

   /* If swapped (break when limit < iv => continue while iv <= limit), skip. */
   if (swap_args)
      return false;

   for (unsigned i = 0; i < ctx->num_ivs; i++) {
      nir_def *match = bottom_tested ? ctx->ivs[i].next : &ctx->ivs[i].phi->def;
      if (lhs.def == match &&
          g16_is_wg_uniform(rhs.def, ctx->loop_blocks, 0)) {
         *out_iv = i;
         *out_limit = rhs.def;
         *out_signed = is_signed;
         return true;
      }
   }
   return false;
}

static nir_def *
g16_build_ub64(nir_builder *b, nir_scalar s, struct g16_ub_ctx *ctx,
               unsigned depth)
{
   if (ctx->failed || depth > 14 || s.def->bit_size != 32)
      return NULL;

   if (nir_scalar_is_const(s))
      return nir_imm_int64(b, nir_scalar_as_uint(s));

   uintptr_t key = ((uintptr_t)s.def->index << 4) | (s.comp & 0xf);
   struct hash_entry *he = _mesa_hash_table_search(ctx->ub_cache, (void *)key);
   if (he)
      return he->data;

   /* Check bounded affine loop phis. */
   for (unsigned i = 0; i < ctx->num_ivs; i++) {
      if (s.def == &ctx->ivs[i].phi->def && s.comp == 0) {
         _mesa_hash_table_insert(ctx->ub_cache, (void *)key, ctx->ivs[i].ub64);
         return ctx->ivs[i].ub64;
      }
   }

   nir_def *res = NULL;
   nir_instr *instr = nir_def_instr(s.def);

   /* Check bounded thread-local / subgroup intrinsics first. */
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const unsigned wg_x = ctx->nir->info.workgroup_size[0];
      const unsigned wg_y = ctx->nir->info.workgroup_size[1];
      const unsigned wg_z = ctx->nir->info.workgroup_size[2];
      const uint64_t wg_total = (uint64_t)wg_x * wg_y * wg_z;
      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_id:
         if (s.comp < 3 && ctx->nir->info.workgroup_size[s.comp] > 0)
            res = nir_imm_int64(b, ctx->nir->info.workgroup_size[s.comp] - 1);
         break;
      case nir_intrinsic_load_local_invocation_index:
         if (wg_total > 0)
            res = nir_imm_int64(b, wg_total - 1);
         break;
      case nir_intrinsic_load_subgroup_invocation:
         res = nir_imm_int64(b, 31);
         break;
      case nir_intrinsic_load_subgroup_id:
         if (wg_total > 0)
            res = nir_imm_int64(b, DIV_ROUND_UP(wg_total, 32) - 1);
         break;
      case nir_intrinsic_load_global_invocation_id:
         if (s.comp < 3 && ctx->nir->info.workgroup_size[s.comp] > 0) {
            nir_def *wgid = nir_channel(b, nir_load_workgroup_id(b), s.comp);
            nir_def *hi = nir_iadd_imm(
               b,
               nir_imul_imm(b, nir_u2u64(b, wgid),
                            ctx->nir->info.workgroup_size[s.comp]),
               ctx->nir->info.workgroup_size[s.comp] - 1);
            g16_check_u32_no_wrap(b, ctx, hi);
            res = hi;
         }
         break;
      default:
         break;
      }
   }

   /* Workgroup-uniform leaf/expression: exact value before loop. */
   if (!res && g16_is_wg_uniform(s.def, ctx->loop_blocks, 0)) {
      nir_def *u = g16_emit_wg_uniform(b, s.def, ctx);
      if (u) {
         if (u->num_components > 1)
            u = nir_channel(b, u, s.comp);
         res = nir_u2u64(b, u);
      }
   }

   /* Monotonic 32-bit unsigned ALU ops. */
   if (!res && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      switch (op) {
      case nir_op_mov:
         res = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                              depth + 1);
         break;
      case nir_op_u2u32: {
         nir_scalar src = nir_scalar_chase_alu_src(s, 0);
         uint64_t mask = src.def->bit_size < 32
                            ? ((UINT64_C(1) << src.def->bit_size) - 1)
                            : UINT32_MAX;
         if (src.def->bit_size == 32) {
            res = g16_build_ub64(b, src, ctx, depth + 1);
         } else {
            res = nir_imm_int64(b, mask);
         }
         break;
      }
      case nir_op_iadd: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                     depth + 1);
         nir_def *c = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 1), ctx,
                                     depth + 1);
         if (a && c) {
            /* Guard against 64-bit wrap only if either operand can exceed 32 bits
             * (final bound check max_end64 <= u32_bound guarantees <= UINT32_MAX
             * for all monotonic ancestors). */
            if (!g16_u64_is_u32_bounded(a, ctx, 0))
               g16_check_u32_no_wrap(b, ctx, a);
            if (!g16_u64_is_u32_bounded(c, ctx, 0))
               g16_check_u32_no_wrap(b, ctx, c);
            if (ctx->failed)
               return NULL;
            res = g16_u64_add(b, a, c);
         }
         break;
      }
      case nir_op_uadd_sat: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                     depth + 1);
         nir_def *c = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 1), ctx,
                                     depth + 1);
         if (a && c) {
            g16_check_u32_no_wrap(b, ctx, a);
            g16_check_u32_no_wrap(b, ctx, c);
            res = g16_u64_min(b, g16_u64_add(b, a, c),
                              nir_imm_int64(b, UINT32_MAX));
         }
         break;
      }
      case nir_op_usub_sat: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                     depth + 1);
         if (a) {
            g16_check_u32_no_wrap(b, ctx, a);
            res = a;
         }
         break;
      }
      case nir_op_imul:
      case nir_op_amul: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                     depth + 1);
         nir_def *c = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 1), ctx,
                                     depth + 1);
         if (a && c) {
            /* Ensure both operands fit in 32 bits so 64-bit multiply never wraps. */
            g16_check_u32_no_wrap(b, ctx, a);
            g16_check_u32_no_wrap(b, ctx, c);
            if (ctx->failed)
               return NULL;
            res = g16_u64_mul(b, a, c);
         }
         break;
      }
      case nir_op_ishl: {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned k = nir_scalar_as_uint(sh) & 31;
            nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                        depth + 1);
            if (a) {
               g16_check_u32_no_wrap(b, ctx, a);
               res = g16_u64_shl(b, a, k);
            }
         }
         break;
      }
      case nir_op_ushr: {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned k = nir_scalar_as_uint(sh) & 31;
            nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                        depth + 1);
            if (a) {
               g16_check_u32_no_wrap(b, ctx, a);
               res = g16_u64_shr(b, a, k);
            }
         }
         break;
      }
      case nir_op_iand: {
         nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(s1) || nir_scalar_is_const(s0)) {
            nir_scalar non_c = nir_scalar_is_const(s1) ? s0 : s1;
            uint64_t mask =
               nir_scalar_as_uint(nir_scalar_is_const(s1) ? s1 : s0);
            if (mask == 0) {
               res = nir_imm_int64(b, 0);
            } else if (nir_scalar_is_const(non_c)) {
               res = nir_imm_int64(b, nir_scalar_as_uint(non_c) & mask);
            } else if (mask <= 0xffff) {
               /* Small low-bit mask (e.g. x & 0x3f): bound is at most mask
                * even if non_c wraps modulo 2^32, so avoid emitting wrap
                * checks on non_c unless already cached as a tight constant. */
               uint64_t ckey =
                  ((uint64_t)non_c.def->index << 4) | (uint64_t)non_c.comp;
               struct hash_entry *he =
                  _mesa_hash_table_search(ctx->ub_cache, (void *)(uintptr_t)ckey);
               uint64_t ca;
               if (he && g16_const_u64(he->data, &ca)) {
                  unsigned bits = util_last_bit64(ca);
                  uint64_t top_mask =
                     bits >= 64 ? UINT64_MAX : ((UINT64_C(1) << bits) - 1);
                  res = nir_imm_int64(b, MIN2(ca, top_mask & mask));
               } else {
                  res = nir_imm_int64(b, mask);
               }
            } else {
               /* High-bit mask (e.g. x & 0xffffffe0): intersect with ub64(non_c)
                * so alignment masks do not explode the upper bound to ~4 GiB. */
               nir_def *a = g16_build_ub64(b, non_c, ctx, depth + 1);
               if (a) {
                  g16_check_u32_no_wrap(b, ctx, a);
                  uint64_t ca;
                  if (g16_const_u64(a, &ca)) {
                     unsigned bits = util_last_bit64(ca);
                     uint64_t top_mask =
                        bits >= 64 ? UINT64_MAX : ((UINT64_C(1) << bits) - 1);
                     res = nir_imm_int64(b, MIN2(ca, top_mask & mask));
                  } else {
                     res = g16_u64_min(b, a, nir_imm_int64(b, mask));
                  }
               } else {
                  res = nir_imm_int64(b, mask);
               }
            }
         } else {
            nir_def *a = g16_build_ub64(b, s0, ctx, depth + 1);
            nir_def *c = g16_build_ub64(b, s1, ctx, depth + 1);
            if (a && c) {
               g16_check_u32_no_wrap(b, ctx, a);
               g16_check_u32_no_wrap(b, ctx, c);
               res = g16_u64_min(b, a, c);
            }
         }
         break;
      }
      case nir_op_ior: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                     depth + 1);
         nir_def *c = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 1), ctx,
                                     depth + 1);
         if (a && c) {
            g16_check_u32_no_wrap(b, ctx, a);
            g16_check_u32_no_wrap(b, ctx, c);
            uint64_t va, vc;
            if (g16_const_u64(a, &va) && g16_const_u64(c, &vc)) {
               unsigned bits = util_last_bit64(va | vc);
               uint64_t bound =
                  bits >= 32 ? UINT32_MAX : (bits ? ((UINT64_C(1) << bits) - 1) : 0);
               res = nir_imm_int64(b, MIN2(bound, va + vc));
            } else {
               res = g16_u64_min(b, g16_u64_add(b, a, c),
                                 nir_imm_int64(b, UINT32_MAX));
            }
         }
         break;
      }
      case nir_op_umin: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                     depth + 1);
         nir_def *c = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 1), ctx,
                                     depth + 1);
         if (a && c) {
            g16_check_u32_no_wrap(b, ctx, a);
            g16_check_u32_no_wrap(b, ctx, c);
            res = g16_u64_min(b, a, c);
         }
         break;
      }
      case nir_op_umax: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                     depth + 1);
         nir_def *c = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 1), ctx,
                                     depth + 1);
         if (a && c)
            res = g16_u64_max(b, a, c);
         break;
      }
      case nir_op_udiv: {
         nir_scalar d = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(d) && nir_scalar_as_uint(d) > 0) {
            uint64_t dv = nir_scalar_as_uint(d);
            nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                        depth + 1);
            if (a) {
               g16_check_u32_no_wrap(b, ctx, a);
               uint64_t ca;
               res = g16_const_u64(a, &ca) ? nir_imm_int64(b, ca / dv)
                                           : nir_udiv_imm(b, a, dv);
            }
         }
         break;
      }
      case nir_op_umod: {
         nir_scalar d = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(d) && nir_scalar_as_uint(d) > 0) {
            uint64_t m = nir_scalar_as_uint(d) - 1;
            nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0), ctx,
                                        depth + 1);
            if (a) {
               g16_check_u32_no_wrap(b, ctx, a);
               res = g16_u64_min(b, a, nir_imm_int64(b, m));
            } else {
               res = nir_imm_int64(b, m);
            }
         }
         break;
      }
      case nir_op_ubitfield_extract: {
         nir_scalar off = nir_scalar_chase_alu_src(s, 1);
         nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
         if (nir_scalar_is_const(bits)) {
            unsigned w = nir_scalar_as_uint(bits);
            uint64_t mask =
               w >= 32 ? UINT32_MAX : (w ? ((UINT64_C(1) << w) - 1) : 0);
            if (nir_scalar_is_const(off)) {
               unsigned o = nir_scalar_as_uint(off) & 31;
               nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 0),
                                           ctx, depth + 1);
               if (a) {
                  g16_check_u32_no_wrap(b, ctx, a);
                  res = g16_u64_min(b, g16_u64_shr(b, a, o),
                                    nir_imm_int64(b, mask));
               }
            }
            if (!res)
               res = nir_imm_int64(b, mask);
         }
         break;
      }
      case nir_op_bcsel: {
         nir_def *a = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 1), ctx,
                                     depth + 1);
         nir_def *c = g16_build_ub64(b, nir_scalar_chase_alu_src(s, 2), ctx,
                                     depth + 1);
         if (a && c)
            res = g16_u64_max(b, a, c);
         break;
      }
      default:
         break;
      }
   }

   if (ctx->failed)
      return NULL;

   if (res)
      _mesa_hash_table_insert(ctx->ub_cache, (void *)key, res);
   return res;
}

static nir_def *
g16_emit_unbounded_addr(nir_builder *b, nir_def *base, nir_scalar off,
                        struct set *loop_blocks, unsigned depth)
{
   /* g16_build_ub64() short-circuits workgroup-uniform expressions to their
    * 32-bit wrapped value without proving inner imul/amul/uadd_sat terms do
    * not overflow u32, so keep the 32-bit offset un-widened here. */
   if (g16_is_wg_uniform(off.def, loop_blocks, 0))
      return nir_iadd(b, base, nir_u2u64(b, nir_mov_scalar(b, off)));

   if (depth > 0 && is_op(off, nir_op_uadd_sat)) {
      nir_scalar s0 = nir_scalar_chase_alu_src(off, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(off, 1);
      if (nir_scalar_is_const(s1)) {
         return nir_iadd_imm(
            b, g16_emit_unbounded_addr(b, base, s0, loop_blocks, depth - 1),
            nir_scalar_as_uint(s1));
      }
      if (nir_scalar_is_const(s0)) {
         return nir_iadd_imm(
            b, g16_emit_unbounded_addr(b, base, s1, loop_blocks, depth - 1),
            nir_scalar_as_uint(s0));
      }
   }
   if (is_op(off, nir_op_amul) || is_op(off, nir_op_imul)) {
      nir_scalar s0 = nir_scalar_chase_alu_src(off, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(off, 1);
      nir_scalar idx, c;
      bool found = false;
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         idx = s0;
         c = s1;
         found = true;
      } else if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
         idx = s1;
         c = s0;
         found = true;
      }
      if (found) {
         uint64_t stride = nir_scalar_as_uint(c);
         if (stride >= 2 && stride <= 16 &&
             util_is_power_of_two_nonzero(stride)) {
            nir_def *idx_val = nir_mov_scalar(b, idx);
            return nir_iadd(b, base,
                            nir_ishl_imm(b, nir_u2u64(b, idx_val),
                                         ffs((int)stride) - 1));
         }
      }
   }
   return nir_iadd(b, base, nir_u2u64(b, nir_mov_scalar(b, off)));
}

struct g16_proved_load {
   nir_intrinsic_instr *intr;
   struct g16_bound_key bkey;
   unsigned buf_idx;
   unsigned load_size;
};

struct g16_buf_base_end {
   nir_def *base; /* NULL means pure constant end */
   uint64_t max_const;
};

struct g16_buf_req {
   struct g16_bound_key bkey;
   struct g16_buf_base_end ends[16];
   unsigned num_ends;
   nir_def *max_end64;
};

static void
g16_buf_record_end(nir_builder *b, struct g16_buf_req *br, nir_def *end64)
{
   uint64_t c = 0;
   nir_def *base = g16_u64_strip_const(end64, &c);
   for (unsigned i = 0; i < br->num_ends; i++) {
      if (br->ends[i].base == base) {
         if (c > br->ends[i].max_const)
            br->ends[i].max_const = c;
         return;
      }
   }
   if (br->num_ends < ARRAY_SIZE(br->ends)) {
      br->ends[br->num_ends++] = (struct g16_buf_base_end){
         .base = base,
         .max_const = c,
      };
      return;
   }
   /* Overflow fallback: merge directly into max_end64. */
   br->max_end64 = br->max_end64 ? g16_u64_max(b, br->max_end64, end64) : end64;
}

struct g16_aligned_stride_idx {
   nir_def *idx;
   nir_def *row_off;
   nir_def *row_mul;
   nir_scalar row_arg;
   nir_def *row_base;
   uint32_t row_delta;
   bool row_factored;
   nir_def *k_a;
   nir_def *k_b; /* optional second term when idx = (k_a + row_off) + k_b */
   nir_scalar stride_u;
   nir_def *stride_pre;
   uint8_t sh;
   uint8_t B;
};

static bool
g16_match_row_stride_off(nir_def *def, struct g16_ub_ctx *ctx,
                         nir_scalar *stride_out, uint8_t *sh_out,
                         nir_def **row_mul_out, nir_scalar *row_arg_out,
                         nir_def **row_base_out, uint32_t *row_delta_out)
{
   nir_scalar s = nir_scalar_resolved(def, 0);
   uint8_t sh = 0;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_ushr) {
      nir_scalar sh_s = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh_s))
         return false;
      uint32_t k = (uint32_t)nir_scalar_as_uint(sh_s);
      if (k == 0 || k > 4)
         return false;
      sh = (uint8_t)k;
      s = nir_scalar_chase_alu_src(s, 0);
   }
   if (!nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_imul && op != nir_op_amul)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      nir_scalar cand = nir_scalar_chase_alu_src(s, i);
      if (!nir_scalar_is_const(cand) && cand.def->bit_size == 32 &&
          g16_is_wg_uniform(cand.def, ctx->loop_blocks, 8)) {
         nir_scalar r = nir_scalar_chase_alu_src(s, 1 - i);
         *stride_out = cand;
         *sh_out = sh;
         *row_mul_out = s.def;
         *row_arg_out = r;
         *row_base_out = NULL;
         *row_delta_out = 0;
         if (r.def->bit_size == 32 && r.def->num_components == 1) {
            if (nir_scalar_is_alu(r) && nir_scalar_alu_op(r) == nir_op_iadd) {
               for (unsigned j = 0; j < 2; j++) {
                  nir_scalar c_s = nir_scalar_chase_alu_src(r, j);
                  nir_scalar b_s = nir_scalar_chase_alu_src(r, 1 - j);
                  if (nir_scalar_is_const(c_s) && b_s.def->bit_size == 32 &&
                      b_s.def->num_components == 1 &&
                      !_mesa_set_search(ctx->loop_blocks,
                                        nir_def_instr(b_s.def)->block)) {
                     *row_base_out = b_s.def;
                     *row_delta_out = (uint32_t)nir_scalar_as_uint(c_s);
                     break;
                  }
               }
            }
            if (!*row_base_out &&
                !_mesa_set_search(ctx->loop_blocks,
                                  nir_def_instr(r.def)->block)) {
               *row_base_out = r.def;
               *row_delta_out = 0;
            }
         }
         return true;
      }
   }
   return false;
}

/* Match 2-term (row_off + k_a) or 3-term ((k_a + row_off) + k_b) sum. */
static bool
g16_match_stride_idx_sum(nir_alu_instr *alu, struct g16_ub_ctx *ctx,
                         nir_def **row_off_out, nir_def **row_mul_out,
                         nir_scalar *row_arg_out, nir_def **row_base_out,
                         uint32_t *row_delta_out, nir_def **k_a_out,
                         nir_def **k_b_out, nir_scalar *stride_out,
                         uint8_t *sh_out)
{
   nir_def *s0 = alu->src[0].src.ssa;
   nir_def *s1 = alu->src[1].src.ssa;
   if (s0->num_components != 1 || s1->num_components != 1)
      return false;
   if (g16_match_row_stride_off(s0, ctx, stride_out, sh_out, row_mul_out,
                                row_arg_out, row_base_out, row_delta_out)) {
      *row_off_out = s0;
      *k_a_out = s1;
      *k_b_out = NULL;
      return true;
   }
   if (g16_match_row_stride_off(s1, ctx, stride_out, sh_out, row_mul_out,
                                row_arg_out, row_base_out, row_delta_out)) {
      *row_off_out = s1;
      *k_a_out = s0;
      *k_b_out = NULL;
      return true;
   }
   /* Try one level of nested iadd: (a + b) + other. */
   for (unsigned i = 0; i < 2; i++) {
      nir_def *inner = i == 0 ? s0 : s1;
      nir_def *outer = i == 0 ? s1 : s0;
      nir_instr *ii = nir_def_instr(inner);
      if (ii->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *ia = nir_instr_as_alu(ii);
      if (ia->op != nir_op_iadd || ia->def.bit_size != 32 ||
          ia->def.num_components != 1)
         continue;
      nir_def *a = ia->src[0].src.ssa;
      nir_def *b = ia->src[1].src.ssa;
      if (a->num_components != 1 || b->num_components != 1)
         continue;
      if (g16_match_row_stride_off(a, ctx, stride_out, sh_out, row_mul_out,
                                   row_arg_out, row_base_out, row_delta_out)) {
         *row_off_out = a;
         *k_a_out = b;
         *k_b_out = outer;
         return true;
      }
      if (g16_match_row_stride_off(b, ctx, stride_out, sh_out, row_mul_out,
                                   row_arg_out, row_base_out, row_delta_out)) {
         *row_off_out = b;
         *k_a_out = a;
         *k_b_out = outer;
         return true;
      }
   }
   return false;
}

static nir_def *
g16_remap_def(struct hash_table *remap, nir_def *def)
{
   struct hash_entry *he = _mesa_hash_table_search(remap, def);
   return he ? (nir_def *)he->data : def;
}

static bool
g16_try_version_bounded_loop(nir_shader *nir, nir_function_impl *impl,
                             nir_loop *loop, const struct set *loop_blocks)
{
   if (nir->info.workgroup_size_variable ||
       nir->info.workgroup_size[0] == 0 ||
       nir->info.workgroup_size[1] == 0 ||
       nir->info.workgroup_size[2] == 0)
      return false;

   nir_block *header = nir_loop_first_block(loop);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   if (!header || !preheader ||
       util_dynarray_num_elements(&header->predecessors, nir_block *) != 2)
      return false;

   nir_block *latch = NULL;
   util_dynarray_foreach(&header->predecessors, nir_block *, pp) {
      nir_block *pred = *pp;
      if (pred != preheader && _mesa_set_search(loop_blocks, pred))
         latch = pred;
   }
   if (!latch)
      return false;

   struct g16_ub_ctx ctx = {
      .nir = nir,
      .loop_blocks = loop_blocks,
      .u_cache = _mesa_pointer_hash_table_create(NULL),
      .ub_cache = _mesa_pointer_hash_table_create(NULL),
      .nowrap_checked = _mesa_pointer_set_create(NULL),
      .pending_nowrap = UTIL_DYNARRAY_INIT,
   };

   /* Collect affine 32-bit induction phis in the loop header. */
   nir_foreach_phi(phi, header) {
      if (phi->def.bit_size != 32 || phi->def.num_components != 1)
         continue;
      if (ctx.num_ivs == ARRAY_SIZE(ctx.ivs))
         break;

      nir_def *init = NULL, *next = NULL;
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == preheader)
            init = psrc->src.ssa;
         else if (psrc->pred == latch)
            next = psrc->src.ssa;
      }
      if (!init || !next || !g16_is_wg_uniform(init, loop_blocks, 0))
         continue;

      nir_scalar ns = nir_scalar_resolved(next, 0);
      if (!is_op(ns, nir_op_iadd))
         continue;
      nir_scalar a0 = nir_scalar_chase_alu_src(ns, 0);
      nir_scalar a1 = nir_scalar_chase_alu_src(ns, 1);
      uint64_t step = 0;
      if (a0.def == &phi->def && a0.comp == 0 && nir_scalar_is_const(a1))
         step = nir_scalar_as_uint(a1);
      else if (a1.def == &phi->def && a1.comp == 0 && nir_scalar_is_const(a0))
         step = nir_scalar_as_uint(a0);
      if (step == 0 || step > (1u << 24))
         continue;

      ctx.ivs[ctx.num_ivs++] = (struct g16_iv_phi){
         .phi = phi,
         .init = init,
         .next = next,
         .step = (uint32_t)step,
      };
   }

   if (ctx.num_ivs == 0) {
      _mesa_hash_table_destroy(ctx.u_cache, NULL);
      _mesa_hash_table_destroy(ctx.ub_cache, NULL);
   _mesa_set_destroy(ctx.nowrap_checked, NULL);
   util_dynarray_fini(&ctx.pending_nowrap);
      return false;
   }

   /* Find top-tested or bottom-tested trip-count exit. */
   unsigned trip_iv = 0;
   nir_def *limit_def = NULL;
   bool trip_signed = false;
   bool found_trip = false;
   bool top_tested = false;

   nir_cf_node *after_hdr = nir_cf_node_next(&header->cf_node);
   if (after_hdr && after_hdr->type == nir_cf_node_if) {
      found_trip = g16_match_break_if(nir_cf_node_as_if(after_hdr), &ctx, false,
                                      &trip_iv, &limit_def, &trip_signed);
      top_tested = found_trip;
   }
   if (!found_trip) {
      nir_cf_node *before_latch = nir_cf_node_prev(&latch->cf_node);
      if (before_latch && before_latch->type == nir_cf_node_if) {
         found_trip = g16_match_break_if(nir_cf_node_as_if(before_latch), &ctx,
                                         true, &trip_iv, &limit_def,
                                         &trip_signed);
      }
   }

   if (!found_trip) {
      _mesa_hash_table_destroy(ctx.u_cache, NULL);
      _mesa_hash_table_destroy(ctx.ub_cache, NULL);
   _mesa_set_destroy(ctx.nowrap_checked, NULL);
   util_dynarray_fini(&ctx.pending_nowrap);
      return false;
   }

   /* Collect candidate bounded loads with invariant WG-uniform bounds.
    * In a top-tested loop, the header block runs on the exit iteration
    * (t_max + 1), outside the proved IV upper bound, so skip it. */
   struct util_dynarray ploads;
   util_dynarray_init(&ploads, NULL);
   struct g16_buf_req bufs[6];
   unsigned num_bufs = 0;
   bool too_many_bufs = false;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      /* In a top-tested loop, header executes before the exit check on the
       * exiting iteration (where iv >= limit > ub64), so never uncheck loads
       * in header. */
      if (top_tested && block == header)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_global_bounded &&
             intr->intrinsic != nir_intrinsic_load_global_constant_bounded)
            continue;
         nir_def *off = intr->src[1].ssa;
         nir_def *bound = intr->src[2].ssa;
         if (off->bit_size != 32 || off->num_components != 1)
            continue;
         const unsigned load_size =
            intr->num_components * (intr->def.bit_size / 8);
         if (load_size == 0 || load_size > 16)
            continue;
         struct g16_bound_key bkey;
         if (!g16_parse_invariant_bound(
                bound, loop_blocks,
                nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node)), &bkey))
            continue;
         if (bkey.is_hoisted_load)
            continue;
         if (!bkey.is_desc && !g16_is_wg_uniform(bkey.outside_def, loop_blocks, 0))
            continue;

         int bidx = -1;
         for (unsigned k = 0; k < num_bufs; k++) {
            if (g16_bound_keys_equal(&bufs[k].bkey, &bkey)) {
               bidx = (int)k;
               break;
            }
         }
         if (bidx < 0) {
            if (num_bufs == ARRAY_SIZE(bufs)) {
               too_many_bufs = true;
               break;
            }
            bidx = (int)num_bufs++;
            bufs[bidx] = (struct g16_buf_req){.bkey = bkey, .max_end64 = NULL};
         }
         struct g16_proved_load pl = {
            .intr = intr,
            .bkey = bkey,
            .buf_idx = (unsigned)bidx,
            .load_size = load_size,
         };
         util_dynarray_append(&ploads, pl);
      }
      if (too_many_bufs)
         break;
   }

   unsigned total_cands =
      util_dynarray_num_elements(&ploads, struct g16_proved_load);
   if (too_many_bufs || total_cands < 4) {
      util_dynarray_fini(&ploads);
      _mesa_hash_table_destroy(ctx.u_cache, NULL);
      _mesa_hash_table_destroy(ctx.ub_cache, NULL);
   _mesa_set_destroy(ctx.nowrap_checked, NULL);
   util_dynarray_fini(&ctx.pending_nowrap);
      return false;
   }

   /* Build workgroup-uniform trip bound and per-load 64-bit upper bounds into
    * a temporary pre-loop insertion point (rolled back if too few prove). */
   nir_block *pre_blk = nir_loop_predecessor_block(loop);
   nir_instr *saved_last = nir_block_last_instr(pre_blk);
   nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));

   nir_def *trip_init = g16_emit_wg_uniform(&b, ctx.ivs[trip_iv].init, &ctx);
   nir_def *trip_lim = g16_emit_wg_uniform(&b, limit_def, &ctx);
   const uint32_t trip_step = ctx.ivs[trip_iv].step;
   if (!trip_init || !trip_lim)
      ctx.failed = true;

   if (!ctx.failed) {
      if (trip_signed) {
         g16_and_cond(&b, &ctx, nir_ige_imm(&b, trip_init, 0));
         g16_and_cond(&b, &ctx, nir_ilt(&b, trip_init, trip_lim));
         g16_and_cond(&b, &ctx,
                      nir_ule_imm(&b, nir_u2u64(&b, trip_lim),
                                  (uint64_t)INT32_MAX - trip_step + 1));
      } else {
         g16_and_cond(&b, &ctx, nir_ult(&b, trip_init, trip_lim));
         g16_and_cond(&b, &ctx,
                      nir_ule_imm(&b, nir_u2u64(&b, trip_lim),
                                  (uint64_t)UINT32_MAX - trip_step + 1));
      }
      /* t_max = (max(limit, init+1) - 1 - init) / step (safe even if init >= limit). */
      nir_def *span =
         nir_usub_sat(&b, nir_usub_sat(&b, trip_lim, nir_imm_int(&b, 1)),
                      trip_init);
      nir_def *t_max32 = util_is_power_of_two_nonzero(trip_step)
                            ? nir_ushr_imm(&b, span, ffs((int)trip_step) - 1)
                            : nir_udiv_imm(&b, span, trip_step);
      nir_def *t_max64 = nir_u2u64(&b, t_max32);

      for (unsigned i = 0; i < ctx.num_ivs; i++) {
         nir_def *init_u = g16_emit_wg_uniform(&b, ctx.ivs[i].init, &ctx);
         if (!init_u) {
            ctx.failed = true;
            break;
         }
         nir_def *ub = nir_iadd(&b, nir_u2u64(&b, init_u),
                                nir_imul_imm(&b, t_max64, ctx.ivs[i].step));
         g16_check_u32_no_wrap(&b, &ctx, ub);
         ctx.ivs[i].ub64 = ub;
      }
   }

   struct util_dynarray proved;
   util_dynarray_init(&proved, NULL);
   if (!ctx.failed) {
      util_dynarray_foreach(&ploads, struct g16_proved_load, pl) {
         /* Strip top-level uadd_sat(base, const_c) into (base, c + load_size):
          * since load_size >= 1 and bound <= UINT32_MAX,
          * min(ub(base) + c, UINT32_MAX) + load_size <= bound is exact iff
          * ub(base) + c + load_size <= bound. */
         nir_scalar off_s = nir_scalar_resolved(pl->intr->src[1].ssa, 0);
         uint64_t extra_const = pl->load_size;
         if (is_op(off_s, nir_op_uadd_sat)) {
            nir_scalar a0 = nir_scalar_chase_alu_src(off_s, 0);
            nir_scalar a1 = nir_scalar_chase_alu_src(off_s, 1);
            if (nir_scalar_is_const(a1)) {
               extra_const += nir_scalar_as_uint(a1);
               off_s = a0;
            } else if (nir_scalar_is_const(a0)) {
               extra_const += nir_scalar_as_uint(a0);
               off_s = a1;
            }
         }
         nir_def *off_ub = g16_build_ub64(&b, off_s, &ctx, 0);
         if (off_ub && !ctx.failed)
            g16_check_u32_no_wrap(&b, &ctx, off_ub);
         if (!off_ub || ctx.failed) {
            ctx.failed = false;
            continue;
         }
         nir_def *end64 = g16_u64_add(&b, off_ub, nir_imm_int64(&b, extra_const));
         g16_buf_record_end(&b, &bufs[pl->buf_idx], end64);
         util_dynarray_append(&proved, *pl);
      }
      for (unsigned k = 0; k < num_bufs; k++) {
         struct g16_buf_req *br = &bufs[k];
         nir_def *cand[16];
         bool keep[16];
         unsigned nc = br->num_ends;
         for (unsigned i = 0; i < nc; i++) {
            cand[i] = br->ends[i].base
                         ? g16_u64_add(&b, br->ends[i].base,
                                       nir_imm_int64(&b, br->ends[i].max_const))
                         : nir_imm_int64(&b, br->ends[i].max_const);
            keep[i] = true;
         }
         for (unsigned i = 0; i < nc; i++) {
            if (!keep[i])
               continue;
            for (unsigned j = 0; j < nc; j++) {
               if (i == j || !keep[j])
                  continue;
               if (g16_u64_dominates(cand[j], cand[i], 0)) {
                  keep[i] = false;
                  break;
               }
            }
         }
         for (unsigned i = 0; i < nc; i++) {
            if (!keep[i])
               continue;
            br->max_end64 =
               br->max_end64 ? g16_u64_max(&b, br->max_end64, cand[i]) : cand[i];
         }
      }

      /* Emit only maximal pending u32 no-wrap checks (if hi >= lo mathematically
       * and hi <= UINT32_MAX, then lo <= UINT32_MAX automatically; also skip any
       * check dominated by a buffer's max_end64 which is bounded by u32 bound). */
      unsigned np = util_dynarray_num_elements(&ctx.pending_nowrap, nir_def *);
      nir_def **plist = util_dynarray_begin(&ctx.pending_nowrap);
      for (unsigned i = 0; i < np; i++) {
         nir_def *v = plist[i];
         bool dominated = false;
         for (unsigned k = 0; k < num_bufs && !dominated; k++) {
            if (bufs[k].max_end64 && g16_u64_dominates(bufs[k].max_end64, v, 0))
               dominated = true;
         }
         for (unsigned j = 0; j < np && !dominated; j++) {
            if (j == i || !plist[j])
               continue;
            if (plist[j] == v) {
               if (j < i)
                  dominated = true;
            } else if (g16_u64_dominates(plist[j], v, 0)) {
               dominated = true;
            }
         }
         if (dominated) {
            plist[i] = NULL;
         } else {
            g16_and_cond(&b, &ctx,
                         nir_uge(&b, nir_imm_int64(&b, UINT32_MAX), v));
         }
      }
      util_dynarray_clear(&ctx.pending_nowrap);
      ctx.nowrap_flushed = true;
   }

   unsigned n_proved =
      util_dynarray_num_elements(&proved, struct g16_proved_load);
   if (ctx.failed || n_proved < 4) {
      /* Clean up speculative pre-loop instructions we inserted. */
      nir_instr *cur = nir_block_last_instr(pre_blk);
      while (cur && cur != saved_last) {
         nir_instr *prev = nir_instr_prev(cur);
         nir_instr_remove(cur);
         cur = prev;
      }
      util_dynarray_fini(&proved);
      util_dynarray_fini(&ploads);
      _mesa_hash_table_destroy(ctx.u_cache, NULL);
      _mesa_hash_table_destroy(ctx.ub_cache, NULL);
   _mesa_set_destroy(ctx.nowrap_checked, NULL);
   util_dynarray_fini(&ctx.pending_nowrap);
      return false;
   }

   /* Emit per-descriptor max_end64 <= bound checks (workgroup-uniform). */
   for (unsigned k = 0; k < num_bufs; k++) {
      if (!bufs[k].max_end64)
         continue;
      nir_def *bound_val;
      if (!bufs[k].bkey.is_desc) {
         nir_def *def = g16_emit_wg_uniform(&b, bufs[k].bkey.outside_def, &ctx);
         bound_val = def ? nir_channel(&b, def, bufs[k].bkey.outside_comp) : NULL;
      } else {
         nir_def *ds =
            nir_load_descriptor_set_agx(&b, bufs[k].bkey.desc_set);
         nir_def *vec = nir_load_global_constant_offset(
            &b, bufs[k].bkey.num_comps, bufs[k].bkey.bit_size, ds,
            nir_imm_int(&b, bufs[k].bkey.desc_offset),
            .align_mul = bufs[k].bkey.align_mul,
            .align_offset = bufs[k].bkey.align_offset,
            .access = bufs[k].bkey.access);
         bound_val = nir_channel(&b, vec, bufs[k].bkey.comp);
      }
      if (!bound_val) {
         ctx.failed = true;
         break;
      }
      g16_and_cond(&b, &ctx,
                   nir_uge(&b, nir_u2u64(&b, bound_val), bufs[k].max_end64));
   }

   if (ctx.failed || !ctx.valid_cond) {
      nir_instr *cur = nir_block_last_instr(pre_blk);
      while (cur && cur != saved_last) {
         nir_instr *prev = nir_instr_prev(cur);
         nir_instr_remove(cur);
         cur = prev;
      }
      util_dynarray_fini(&proved);
      util_dynarray_fini(&ploads);
      _mesa_hash_table_destroy(ctx.u_cache, NULL);
      _mesa_hash_table_destroy(ctx.ub_cache, NULL);
   _mesa_set_destroy(ctx.nowrap_checked, NULL);
   util_dynarray_fini(&ctx.pending_nowrap);
      return false;
   }

   /* Detect multi-row uniform-stride index patterns inside the fast loop:
    *   idx_r = ushr(imul(row_r, uniform_S), sh) + k_col
    * used by ushr(idx_r, B) and low-bit masks (< 2^B). Guarding on the single
    * workgroup-uniform condition (uniform_S & ((1 << (B + sh)) - 1)) == 0
    * guarantees every row_off_r has its low B bits identically zero, so all
    * rows share one low-bit decode of k_col and split (row_off_r >> B) from
    * (k_col >> B) without carry (when idx_r is already proved non-wrapping). */
   struct util_dynarray stride_idxs;
   util_dynarray_init(&stride_idxs, NULL);
   {
      struct util_dynarray cands;
      util_dynarray_init(&cands, NULL);
      set_foreach(loop_blocks, entry) {
         nir_block *blk = (nir_block *)entry->key;
         if (top_tested && blk == header)
            continue;
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
                alu->def.num_components != 1)
               continue;

            nir_def *row_off = NULL, *row_mul = NULL, *row_base = NULL;
            nir_scalar row_arg = {0};
            nir_def *k_a = NULL, *k_b = NULL;
            uint32_t row_delta = 0;
            nir_scalar stride_u = {0};
            uint8_t sh = 0;
            if (!g16_match_stride_idx_sum(alu, &ctx, &row_off, &row_mul,
                                          &row_arg, &row_base, &row_delta,
                                          &k_a, &k_b, &stride_u, &sh))
               continue;

            /* Find block-shift B (4 <= B <= 10, B + sh <= 12) from a
             * ushr(idx, B) user paired with at least one low-bit (< B) user. */
            uint8_t best_B = 0;
            nir_foreach_use(use, &alu->def) {
               nir_instr *ui = nir_src_use_instr(use);
               if (ui->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *ualu = nir_instr_as_alu(ui);
               if (ualu->def.num_components != 1 || ualu->def.bit_size != 32)
                  continue;
               if (ualu->op != nir_op_ushr || ualu->src[0].src.ssa != &alu->def)
                  continue;
               nir_scalar b_s =
                  nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), 1);
               if (!nir_scalar_is_const(b_s))
                  continue;
               uint32_t bv = (uint32_t)nir_scalar_as_uint(b_s);
               if (bv < 4 || bv > 10 || bv + sh > 12)
                  continue;
               if (bv > best_B)
                  best_B = (uint8_t)bv;
            }
            if (!best_B)
               continue;
            bool has_low_use = false;
            uint32_t lm = (1u << best_B) - 1u;
            nir_foreach_use(use, &alu->def) {
               nir_instr *ui = nir_src_use_instr(use);
               if (ui->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *ualu = nir_instr_as_alu(ui);
               if (ualu->def.num_components != 1 || ualu->def.bit_size != 32)
                  continue;
               if (ualu->op == nir_op_iand) {
                  unsigned o = ualu->src[0].src.ssa == &alu->def ? 1 : 0;
                  nir_scalar ms =
                     nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), o);
                  if (nir_scalar_is_const(ms) && nir_scalar_as_uint(ms) <= lm)
                     has_low_use = true;
               } else if (ualu->op == nir_op_ubitfield_extract &&
                          ualu->src[0].src.ssa == &alu->def) {
                  nir_scalar off_s =
                     nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), 1);
                  nir_scalar bits_s =
                     nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), 2);
                  if (nir_scalar_is_const(off_s) && nir_scalar_is_const(bits_s) &&
                      nir_scalar_as_uint(off_s) + nir_scalar_as_uint(bits_s) <=
                         best_B)
                     has_low_use = true;
               } else if (ualu->op == nir_op_ushr &&
                          ualu->src[0].src.ssa == &alu->def) {
                  nir_scalar ks =
                     nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), 1);
                  if (nir_scalar_is_const(ks) && nir_scalar_as_uint(ks) < best_B)
                     has_low_use = true;
               }
            }
            if (!has_low_use)
               continue;

            struct g16_aligned_stride_idx item = {
               .idx = &alu->def,
               .row_off = row_off,
               .row_mul = row_mul,
               .row_arg = row_arg,
               .row_base = row_base,
               .row_delta = row_delta,
               .k_a = k_a,
               .k_b = k_b,
               .stride_u = stride_u,
               .sh = sh,
               .B = best_B,
            };
            util_dynarray_append(&cands, item);
         }
      }

      unsigned nc = util_dynarray_num_elements(&cands, struct g16_aligned_stride_idx);
      struct g16_aligned_stride_idx *ca = cands.data;
      bool emitted_guard = false;
      nir_scalar guard_stride = {0};
      nir_def *guard_stride_pre = NULL;
      uint32_t guard_mask = 0;
      for (unsigned i = 0; i < nc; i++) {
         unsigned cnt = 0;
         unsigned base_cnt = 0;
         for (unsigned j = 0; j < nc; j++) {
            if (ca[j].stride_u.def == ca[i].stride_u.def &&
                ca[j].stride_u.comp == ca[i].stride_u.comp &&
                ca[j].sh == ca[i].sh && ca[j].B == ca[i].B &&
                ca[j].k_a == ca[i].k_a && ca[j].k_b == ca[i].k_b) {
               cnt++;
               if (ca[i].row_base && ca[j].row_base == ca[i].row_base)
                  base_cnt++;
            }
         }
         if (cnt < 2)
            continue;
         uint32_t mask = (1u << (ca[i].B + ca[i].sh)) - 1u;
         if (emitted_guard &&
             (ca[i].stride_u.def != guard_stride.def ||
              ca[i].stride_u.comp != guard_stride.comp ||
              mask != guard_mask))
            continue;

         nir_def *u_pre = guard_stride_pre;
         if (!emitted_guard) {
            nir_def *u_vec = g16_emit_wg_uniform(&b, ca[i].stride_u.def, &ctx);
            if (!u_vec || ctx.failed) {
               ctx.failed = false;
               continue;
            }
            u_pre = u_vec->num_components == 1
                       ? u_vec
                       : nir_channel(&b, u_vec, ca[i].stride_u.comp);
         }

         /* Verify idx_r = row_off + k_a (+ k_b) has a 32-bit non-wrapping upper
          * bound in explicit 64-bit arithmetic so workgroup-uniform sums cannot
          * bypass wrap checks via u2u64() of the already-wrapped sum. */
         unsigned saved_pending =
            util_dynarray_num_elements(&ctx.pending_nowrap, nir_def *);
         nir_def *ub_row_off =
            g16_build_ub64(&b, nir_get_scalar(ca[i].row_off, 0), &ctx, 0);
         nir_def *ub_ka =
            g16_build_ub64(&b, nir_get_scalar(ca[i].k_a, 0), &ctx, 0);
         nir_def *ub_kb =
            ca[i].k_b ? g16_build_ub64(&b, nir_get_scalar(ca[i].k_b, 0), &ctx, 0)
                      : NULL;
         if (!ub_row_off || !ub_ka || (ca[i].k_b && !ub_kb) || ctx.failed) {
            ctx.pending_nowrap.size = saved_pending * sizeof(nir_def *);
            ctx.failed = false;
            continue;
         }
         g16_check_u32_no_wrap(&b, &ctx, ub_row_off);
         g16_check_u32_no_wrap(&b, &ctx, ub_ka);
         if (ub_kb)
            g16_check_u32_no_wrap(&b, &ctx, ub_kb);
         nir_def *ub_idx = g16_u64_add(&b, ub_row_off, ub_ka);
         if (ub_kb)
            ub_idx = g16_u64_add(&b, ub_idx, ub_kb);
         g16_check_u32_no_wrap(&b, &ctx, ub_idx);
         if (ctx.failed) {
            ctx.pending_nowrap.size = saved_pending * sizeof(nir_def *);
            ctx.failed = false;
            continue;
         }
         g16_flush_pending_nowrap(&b, &ctx, saved_pending);

         /* For row-factored indexing ((row * S) >> (B + sh) -> row * s_blk),
          * emit an explicit 64-bit row_ub * u2u64(S) <= UINT32_MAX guard so
          * workgroup-uniform row * S products cannot skip wrap checking. */
         if (base_cnt >= 2 && ca[i].row_mul && ca[i].row_base &&
             ca[i].row_arg.def) {
            unsigned mul_pending =
               util_dynarray_num_elements(&ctx.pending_nowrap, nir_def *);
            nir_def *row_ub = g16_build_ub64(&b, ca[i].row_arg, &ctx, 0);
            if (row_ub && !ctx.failed) {
               g16_check_u32_no_wrap(&b, &ctx, row_ub);
               nir_def *prod64 = g16_u64_mul(&b, row_ub, nir_u2u64(&b, u_pre));
               g16_check_u32_no_wrap(&b, &ctx, prod64);
               if (!ctx.failed) {
                  g16_flush_pending_nowrap(&b, &ctx, mul_pending);
                  ca[i].row_factored = true;
               } else {
                  ctx.pending_nowrap.size = mul_pending * sizeof(nir_def *);
                  ctx.failed = false;
               }
            } else {
               ctx.pending_nowrap.size = mul_pending * sizeof(nir_def *);
               ctx.failed = false;
            }
         }

         if (!emitted_guard) {
            g16_and_cond(&b, &ctx,
                         nir_ieq_imm(&b, nir_iand_imm(&b, u_pre, mask), 0));
            emitted_guard = true;
            guard_stride = ca[i].stride_u;
            guard_stride_pre = u_pre;
            guard_mask = mask;
         }
         ca[i].stride_pre = guard_stride_pre;
         util_dynarray_append(&stride_idxs, ca[i]);
      }
      util_dynarray_fini(&cands);
   }

   /* Version loop: fast path runs proved loads unbounded; else runs original. */
   nir_cf_list loop_cf;
   nir_cf_extract(&loop_cf, nir_before_cf_node(&loop->cf_node),
                  nir_after_cf_node(&loop->cf_node));

   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   nir_if *nif = nir_push_if(&b, ctx.valid_cond);
   nir_cf_list_clone_and_reinsert(&loop_cf, &nif->cf_node,
                                  nir_after_cf_list(&nif->then_list), remap);
   nir_push_else(&b, nif);
   nir_cf_reinsert(&loop_cf, nir_after_cf_list(&nif->else_list));
   nir_pop_if(&b, nif);

   /* Rewrite aligned-stride index users inside the cloned fast loop only.
    * Place workgroup-uniform stride multiples (s_blk, delta * s_blk * C)
    * BEFORE the if so agx_nir_opt_preamble hoists them into u-regs (0 GPRs). */
   nir_builder ub = nir_builder_at(nir_before_cf_node(&nif->cf_node));
   nir_builder pb = nir_builder_at(nir_before_cf_list(&nif->then_list));
   util_dynarray_foreach(&stride_idxs, struct g16_aligned_stride_idx, si) {
      nir_def *c_idx = g16_remap_def(remap, si->idx);
      nir_def *c_row = g16_remap_def(remap, si->row_off);
      nir_def *c_ka = g16_remap_def(remap, si->k_a);
      nir_def *c_kb = si->k_b ? g16_remap_def(remap, si->k_b) : NULL;
      if (c_idx == si->idx)
         continue;
      const uint32_t low_mask = (1u << si->B) - 1u;
      nir_builder ib = nir_builder_at(nir_after_def(c_idx));
      nir_def *c_k = c_kb ? nir_iadd(&ib, c_ka, c_kb) : c_ka;
      nir_def *split_ushr_B = NULL;
      nir_def *s_blk = NULL;
      nir_def *ib_0 = NULL;

      nir_foreach_use_safe(use, c_idx) {
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *ualu = nir_instr_as_alu(ui);
         if (ualu->def.num_components != 1 || ualu->def.bit_size != 32)
            continue;

         if (ualu->op == nir_op_iand) {
            unsigned other = ualu->src[0].src.ssa == c_idx ? 1 : 0;
            nir_scalar m_s =
               nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), other);
            if (nir_scalar_is_const(m_s) &&
                (uint32_t)nir_scalar_as_uint(m_s) <= low_mask) {
               nir_src_rewrite(use, c_k);
               continue;
            }
         } else if (ualu->op == nir_op_ubitfield_extract &&
                    ualu->src[0].src.ssa == c_idx) {
            nir_scalar off_s =
               nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), 1);
            nir_scalar bits_s =
               nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), 2);
            if (nir_scalar_is_const(off_s) && nir_scalar_is_const(bits_s) &&
                nir_scalar_as_uint(off_s) + nir_scalar_as_uint(bits_s) <= si->B) {
               nir_src_rewrite(use, c_k);
               continue;
            }
         } else if (ualu->op == nir_op_ushr && ualu->src[0].src.ssa == c_idx) {
            nir_scalar k_s =
               nir_scalar_chase_alu_src(nir_get_scalar(&ualu->def, 0), 1);
            if (!nir_scalar_is_const(k_s))
               continue;
            uint32_t kv = (uint32_t)nir_scalar_as_uint(k_s);
            if (kv == si->B) {
               if (!split_ushr_B) {
                  if (si->row_factored) {
                     s_blk = nir_ushr_imm(&ub, si->stride_pre, si->B + si->sh);
                     nir_def *r0_hi = nir_imul(&pb, si->row_base, s_blk);
                     nir_def *k_hi = nir_ushr_imm(&ib, c_k, si->B);
                     ib_0 = nir_iadd(&ib, r0_hi, k_hi);
                     if (si->row_delta == 0) {
                        split_ushr_B = ib_0;
                     } else {
                        nir_def *u_delta =
                           nir_imul_imm(&ub, s_blk, si->row_delta);
                        split_ushr_B = nir_iadd(&ib, ib_0, u_delta);
                     }
                  } else {
                     nir_def *r_hi = nir_ushr_imm(&ib, c_row, si->B);
                     nir_def *k_hi = nir_ushr_imm(&ib, c_k, si->B);
                     split_ushr_B = nir_iadd(&ib, r_hi, k_hi);
                  }
               }
               /* Distribute const multiply (e.g. * 144 / * 210) across
                * ib_r = ib_0 + delta_r * s_blk so (ib_0 * C) CSEs ONCE across
                * all rows and (s_blk * (delta_r * C)) hoists to a uniform reg! */
               if (si->row_factored && si->row_delta != 0) {
                  nir_foreach_use_safe(mu, &ualu->def) {
                     nir_instr *mi = nir_src_use_instr(mu);
                     if (mi->type != nir_instr_type_alu)
                        continue;
                     nir_alu_instr *malu = nir_instr_as_alu(mi);
                     if (malu->def.num_components != 1 ||
                         malu->def.bit_size != 32)
                        continue;
                     if (malu->op != nir_op_imul && malu->op != nir_op_amul)
                        continue;
                     unsigned mo = malu->src[0].src.ssa == &ualu->def ? 1 : 0;
                     nir_scalar c_s = nir_scalar_chase_alu_src(
                        nir_get_scalar(&malu->def, 0), mo);
                     if (!nir_scalar_is_const(c_s))
                        continue;
                     uint32_t cv = (uint32_t)nir_scalar_as_uint(c_s);
                     nir_builder mb = nir_builder_at(nir_before_instr(&malu->instr));
                     /* Always emit wrapping imul: row_base + row_delta can wrap
                      * 32-bit so ib_0 * cv may overflow even if ib_r * cv does
                      * not, which would violate nir_op_amul's no-overflow rule. */
                     nir_def *base_mul = nir_imul_imm(&mb, ib_0, cv);
                     nir_def *u_delta_mul =
                        nir_imul_imm(&ub, s_blk, (uint32_t)(si->row_delta * cv));
                     nir_def_replace(&malu->def,
                                     nir_iadd(&mb, base_mul, u_delta_mul));
                  }
               }
               nir_def_replace(&ualu->def, split_ushr_B);
               continue;
            } else if (kv > 0 && kv < si->B) {
               uint32_t rem_mask = (1u << (si->B - kv)) - 1u;
               bool all_masked = true;
               bool any_u2 = false;
               nir_foreach_use(u2, &ualu->def) {
                  any_u2 = true;
                  nir_instr *u2i = nir_src_use_instr(u2);
                  if (u2i->type != nir_instr_type_alu) {
                     all_masked = false;
                     break;
                  }
                  nir_alu_instr *u2a = nir_instr_as_alu(u2i);
                  if (u2a->op != nir_op_iand || u2a->def.num_components != 1 ||
                      u2a->def.bit_size != 32) {
                     all_masked = false;
                     break;
                  }
                  unsigned o2 = u2a->src[0].src.ssa == &ualu->def ? 1 : 0;
                  nir_scalar m2 =
                     nir_scalar_chase_alu_src(nir_get_scalar(&u2a->def, 0), o2);
                  if (!nir_scalar_is_const(m2) ||
                      (uint32_t)nir_scalar_as_uint(m2) > rem_mask) {
                     all_masked = false;
                     break;
                  }
               }
               if (any_u2 && all_masked) {
                  nir_src_rewrite(use, c_k);
                  continue;
               }
            }
         }
      }
   }
   util_dynarray_fini(&stride_idxs);

   struct set *cloned_loop_blocks = _mesa_pointer_set_create(NULL);
   foreach_list_typed(nir_cf_node, cn, node, &nif->then_list) {
      nir_foreach_block_in_cf_node(blk, cn)
         _mesa_set_add(cloned_loop_blocks, blk);
   }

   util_dynarray_foreach(&proved, struct g16_proved_load, pl) {
      struct hash_entry *he = _mesa_hash_table_search(remap, &pl->intr->def);
      if (!he)
         continue;
      nir_def *cdef = he->data;
      nir_intrinsic_instr *cintr = nir_def_as_intrinsic(cdef);
      nir_builder lb = nir_builder_at(nir_before_instr(&cintr->instr));

      enum gl_access_qualifier access = nir_intrinsic_access(cintr);
      const bool is_const =
         cintr->intrinsic == nir_intrinsic_load_global_constant_bounded;
      if (is_const)
         access |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_def *addr = g16_emit_unbounded_addr(
         &lb, cintr->src[0].ssa,
         nir_scalar_resolved(cintr->src[1].ssa, 0), cloned_loop_blocks, 4);
      nir_def *val = g16_emit_global_load(
         &lb, is_const, cintr->def.num_components, cintr->def.bit_size, addr,
         nir_intrinsic_align_mul(cintr), nir_intrinsic_align_offset(cintr),
         access);
      nir_def_replace(&cintr->def, val);
   }

   _mesa_set_destroy(cloned_loop_blocks, NULL);
   _mesa_hash_table_destroy(remap, NULL);
   util_dynarray_fini(&proved);
   util_dynarray_fini(&ploads);
   _mesa_hash_table_destroy(ctx.u_cache, NULL);
   _mesa_hash_table_destroy(ctx.ub_cache, NULL);
   _mesa_set_destroy(ctx.nowrap_checked, NULL);
   util_dynarray_fini(&ctx.pending_nowrap);
   return true;
}

static void
g16_collect_loops_postorder(struct exec_list *cf_list,
                            struct util_dynarray *loops)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         g16_collect_loops_postorder(&nif->then_list, loops);
         g16_collect_loops_postorder(&nif->else_list, loops);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         g16_collect_loops_postorder(&loop->body, loops);
         util_dynarray_append(loops, loop);
      }
   }
}

struct g16_escape_collect {
   const struct set *loop_blocks;
   struct util_dynarray *defs;
};

static bool
g16_collect_escaping_def_cb(nir_def *def, void *state)
{
   struct g16_escape_collect *ec = state;
   nir_foreach_use_including_if(use, def) {
      nir_block *use_block = nir_src_is_if(use)
         ? nir_cf_node_as_block(nir_cf_node_prev(&nir_src_use_if(use)->cf_node))
         : nir_src_use_instr(use)->block;
      if (!_mesa_set_search(ec->loop_blocks, use_block)) {
         util_dynarray_append(ec->defs, def);
         break;
      }
   }
   return true;
}

static bool
g16_version_aligned_robust_loops(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust, bool soft_fault)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;
   if (ssbo_robust == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
       ubo_robust == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT) {
      return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray loops;
   util_dynarray_init(&loops, NULL);
   g16_collect_loops_postorder(&impl->body, &loops);
   if (util_dynarray_num_elements(&loops, nir_loop *) == 0) {
      util_dynarray_fini(&loops);
      return false;
   }

   bool progress = false;
   unsigned total_cloned_instrs = 0;
   struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
   struct set *skip_loops = _mesa_pointer_set_create(NULL);
   struct util_dynarray loads;
   util_dynarray_init(&loads, NULL);
   struct util_dynarray escaping;
   util_dynarray_init(&escaping, NULL);

   util_dynarray_foreach(&loops, nir_loop *, loop_ptr) {
      nir_loop *loop = *loop_ptr;
      if (_mesa_set_search(skip_loops, loop))
         continue;

      nir_index_ssa_defs(impl);
      _mesa_hash_table_clear(ranges, NULL);
      nir_index_instrs(impl);
      nir_index_blocks(impl);
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_divergence_analysis_impl(
         impl, nir->options->divergence_analysis_options |
                  nir_divergence_across_subgroups);
      nir_block *before_loop =
         nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
      nir_cf_node *next_node = nir_cf_node_next(&loop->cf_node);
      nir_block *after_loop =
         next_node && next_node->type == nir_cf_node_block
            ? nir_cf_node_as_block(next_node)
            : NULL;

      struct set *loop_blocks = _mesa_pointer_set_create(NULL);
      unsigned instr_count = 0;
      bool has_nonlocal_jump = false;
      nir_foreach_block_in_cf_node(block, &loop->cf_node) {
         _mesa_set_add(loop_blocks, block);
         nir_foreach_instr(instr, block) {
            instr_count++;
            if (instr->type == nir_instr_type_jump) {
               nir_jump_type jt = nir_instr_as_jump(instr)->type;
               if (jt == nir_jump_return || jt == nir_jump_halt)
                  has_nonlocal_jump = true;
            }
         }
      }

      const unsigned max_loop_instrs = 4000;
      const unsigned max_total_cloned = 6000;
      const unsigned min_saved_checks = soft_fault ? 8 : 4;
      if (instr_count == 0 || instr_count > max_loop_instrs ||
          total_cloned_instrs + instr_count > max_total_cloned ||
          has_nonlocal_jump || !after_loop || after_loop->predecessors.size == 0) {
         _mesa_set_destroy(loop_blocks, NULL);
         continue;
      }

      /* Skip if after_loop already has phis referencing loop-internal breaks. */
      nir_instr *after_first = nir_block_first_instr(after_loop);
      if (after_first && after_first->type == nir_instr_type_phi) {
         _mesa_set_destroy(loop_blocks, NULL);
         continue;
      }

      util_dynarray_clear(&escaping);
      struct g16_escape_collect ec = {
         .loop_blocks = loop_blocks,
         .defs = &escaping,
      };
      nir_foreach_block_in_cf_node(block, &loop->cf_node) {
         nir_foreach_instr(instr, block)
            nir_foreach_def(instr, g16_collect_escaping_def_cb, &ec);
      }

      const bool has_escaping =
         util_dynarray_num_elements(&escaping, nir_def *) > 0;

      /* On soft-fault targets, also version large compute loops (> 450 instrs,
       * such as unrolled quantized matmul kernels) to drop per-load
       * storage_result_select bounds checks and free GPRs in the hot loop,
       * while leaving small loops on the fast-path alignment/soft-fault path. */
      if ((!soft_fault || instr_count > 450) && !has_escaping &&
          nir->info.stage == MESA_SHADER_COMPUTE &&
          g16_try_version_bounded_loop(nir, impl, loop, loop_blocks)) {
         for (nir_cf_node *p = loop->cf_node.parent; p; p = p->parent) {
            if (p->type == nir_cf_node_loop)
               _mesa_set_add(skip_loops, nir_cf_node_as_loop(p));
         }
         total_cloned_instrs += instr_count;
         _mesa_set_destroy(loop_blocks, NULL);
         progress = true;
         continue;
      }

      if (soft_fault &&
          (instr_count > 1200 || total_cloned_instrs + instr_count > 1500)) {
         _mesa_set_destroy(loop_blocks, NULL);
         continue;
      }

      util_dynarray_clear(&loads);
      struct g16_align_req reqs[4];
      unsigned num_reqs = 0;
      bool too_many_reqs = false;

      nir_foreach_block_in_cf_node(block, &loop->cf_node) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            struct g16_struct_load sl;
            if (!g16_extract_struct_load(nir, ranges, loop_blocks, before_loop,
                                         intr, &sl))
               continue;

            int ridx = -1;
            for (unsigned r = 0; r < num_reqs; r++) {
               if (reqs[r].stride == sl.stride &&
                   g16_bound_keys_equal(&reqs[r].bound, &sl.bound)) {
                  ridx = (int)r;
                  break;
               }
            }
            if (ridx < 0) {
               if (num_reqs == ARRAY_SIZE(reqs)) {
                  too_many_reqs = true;
                  break;
               }
               ridx = (int)num_reqs++;
               reqs[ridx] = (struct g16_align_req){
                  .bound = sl.bound,
                  .stride = sl.stride,
                  .max_end = 0,
                  .n_blocks = NULL,
               };
            }
            uint64_t ib_ub = g16_u32_upper_bound(nir, ranges, sl.ib, 6);
            if (ib_ub < UINT32_MAX / sl.stride) {
               uint64_t end = (ib_ub + 1) * sl.stride;
               if (reqs[ridx].max_end < end)
                  reqs[ridx].max_end = end;
            } else {
               reqs[ridx].max_end = UINT64_MAX;
            }
            sl.req_idx = (unsigned)ridx;
            util_dynarray_append(&loads, sl);
         }
         if (too_many_reqs)
            break;
      }

      unsigned n = util_dynarray_num_elements(&loads, struct g16_struct_load);
      unsigned saved_checks = 0;
      if (!too_many_reqs && n >= 4 && num_reqs > 0) {
         struct g16_struct_load *arr = loads.data;
         qsort(arr, n, sizeof(*arr), g16_struct_load_cmp);
         for (unsigned g = 0; g < n;) {
            unsigned g_end = g + 1;
            while (g_end < n && arr[g_end].anchor_block == arr[g].anchor_block &&
                   arr[g_end].anchor_def == arr[g].anchor_def &&
                   arr[g_end].base == arr[g].base &&
                   arr[g_end].req_idx == arr[g].req_idx &&
                   arr[g_end].ib.def == arr[g].ib.def &&
                   arr[g_end].ib.comp == arr[g].ib.comp)
               g_end++;
            if (g_end - g >= 2)
               saved_checks += (g_end - g) - 1;
            g = g_end;
         }
      }

      bool all_bounded = true;
      for (unsigned r = 0; r < num_reqs; r++) {
         if (reqs[r].max_end == 0 || reqs[r].max_end > UINT32_MAX)
            all_bounded = false;
      }

      if (too_many_reqs || saved_checks < min_saved_checks ||
          (soft_fault && !all_bounded && instr_count > 450)) {
         _mesa_set_destroy(loop_blocks, NULL);
         continue;
      }

      /* Emit uniform bound alignment checks before the loop. */
      nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));
      nir_def *all_aligned = NULL;
      for (unsigned r = 0; r < num_reqs; r++) {
         nir_def *bound_val;
         if (reqs[r].bound.is_hoisted_load) {
            nir_def *vec = nir_load_global_constant_offset(
               &b, reqs[r].bound.num_comps, reqs[r].bound.bit_size,
               reqs[r].bound.load_base, reqs[r].bound.load_off,
               .align_mul = reqs[r].bound.align_mul,
               .align_offset = reqs[r].bound.align_offset,
               .access = reqs[r].bound.access);
            bound_val = nir_channel(&b, vec, reqs[r].bound.comp);
         } else if (!reqs[r].bound.is_desc) {
            bound_val = nir_channel(&b, reqs[r].bound.outside_def,
                                    reqs[r].bound.outside_comp);
         } else {
            nir_def *ds =
               nir_load_descriptor_set_agx(&b, reqs[r].bound.desc_set);
            nir_def *vec = nir_load_global_constant_offset(
               &b, reqs[r].bound.num_comps, reqs[r].bound.bit_size, ds,
               nir_imm_int(&b, reqs[r].bound.desc_offset),
               .align_mul = reqs[r].bound.align_mul,
               .align_offset = reqs[r].bound.align_offset,
               .access = reqs[r].bound.access);
            bound_val = nir_channel(&b, vec, reqs[r].bound.comp);
         }
         reqs[r].bound_val = bound_val;
         if (reqs[r].max_end > 0 && reqs[r].max_end <= UINT32_MAX) {
            reqs[r].n_blocks = NULL;
            nir_def *in_bounds =
               nir_uge_imm(&b, bound_val, (uint32_t)reqs[r].max_end);
            all_aligned =
               all_aligned ? nir_iand(&b, all_aligned, in_bounds) : in_bounds;
         } else if (util_is_power_of_two_nonzero(reqs[r].stride)) {
            reqs[r].n_blocks = NULL;
            nir_def *aligned = nir_ieq_imm(
               &b, nir_iand_imm(&b, bound_val, reqs[r].stride - 1), 0);
            all_aligned =
               all_aligned ? nir_iand(&b, all_aligned, aligned) : aligned;
         } else {
            reqs[r].n_blocks = nir_udiv_imm(&b, bound_val, reqs[r].stride);
            nir_def *aligned =
               nir_ieq(&b, nir_imul_imm(&b, reqs[r].n_blocks, reqs[r].stride),
                       bound_val);
            all_aligned =
               all_aligned ? nir_iand(&b, all_aligned, aligned) : aligned;
         }
      }

      for (nir_cf_node *p = loop->cf_node.parent; p; p = p->parent) {
         if (p->type == nir_cf_node_loop)
            _mesa_set_add(skip_loops, nir_cf_node_as_loop(p));
      }

      nir_cf_list loop_cf;
      nir_cf_extract(&loop_cf, nir_before_cf_node(&loop->cf_node),
                     nir_after_cf_node(&loop->cf_node));

      struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
      nir_if *nif = nir_push_if(&b, all_aligned);
      nir_cf_list_clone_and_reinsert(&loop_cf, &nif->cf_node,
                                     nir_after_cf_list(&nif->then_list), remap);
      nir_push_else(&b, nif);
      nir_cf_reinsert(&loop_cf, nir_after_cf_list(&nif->else_list));
      nir_pop_if(&b, nif);

      if (has_escaping) {
         nir_block *merge =
            nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
         nir_block *then_last = nir_if_last_then_block(nif);
         nir_block *else_last = nir_if_last_else_block(nif);
         util_dynarray_foreach(&escaping, nir_def *, def_ptr) {
            nir_def *orig = *def_ptr;
            struct hash_entry *he = _mesa_hash_table_search(remap, orig);
            assert(he != NULL);
            nir_def *cloned = he->data;
            nir_phi_instr *phi = nir_phi_instr_create(nir);
            nir_def_init(&phi->instr, &phi->def, orig->num_components,
                         orig->bit_size);
            nir_phi_instr_add_src(phi, then_last, cloned);
            nir_phi_instr_add_src(phi, else_last, orig);
            nir_instr_insert_before_block(merge, &phi->instr);

            nir_foreach_use_including_if_safe(use, orig) {
               if (!nir_src_is_if(use) &&
                   nir_src_use_instr(use) == &phi->instr)
                  continue;
               nir_block *use_block = nir_src_is_if(use)
                  ? nir_cf_node_as_block(
                       nir_cf_node_prev(&nir_src_use_if(use)->cf_node))
                  : nir_src_use_instr(use)->block;
               if (!_mesa_set_search(loop_blocks, use_block))
                  nir_src_rewrite(use, &phi->def);
            }
         }
      }

      /* Restrict fast-loop rewriting to the exact loads analyzed before
       * cloning so re-extraction cannot admit an unguarded offset. */
      struct set *allowed_cloned_loads = _mesa_pointer_set_create(NULL);
      util_dynarray_foreach(&loads, struct g16_struct_load, sl) {
         struct hash_entry *he = _mesa_hash_table_search(remap, &sl->intr->def);
         if (he)
            _mesa_set_add(allowed_cloned_loads, nir_def_instr((nir_def *)he->data));
      }
      _mesa_hash_table_destroy(remap, NULL);

      _mesa_set_destroy(loop_blocks, NULL);
      total_cloned_instrs += instr_count;

      /* Rewrite coalesced groups in the fast (then) loop. */
      nir_loop *fast_loop = NULL;
      foreach_list_typed(nir_cf_node, cn, node, &nif->then_list) {
         if (cn->type == nir_cf_node_loop) {
            fast_loop = nir_cf_node_as_loop(cn);
            break;
         }
      }
      assert(fast_loop != NULL);
      nir_index_ssa_defs(impl);
      _mesa_hash_table_clear(ranges, NULL);
      nir_index_instrs(impl);
      nir_index_blocks(impl);
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_divergence_analysis_impl(
         impl, nir->options->divergence_analysis_options |
                  nir_divergence_across_subgroups);
      nir_block *before_fast =
         nir_cf_node_as_block(nir_cf_node_prev(&fast_loop->cf_node));

      struct set *fast_blocks = _mesa_pointer_set_create(NULL);
      nir_foreach_block_in_cf_node(block, &fast_loop->cf_node)
         _mesa_set_add(fast_blocks, block);

      util_dynarray_clear(&loads);
      nir_foreach_block_in_cf_node(block, &fast_loop->cf_node) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                !_mesa_set_search(allowed_cloned_loads, instr))
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            struct g16_struct_load sl;
            if (!g16_extract_struct_load(nir, ranges, fast_blocks, before_fast,
                                         intr, &sl))
               continue;
            int ridx = -1;
            for (unsigned r = 0; r < num_reqs; r++) {
               if (reqs[r].stride == sl.stride &&
                   g16_bound_keys_equal(&reqs[r].bound, &sl.bound)) {
                  ridx = (int)r;
                  break;
               }
            }
            if (ridx < 0)
               continue;
            sl.req_idx = (unsigned)ridx;
            util_dynarray_append(&loads, sl);
         }
      }
      _mesa_set_destroy(allowed_cloned_loads, NULL);

      struct util_dynarray replacements;
      util_dynarray_init(&replacements, NULL);

      unsigned fn = util_dynarray_num_elements(&loads, struct g16_struct_load);
      if (fn >= 2) {
         struct g16_struct_load *arr = loads.data;
         qsort(arr, fn, sizeof(*arr), g16_struct_load_cmp);
         for (unsigned g = 0; g < fn;) {
            unsigned g_end = g + 1;
            while (g_end < fn && arr[g_end].anchor_block == arr[g].anchor_block &&
                   arr[g_end].anchor_def == arr[g].anchor_def &&
                   arr[g_end].base == arr[g].base &&
                   arr[g_end].req_idx == arr[g].req_idx &&
                   arr[g_end].ib.def == arr[g].ib.def &&
                   arr[g_end].ib.comp == arr[g].ib.comp)
               g_end++;

            if (g_end - g >= 2) {
               nir_builder fb;
               if (arr[g].anchor_def) {
                  nir_instr *ai = nir_def_instr(arr[g].anchor_def);
                  fb = ai->type == nir_instr_type_phi
                          ? nir_builder_at(nir_after_phis(arr[g].anchor_block))
                          : nir_builder_at(nir_after_instr(ai));
               } else {
                  nir_intrinsic_instr *first = arr[g].intr;
                  for (unsigned i = g + 1; i < g_end; i++) {
                     if (arr[i].instr_index < first->instr.index)
                        first = arr[i].intr;
                  }
                  fb = nir_builder_at(nir_before_instr(&first->instr));
               }

               nir_def *ib_val = nir_mov_scalar(&fb, arr[g].ib);
               const uint32_t stride = arr[g].stride;
               nir_def *stride_val = arr[g].amul_def;
               if (!stride_val) {
                  stride_val = util_is_power_of_two_nonzero(stride)
                                  ? nir_ishl_imm(&fb, ib_val, ffs(stride) - 1)
                                  : nir_imul_imm(&fb, ib_val, stride);
               }
               nir_def *vbase, *vblock;
               if (reqs[arr[g].req_idx].max_end > 0 &&
                   reqs[arr[g].req_idx].max_end <= UINT32_MAX) {
                  /* Pre-loop check proved bound >= (ib_ub + 1) * stride:
                   * every access is unconditionally in-bounds, keeping the
                   * original preamble base intact with zero extra GPRs. */
                  vbase = arr[g].base;
                  vblock = stride_val;
               } else {
                  /* With bound % stride == 0 and aligned/non-wrapping stride_val,
                   * stride_val < bound is exact and compares directly against the
                   * uniform descriptor bound. */
                  nir_def *valid =
                     nir_ult(&fb, stride_val, reqs[arr[g].req_idx].bound_val);
                  vbase =
                     nir_bcsel(&fb, valid, arr[g].base,
                               nir_imm_int64(&fb, AGX_ZERO_PAGE_ADDRESS));
                  if (arr[g].is_amul && stride <= 16 &&
                      util_is_power_of_two_nonzero(stride)) {
                     nir_def *vib =
                        nir_bcsel(&fb, valid, ib_val, nir_imm_int(&fb, 0));
                     vblock = nir_amul_imm(&fb, vib, stride);
                  } else {
                     vblock = nir_bcsel(&fb, valid, stride_val,
                                        nir_imm_int(&fb, 0));
                  }
               }

               const unsigned stride_align = 1u << (ffs(stride) - 1);
               for (unsigned i = g; i < g_end; i++) {
                  nir_intrinsic_instr *intr = arr[i].intr;
                  nir_builder lb =
                     nir_builder_at(nir_before_instr(&intr->instr));
                  nir_def *off = vblock;
                  for (unsigned t = 0; t < arr[i].num_local_terms; t++) {
                     nir_def *tv =
                        nir_mov_scalar(&lb, arr[i].local_terms[t].base);
                     uint32_t ts = arr[i].local_terms[t].scale;
                     if (ts > 1) {
                        tv = util_is_power_of_two_nonzero(ts)
                                ? nir_ishl_imm(&lb, tv, ffs(ts) - 1)
                                : nir_imul_imm(&lb, tv, ts);
                     }
                     off = nir_iadd(&lb, off, tv);
                  }
                  if (arr[i].local_const) {
                     off = nir_iadd_imm(&lb, off, arr[i].local_const);
                     nir_instr_as_alu(nir_def_instr(off))->no_unsigned_wrap =
                        true;
                  }

                  enum gl_access_qualifier access = nir_intrinsic_access(intr);
                  const bool is_const =
                     intr->intrinsic ==
                     nir_intrinsic_load_global_constant_bounded;
                  if (is_const)
                     access |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

                  unsigned align_mul =
                     MIN2(nir_intrinsic_align_mul(intr), stride_align);
                  unsigned align_offset =
                     nir_intrinsic_align_offset(intr) % align_mul;
                  nir_def *addr = nir_iadd(&lb, vbase, nir_u2u64(&lb, off));
                  nir_def *val = g16_emit_global_load(
                     &lb, is_const, intr->def.num_components,
                     intr->def.bit_size, addr, align_mul, align_offset, access);
                  struct g16_load_replacement rep = {
                     .orig = intr,
                     .val = val,
                  };
                  util_dynarray_append(&replacements, rep);
               }
            }

            g = g_end;
         }
      }

      /* Defer replacing and removing original loads until every group has
       * emitted against its anchor and index definitions. */
      util_dynarray_foreach(&replacements, struct g16_load_replacement, rep) {
         nir_def_replace(&rep->orig->def, rep->val);
      }
      util_dynarray_fini(&replacements);

      _mesa_set_destroy(fast_blocks, NULL);
      progress = true;
   }

   util_dynarray_fini(&escaping);
   util_dynarray_fini(&loads);
   util_dynarray_fini(&loops);
   _mesa_set_destroy(skip_loops, NULL);
   _mesa_hash_table_destroy(ranges, NULL);
   return nir_progress(progress, impl, nir_metadata_none);
}

bool
hk_nir_version_aligned_robust_loops(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust, bool soft_fault)
{
   return g16_version_aligned_robust_loops(nir, ssbo_robust, ubo_robust,
                                           soft_fault);
}

bool
hk_nir_g16_version_aligned_robust_loops(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust)
{
   return g16_version_aligned_robust_loops(nir, ssbo_robust, ubo_robust, false);
}


static nir_def *
bound_offset(nir_builder *b, nir_def *valid, nir_scalar offset,
             unsigned load_size)
{
   /* If we can, clamp the source of a power-of-two amul instead of the result,
    * to remain compatible with the hardware address-mode shift. Non-power-of-two
    * struct strides (e.g. 144, 210) cannot fold into device_load's shift and
    * would otherwise duplicate imad and split one bounds select into two.
    */
   if (is_shiftable_amul(offset)) {
      nir_scalar srcs[] = {
         nir_scalar_chase_alu_src(offset, 0),
         nir_scalar_chase_alu_src(offset, 1),
      };
      unsigned i = nir_scalar_is_const(srcs[0]) ? 1 : 0;
      nir_def *x = nir_mov_scalar(b, srcs[i]);
      nir_def *y = nir_mov_scalar(b, srcs[1 - i]);

      return nir_amul(b, nir_bcsel(b, valid, x, nir_imm_int(b, 0)), y);
   }

   /* Similar case for when there's a zero-page constant offset in the way */
   if (is_op(offset, nir_op_iadd)) {
      nir_scalar x = nir_scalar_chase_alu_src(offset, 0);
      nir_scalar y = nir_scalar_chase_alu_src(offset, 1);

      bool x_zero = nir_scalar_is_const(x) &&
                    (uint64_t)nir_scalar_as_uint(x) + load_size <=
                       AGX_ZERO_PAGE_SIZE;
      bool y_zero = nir_scalar_is_const(y) &&
                    (uint64_t)nir_scalar_as_uint(y) + load_size <=
                       AGX_ZERO_PAGE_SIZE;

      if ((is_shiftable_amul(x) && y_zero) ||
          (is_shiftable_amul(y) && x_zero)) {
         return nir_iadd(b, bound_offset(b, valid, x, load_size),
                         bound_offset(b, valid, y, load_size));
      }
   }

   nir_def *def = nir_mov_scalar(b, offset);

   /* If the offset fits within the zero page, clamping is pointless */
   if (nir_scalar_is_const(offset) &&
       (uint64_t)nir_scalar_as_uint(offset) + load_size <= AGX_ZERO_PAGE_SIZE)
      return def;

   /* Otherwise, fallback on clamping the offset */
   return nir_bcsel(b, valid, def, nir_imm_int(b, 0));
}

/* Whether a bounded load's (base, bound) pair comes from a statically indexed,
 * non-partially-bound buffer descriptor (ACCESS_BUFFER_DESCRIPTOR_AGX). Such a
 * descriptor is either mapped for [base, base + bound) or a null descriptor
 * with bound == 0, so a read guarded onto AGX_ZERO_PAGE_ADDRESS cannot fault
 * when speculated out of control flow or loops. */
static bool
bounded_descriptor_always_valid(nir_def *base, nir_def *bound)
{
   nir_scalar bound_s = nir_scalar_resolved(bound, 0);
   nir_intrinsic_instr *desc = nir_def_as_intrinsic_or_null(bound_s.def);
   if (!desc || bound_s.comp != 2 ||
       (desc->intrinsic != nir_intrinsic_load_global_constant &&
        desc->intrinsic != nir_intrinsic_load_global_constant_offset) ||
       !(nir_intrinsic_access(desc) & ACCESS_BUFFER_DESCRIPTOR_AGX))
      return false;

   nir_scalar base_s = nir_scalar_resolved(base, 0);
   if (!nir_scalar_is_alu(base_s))
      return false;

   nir_scalar lo, hi;
   nir_op op = nir_scalar_alu_op(base_s);
   if (op == nir_op_pack_64_2x32_split) {
      lo = nir_scalar_chase_alu_src(base_s, 0);
      hi = nir_scalar_chase_alu_src(base_s, 1);
   } else if (op == nir_op_pack_64_2x32) {
      nir_alu_instr *alu = nir_def_as_alu(base_s.def);
      lo = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      hi = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[1]);
   } else {
      return false;
   }

   lo = nir_scalar_resolved(lo.def, lo.comp);
   hi = nir_scalar_resolved(hi.def, hi.comp);
   return lo.def == &desc->def && lo.comp == 0 &&
          hi.def == &desc->def && hi.comp == 1;
}

static bool
ubo_root_always_valid(nir_def *desc_vec)
{
   nir_scalar s0 = nir_scalar_resolved(desc_vec, 0);
   nir_scalar s1 = nir_scalar_resolved(desc_vec, 1);
   nir_scalar s2 = nir_scalar_resolved(desc_vec, 2);
   nir_intrinsic_instr *desc = nir_def_as_intrinsic_or_null(s0.def);
   return desc && s0.comp == 0 &&
          s1.def == &desc->def && s1.comp == 1 &&
          s2.def == &desc->def && s2.comp == 2 &&
          (desc->intrinsic == nir_intrinsic_load_global_constant ||
           desc->intrinsic == nir_intrinsic_load_global_constant_offset) &&
          (nir_intrinsic_access(desc) & ACCESS_BUFFER_DESCRIPTOR_AGX);
}

/* Match (record + field) * 4, including OR when the field bits are
 * known zero in the record index. Addition and OR then agree, and the
 * scaled field cannot carry into the record when added after the scaled
 * 32-bit index, even if that index wrapped.
 */
static bool
bounded_word_field_parts(nir_intrinsic_instr *intr, nir_scalar *out_record,
                         unsigned *out_field)
{
   nir_scalar offset = nir_scalar_resolved(intr->src[1].ssa, 0);
   if (intr->intrinsic != nir_intrinsic_load_global_bounded ||
       intr->def.bit_size != 32 || intr->num_components != 1 ||
       offset.def->bit_size != 32 || !is_op(offset, nir_op_amul))
      return false;

   nir_scalar left = nir_scalar_chase_alu_src(offset, 0);
   nir_scalar right = nir_scalar_chase_alu_src(offset, 1);
   nir_scalar scale = nir_scalar_is_const(left) ? left : right;
   nir_scalar index = nir_scalar_is_const(left) ? right : left;
   if (!nir_scalar_is_const(scale) || nir_scalar_as_uint(scale) != 4 ||
       !(is_op(index, nir_op_iadd) || is_op(index, nir_op_ior)))
      return false;

   left = nir_scalar_chase_alu_src(index, 0);
   right = nir_scalar_chase_alu_src(index, 1);
   nir_scalar word = nir_scalar_is_const(left) ? left : right;
   nir_scalar record = nir_scalar_is_const(left) ? right : left;
   if (!nir_scalar_is_const(word) || nir_scalar_is_const(record))
      return false;

   uint32_t n = nir_scalar_as_uint(word);
   if (!n || n >= AGX_ZERO_PAGE_SIZE / 4)
      return false;

   unsigned field = n * 4;
   unsigned mul = nir_intrinsic_align_mul(intr);
   if (mul > AGX_ZERO_PAGE_SIZE ||
       field % mul != nir_intrinsic_align_offset(intr) ||
       !m5_offset_aligned(record, BITFIELD_MASK(util_last_bit(n)), 12))
      return false;

   *out_record = record;
   *out_field = field;
   return true;
}

static nir_def *
bounded_word_field_address(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_scalar record;
   unsigned field;
   if (!bounded_word_field_parts(intr, &record, &field))
      return NULL;

   nir_def *start = nir_ishl_imm(b, nir_mov_scalar(b, record), 2);
   nir_def *base = nir_iadd(b, intr->src[0].ssa, nir_u2u64(b, start));
   nir_def *safe = nir_bcsel(b, check_in_bounds(b, intr), base,
                             nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   return nir_iadd_imm(b, safe, field);
}

/* A bounded load of a field at a constant displacement from an indexed
 * record: offset = uadd_sat(index, field), with room in the zero page for an
 * out-of-bounds access of the whole field at its promised alignment.
 */
static bool
bounded_field_parts(nir_intrinsic_instr *intr, nir_scalar *index,
                    unsigned *field)
{
   nir_scalar offset = nir_scalar_resolved(intr->src[1].ssa, 0);
   nir_def *bound = intr->src[2].ssa;
   unsigned bytes = intr->def.num_components * (intr->def.bit_size / 8);
   unsigned align_offset = nir_intrinsic_align_offset(intr);

   if (!is_op(offset, nir_op_uadd_sat) || offset.def->bit_size != 32 ||
       bound->bit_size != 32 || align_offset > AGX_ZERO_PAGE_SIZE - bytes ||
       nir_intrinsic_align_mul(intr) > AGX_ZERO_PAGE_SIZE)
      return false;

   nir_scalar x = nir_scalar_chase_alu_src(offset, 0);
   nir_scalar y = nir_scalar_chase_alu_src(offset, 1);
   if (!nir_scalar_is_const(x) && !nir_scalar_is_const(y))
      return false;

   *field = nir_scalar_as_uint(nir_scalar_is_const(x) ? x : y);
   *index = nir_scalar_is_const(x) ? y : x;
   return *field <= AGX_ZERO_PAGE_SIZE - bytes;
}

/* Fold the constant field displacement into the bounds check so adjacent
 * fields can share their base-plus-index address.
 */
static nir_def *
bounded_field_address(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *word_address = bounded_word_field_address(b, intr);
   if (word_address)
      return word_address;

   nir_scalar index_s;
   unsigned field;
   if (!bounded_field_parts(intr, &index_s, &field))
      return NULL;

   nir_def *bound = intr->src[2].ssa;
   unsigned bytes = intr->def.num_components * (intr->def.bit_size / 8);
   unsigned align_offset = nir_intrinsic_align_offset(intr);

   /* index + field + bytes <= bound, including when the offset saturates. */
   nir_def *index = nir_mov_scalar(b, index_s);
   nir_def *limit = nir_usub_sat(b, bound, nir_imm_int(b, field + bytes - 1));
   nir_def *record = nir_iadd(b, intr->src[0].ssa, nir_u2u64(b, index));

   /* Adding the displacement must land at the promised alignment even for
    * an out-of-bounds access.
    */
   nir_def *zero = nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS +
                                    (uint64_t)align_offset - field);
   return nir_iadd_imm(b, nir_bcsel(b, nir_ult(b, index, limit), record, zero),
                       field);
}

static void
lower_load_global_bounded(nir_builder *b, nir_intrinsic_instr *intr,
                          bool fold_field)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *orig_base = intr->src[0].ssa;
   nir_def *offset = intr->src[1].ssa;
   nir_def *orig_bound = intr->src[2].ssa;
   unsigned load_size = (intr->def.bit_size / 8) * intr->num_components;
   nir_def *address = fold_field ? bounded_field_address(b, intr) : NULL;

   if (!address) {
      /* Bounds check compatibly with the hardware address mode */
      nir_def *valid = check_in_bounds(b, intr);
      nir_def *base =
         nir_bcsel(b, valid, orig_base, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      offset = bound_offset(b, valid, nir_scalar_resolved(offset, 0), load_size);
      address = nir_iadd(b, base, nir_u2u64(b, offset));
   }

   enum gl_access_qualifier access = nir_intrinsic_access(intr);

   if (intr->intrinsic == nir_intrinsic_load_global_constant_bounded) {
      access |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
   }

   if ((access & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) ==
          (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER) &&
       !(access & (ACCESS_COHERENT | ACCESS_VOLATILE)) &&
       bounded_descriptor_always_valid(orig_base, orig_bound)) {
      access |= ACCESS_CAN_SPECULATE;
   }
   nir_def *val =
      intr->intrinsic == nir_intrinsic_load_global_constant_bounded
         ? nir_load_global_constant(
              b, intr->def.num_components, intr->def.bit_size, address,
              .align_mul = nir_intrinsic_align_mul(intr),
              .align_offset = nir_intrinsic_align_offset(intr), .access = access)
         : nir_load_global(
              b, intr->def.num_components, intr->def.bit_size, address,
              .align_mul = nir_intrinsic_align_mul(intr),
              .align_offset = nir_intrinsic_align_offset(intr), .access = access);

   nir_def_replace(&intr->def, val);
}

static bool
hk_ubo_offset_is_const(nir_def *def, unsigned depth)
{
   if (nir_def_is_const(def))
      return true;
   if (depth == 0)
      return false;

   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu)
      return false;

   const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < num_inputs; ++i) {
      if (!hk_ubo_offset_is_const(alu->src[i].src.ssa, depth - 1))
         return false;
   }
   return num_inputs > 0;
}

/* Return whether a uniform buffer descriptor can be prefetched by uniform DMA
 * (root-table dynamic UBO, inline uniform block, or constant-index UBO in a
 * static descriptor set). Bindless/mutable or dynamically-indexed UBO
 * descriptors cannot be prefetched by uniform DMA. */
static bool
hk_ubo_desc_can_uniform_dma(nir_def *desc, uint8_t static_set_mask)
{
   nir_scalar s = nir_scalar_resolved(desc, 0);
   nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(s.def);
   if (!load)
      return true;

   if (load->intrinsic == nir_intrinsic_load_global_constant_offset) {
      if (!hk_ubo_offset_is_const(load->src[1].ssa, 4))
         return false;
      nir_intrinsic_instr *set_load = nir_src_as_intrinsic(load->src[0]);
      if (set_load &&
          set_load->intrinsic == nir_intrinsic_load_descriptor_set_agx) {
         const unsigned set = nir_intrinsic_desc_set(set_load);
         return set < 8 && (static_set_mask & BITFIELD_BIT(set));
      }
      return false;
   }

   /* Dynamic UBOs load from the root table via load_global_constant. */
   return true;
}

/* Keep naturally aligned robustBufferAccess2 UBO loads as base-plus-index
 * global constant loads. Constant-offset loads from uniform-DMA-eligible
 * descriptors are left for nir_lower_explicit_io + uniform DMA prefetching so
 * static UBO contents stay in uniform registers.
 *
 * Both maxUniformBufferRange and AGX_ZERO_PAGE_SIZE are 64 KiB, and
 * robustUniformBufferAccessSizeAlignment equals HK_MIN_UBO_ALIGNMENT (64 B).
 * Checking the 64-byte record offset against the descriptor bound lets
 * neighboring fields share one bounds check and base select, while masking the
 * offset into the 64 KiB zero page keeps out-of-bounds loads within the zero
 * page without clamping the offset inside the select. */
static unsigned
ubo_index_trailing_zeros(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s)) {
      uint32_t v = (uint32_t)nir_scalar_as_uint(s);
      return v ? (unsigned)__builtin_ctz(v) : 32u;
   }
   if (!depth || !nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return 0;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_mov:
      return ubo_index_trailing_zeros(nir_scalar_chase_alu_src(s, 0),
                                      depth - 1);
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior:
   case nir_op_ixor: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (a.def->bit_size != 32 || b.def->bit_size != 32)
         return 0;
      return MIN2(ubo_index_trailing_zeros(a, depth - 1),
                  ubo_index_trailing_zeros(b, depth - 1));
   }
   case nir_op_iand: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (a.def->bit_size != 32 || b.def->bit_size != 32)
         return 0;
      return MAX2(ubo_index_trailing_zeros(a, depth - 1),
                  ubo_index_trailing_zeros(b, depth - 1));
   }
   case nir_op_imul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (a.def->bit_size != 32 || b.def->bit_size != 32)
         return 0;
      return MIN2(ubo_index_trailing_zeros(a, depth - 1) +
                     ubo_index_trailing_zeros(b, depth - 1),
                  32u);
   }
   case nir_op_amul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (a.def->bit_size != 32 || b.def->bit_size != 32)
         return 0;
      return MIN2(MIN2(ubo_index_trailing_zeros(a, depth - 1), 24u) +
                     MIN2(ubo_index_trailing_zeros(b, depth - 1), 24u),
                  32u);
   }
   case nir_op_ishl: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (a.def->bit_size != 32 || !nir_scalar_is_const(sh))
         return 0;
      return MIN2(ubo_index_trailing_zeros(a, depth - 1) +
                     ((uint32_t)nir_scalar_as_uint(sh) & 31u),
                  32u);
   }
   case nir_op_ushr: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (a.def->bit_size != 32 || !nir_scalar_is_const(sh))
         return 0;
      unsigned bits = (uint32_t)nir_scalar_as_uint(sh) & 31u;
      unsigned tz = ubo_index_trailing_zeros(a, depth - 1);
      return tz >= 32u ? 32u : (tz > bits ? tz - bits : 0u);
   }
   case nir_op_bcsel: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 1);
      nir_scalar b = nir_scalar_chase_alu_src(s, 2);
      if (a.def->bit_size != 32 || b.def->bit_size != 32)
         return 0;
      return MIN2(ubo_index_trailing_zeros(a, depth - 1),
                  ubo_index_trailing_zeros(b, depth - 1));
   }
   default:
      return 0;
   }
}

/* Decompose a 32-bit UBO vec4 array index into an aligned base (trailing zeros
 * >= align_bits) plus a 32-bit constant offset so sibling loads inside the same
 * 64-byte (or 32-byte) UBO alignment granule share one bounds check and safe
 * base select. */
static bool
peel_aligned_ubo_index(nir_scalar s, unsigned align_bits, unsigned depth,
                       nir_scalar *base_out, uint32_t *off_out)
{
   s = nir_scalar_chase_movs(s);
   if (depth && nir_scalar_is_alu(s) && s.def->bit_size == 32) {
      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd || op == nir_op_ior) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar k = nir_scalar_chase_alu_src(s, i);
            nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
            if (!nir_scalar_is_const(k) || nir_scalar_is_const(other))
               continue;
            const uint32_t c = (uint32_t)nir_scalar_as_uint(k);
            if (op == nir_op_ior) {
               const unsigned tz = ubo_index_trailing_zeros(other, 6);
               if (tz < 32u && (c >> tz) != 0)
                  continue;
            }
            if (peel_aligned_ubo_index(other, align_bits, depth - 1, base_out,
                                       off_out)) {
               *off_out += c;
               return true;
            }
         }
      }
   }

   if (ubo_index_trailing_zeros(s, 6) >= align_bits) {
      *base_out = s;
      *off_out = 0;
      return true;
   }
   return false;
}

static bool
hk_lower_aligned_ubo(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint8_t static_set_mask = *(const uint8_t *)data;
   if (intr->intrinsic != nir_intrinsic_load_deref ||
       intr->def.bit_size != 32 ||
       intr->num_components > 4 ||
       (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
      return false;

   nir_deref_instr *leaf = nir_src_as_deref(intr->src[0]);
   if (leaf->modes != nir_var_mem_ubo ||
       (glsl_get_explicit_stride(leaf->type) != 0 &&
        glsl_get_explicit_stride(leaf->type) != 4))
      return false;

   uint32_t mul, disp;
   if (!nir_get_explicit_deref_align(leaf, true, &mul, &disp) ||
       mul < 4 || (disp & 3) || (mul & (mul - 1)))
      return false;

   const uint32_t size = intr->num_components * 4u;
   if ((disp & 63u) + size > 64u || (mul < 64u && (disp % mul) + size > mul))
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

   /* Require a zero base offset on the bounded descriptor so the deref
    * alignment matches the byte offset from the descriptor base. */
   nir_scalar base_off = nir_scalar_resolved(root->parent.ssa, 3);
   if (!nir_scalar_is_const(base_off) || nir_scalar_as_uint(base_off) != 0) {
      nir_deref_path_finish(&path);
      return false;
   }

   /* Inline uniform blocks carry their exact binding size as a constant in
    * channel 2 and are neither padded to HK_MIN_UBO_ALIGNMENT (64 B) nor
    * bounded to AGX_ZERO_PAGE_SIZE. Keep them on explicit I/O so byte-exact
    * bounds checks are preserved. */
   nir_scalar root_bound = nir_scalar_resolved(root->parent.ssa, 2);
   if (nir_scalar_is_const(root_bound)) {
      nir_deref_path_finish(&path);
      return false;
   }

   /* Preserve constant-offset UBO loads on uniform-DMA-eligible descriptors
    * for uniform DMA prefetching, and verify every deref step so dynamic
    * array indices cannot wrap 32-bit byte offsets back into bounds. */
   bool const_offset = true;
   uint64_t const_off = 0;
   unsigned dyn_steps = 0;
   for (unsigned i = 1; path.path[i]; ++i) {
      nir_deref_instr *d = path.path[i];
      switch (d->deref_type) {
      case nir_deref_type_cast:
         break;
      case nir_deref_type_struct: {
         int field_off =
            glsl_get_struct_field_offset(path.path[i - 1]->type, d->strct.index);
         if (field_off < 0) {
            nir_deref_path_finish(&path);
            return false;
         }
         const_off += (uint64_t)field_off;
         break;
      }
      case nir_deref_type_array: {
         unsigned stride = nir_deref_instr_array_stride(d);
         if (stride == 0) {
            nir_deref_path_finish(&path);
            return false;
         }
         if (nir_src_is_const(d->arr.index)) {
            if (d->arr.in_bounds) {
               uint64_t cidx = nir_src_as_uint(d->arr.index);
               if (cidx > (AGX_ZERO_PAGE_SIZE - 1u) / stride) {
                  nir_deref_path_finish(&path);
                  return false;
               }
               const_off += cidx * stride;
            } else {
               int64_t sidx = nir_src_as_int(d->arr.index);
               if (sidx < 0 ||
                   (uint64_t)sidx > (AGX_ZERO_PAGE_SIZE - 1u) / stride) {
                  nir_deref_path_finish(&path);
                  return false;
               }
               const_off += (uint64_t)sidx * stride;
            }
         } else {
            const_offset = false;
            dyn_steps++;
         }
         break;
      }
      default:
         nir_deref_path_finish(&path);
         return false;
      }
   }
   if (const_off >= AGX_ZERO_PAGE_SIZE || dyn_steps >= 65535) {
      nir_deref_path_finish(&path);
      return false;
   }
   if (const_offset &&
       hk_ubo_desc_can_uniform_dma(root->parent.ssa, static_set_mask)) {
      nir_deref_path_finish(&path);
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   /* Keep a dynamically indexed vec4 array index in elements. Both the
    * descriptor and the zero page address at most AGX_ZERO_PAGE_SIZE / 16
    * such elements, so checking the full 32-bit index before masking avoids
    * scaling before the bounds check and prevents 32-bit wraparound. */
   nir_deref_instr *member = path.path[1];
   if (member &&
       member->deref_type == nir_deref_type_struct &&
       glsl_get_struct_field_offset(root->type, member->strct.index) == 0 &&
       path.path[2] == leaf && leaf->deref_type == nir_deref_type_array &&
       nir_deref_instr_array_stride(leaf) == 16 &&
       leaf->arr.index.ssa->bit_size == 32 &&
       !nir_src_is_const(leaf->arr.index) && mul >= 16 && (disp % 16) == 0) {
      STATIC_ASSERT(HK_MIN_UBO_ALIGNMENT >= 16);
      STATIC_ASSERT((AGX_ZERO_PAGE_SIZE & (AGX_ZERO_PAGE_SIZE - 1)) == 0);
      STATIC_ASSERT(HK_MIN_UBO_ALIGNMENT <= AGX_ZERO_PAGE_SIZE);
      const unsigned record_elems = HK_MIN_UBO_ALIGNMENT / 16;
      const unsigned align_bits = util_logbase2(record_elems);
      nir_def *desc = root->parent.ssa;
      nir_def *base = nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                             nir_channel(b, desc, 1));
      nir_def *bound = nir_channel(b, desc, 2);
      nir_def *idx = leaf->arr.index.ssa;
      /* Round the descriptor's size using the advertised HK_MIN_UBO_ALIGNMENT
       * granule and cap at AGX_ZERO_PAGE_SIZE / 16 so oversized bindings
       * cannot alias past the 64 KiB mask. Because elements is a multiple of
       * record_elems (and any power-of-two divisor group_elems), idx < elements
       * equals record_idx < elements whenever idx = record_idx + lane with
       * record_idx aligned to group_elems and 0 <= lane < group_elems (even
       * across 32-bit wrap of record_idx). */
      nir_def *elements = nir_iadd(
         b, nir_iand_imm(b, nir_ushr_imm(b, bound, 4), ~(record_elems - 1)),
         nir_bcsel(
            b,
            nir_ine_imm(b, nir_iand_imm(b, bound, HK_MIN_UBO_ALIGNMENT - 1),
                        0),
            nir_imm_int(b, record_elems), nir_imm_int(b, 0)));
      elements = nir_umin(b, elements, nir_imm_int(b, AGX_ZERO_PAGE_SIZE / 16));

      nir_def *record_idx = idx;
      uint32_t lane = 0;
      nir_scalar aligned_base;
      uint32_t aligned_off = 0;
      unsigned group_elems = record_elems;
      bool peeled = peel_aligned_ubo_index(nir_get_scalar(idx, 0), align_bits,
                                           4, &aligned_base, &aligned_off);
      if (!peeled && align_bits > 1) {
         group_elems = 2;
         peeled = peel_aligned_ubo_index(nir_get_scalar(idx, 0), 1, 4,
                                         &aligned_base, &aligned_off);
      }
      if (peeled && aligned_off != 0) {
         lane = aligned_off & (group_elems - 1);
         const uint32_t record_off = aligned_off & ~(group_elems - 1);
         nir_def *base_def = nir_channel(b, aligned_base.def, aligned_base.comp);
         record_idx =
            record_off ? nir_iadd_imm(b, base_def, record_off) : base_def;
      }

      nir_def *valid = nir_ult(b, record_idx, elements);
      nir_def *safe = nir_bcsel(b, valid, base,
                                nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *element =
         nir_iand_imm(b, record_idx, AGX_ZERO_PAGE_SIZE / 16 - 1);
      nir_def *byte = nir_ishl_imm(b, element, 4);
      nir_def *load_base =
         lane ? nir_iadd_imm(b, safe, (uint64_t)lane * 16) : safe;
      const bool can_speculate = ubo_root_always_valid(desc);
      nir_def *value = nir_load_global_constant(
         b, intr->num_components, 32,
         nir_iadd(b, load_base, nir_u2u64(b, byte)), .align_mul = 16,
         .align_offset = 0,
         .access = nir_intrinsic_access(intr) | ACCESS_NON_WRITEABLE |
                   ACCESS_CAN_REORDER |
                   (can_speculate ? ACCESS_CAN_SPECULATE : 0));
      nir_def_replace(&intr->def, value);
      nir_deref_path_finish(&path);
      return true;
   }

   const uint32_t max_dyn_bytes = AGX_ZERO_PAGE_SIZE - 1u - (uint32_t)const_off;
   nir_def *no_overflow = NULL;
   nir_def *addr = root->parent.ssa;
   for (unsigned i = 1; path.path[i]; ++i) {
      nir_deref_instr *d = path.path[i];
      if (d->deref_type == nir_deref_type_array &&
          !nir_src_is_const(d->arr.index)) {
         unsigned stride = nir_deref_instr_array_stride(d);
         uint64_t max_idx = max_dyn_bytes / stride;
         nir_def *in_range = nir_ule_imm(b, d->arr.index.ssa, max_idx);
         no_overflow =
            no_overflow ? nir_iand(b, no_overflow, in_range) : in_range;
      }
      addr = nir_explicit_io_address_from_deref(
         b, d, addr, nir_address_format_64bit_bounded_global);
   }
   nir_deref_path_finish(&path);

   nir_def *base = nir_pack_64_2x32_split(b, nir_channel(b, addr, 0),
                                          nir_channel(b, addr, 1));
   nir_def *off = nir_channel(b, addr, 3);
   nir_def *bound = nir_channel(b, addr, 2);

   STATIC_ASSERT(HK_MIN_UBO_ALIGNMENT == 64);
   STATIC_ASSERT(AGX_ZERO_PAGE_SIZE == 65536);
   nir_def *record = nir_iand_imm(b, off, ~63u);
   nir_def *valid = nir_ult(b, record, bound);
   if (no_overflow)
      valid = nir_iand(b, no_overflow, valid);
   if (dyn_steps > 1)
      valid = nir_iand(b, valid, nir_ult_imm(b, off, AGX_ZERO_PAGE_SIZE));
   const unsigned alignment = MIN2(mul, 64u);
   nir_def *safe = nir_bcsel(b, valid, base,
                             nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   nir_def *index =
      nir_iand_imm(b, off, (AGX_ZERO_PAGE_SIZE - 1u) & ~(alignment - 1u));
   index = nir_ior_imm(b, index, disp % alignment);
   const bool can_speculate = ubo_root_always_valid(root->parent.ssa);
   nir_def *address = nir_iadd(b, safe, nir_u2u64(b, index));
   nir_def *value = nir_load_global_constant(
      b, intr->num_components, 32, address,
      .align_mul = alignment, .align_offset = disp % alignment,
      .access = nir_intrinsic_access(intr) | ACCESS_NON_WRITEABLE |
                ACCESS_CAN_REORDER |
                (can_speculate ? ACCESS_CAN_SPECULATE : 0));
   nir_def_replace(&intr->def, value);
   return true;
}

bool
hk_lower_aligned_ubo_nir(nir_shader *nir, uint8_t static_set_mask)
{
   return nir_shader_intrinsics_pass(nir, hk_lower_aligned_ubo,
                                     nir_metadata_control_flow,
                                     &static_set_mask);
}

static bool
hk_eval_const_u32(nir_scalar s, unsigned depth, uint32_t *out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      *out = (uint32_t)nir_scalar_as_uint(s);
      return true;
   }
   if (!depth || !nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   uint32_t a, b;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_iadd:
      if (hk_eval_const_u32(nir_scalar_chase_alu_src(s, 0), depth - 1, &a) &&
          hk_eval_const_u32(nir_scalar_chase_alu_src(s, 1), depth - 1, &b)) {
         *out = a + b;
         return true;
      }
      return false;
   case nir_op_imul:
   case nir_op_amul:
      if (hk_eval_const_u32(nir_scalar_chase_alu_src(s, 0), depth - 1, &a) &&
          hk_eval_const_u32(nir_scalar_chase_alu_src(s, 1), depth - 1, &b)) {
         *out = a * b;
         return true;
      }
      return false;
   case nir_op_ishl:
      if (hk_eval_const_u32(nir_scalar_chase_alu_src(s, 0), depth - 1, &a) &&
          hk_eval_const_u32(nir_scalar_chase_alu_src(s, 1), depth - 1, &b)) {
         *out = a << (b & 31u);
         return true;
      }
      return false;
   default:
      return false;
   }
}

static nir_def *
hk_bounded_store_in_bounds(nir_builder *b, nir_def *offset, nir_def *bound,
                           unsigned bytes)
{
   uint32_t c;
   if (hk_eval_const_u32(nir_get_scalar(offset, 0), 8, &c)) {
      if (c > UINT32_MAX - bytes)
         return nir_imm_false(b);
      return nir_uge_imm(b, bound, c + bytes);
   }
   if (bytes == 1)
      return nir_ult(b, offset, bound);
   return nir_ult(b, offset, nir_usub_sat(b, bound, nir_imm_int(b, bytes - 1)));
}

/* nir_lower_explicit_io() scalarizes every bounded SSBO store into separate
 * per-component `if (offset + k < bound) store_global.1` blocks, undoing
 * nir_opt_load_store_vectorize() and turning each vec4 store into 4 branches
 * and 4 32-bit transactions.
 *
 * Lower eligible SSBO store_derefs directly before nir_lower_explicit_io():
 * - Under nullDescriptor-only (storage_buffers == DISABLED): any non-null
 *   descriptor has bound != 0 (out-of-bounds is UB), so guard the whole
 *   vector (or scalar) store with a single uniform `if (bound != 0)`.
 * - Under robustBufferAccess / robustBufferAccess2: guard the fast path
 *   with a single `offset < usub_sat(bound, total_B - 1)` (whose RHS hoists
 *   to the preamble) executing one vector store_global, with a monotonic
 *   nested partial-tail fallback in the else branch (skipped via
 *   jmp_exec_none on in-bounds and OOB warps alike) so byte-exact per-element
 *   robustness2 semantics are preserved for arbitrary unaligned buffer sizes. */
bool
hk_nir_lower_bounded_ssbo_vector_stores(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   nir_address_format addr_format)
{
   if (addr_format != nir_address_format_64bit_bounded_global &&
       addr_format != nir_address_format_64bit_bounded_global_map)
      return false;

   const bool null_only =
      ssbo_robust == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
   const unsigned addr_comps = nir_address_format_num_components(addr_format);

   bool any = false;
   struct util_dynarray stores;
   util_dynarray_init(&stores, NULL);

   nir_foreach_function_impl(impl, nir) {
      util_dynarray_clear(&stores);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_deref)
               continue;

            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (!deref || deref->modes != nir_var_mem_ssbo)
               continue;

            nir_def *val = intr->src[1].ssa;
            const unsigned bit_size = val->bit_size;
            if (bit_size != 8 && bit_size != 16 && bit_size != 32)
               continue;

            const unsigned elem_B = bit_size / 8;
            const unsigned vec_stride = glsl_get_explicit_stride(deref->type);
            if (vec_stride != 0 && vec_stride != elem_B)
               continue;

            const nir_component_mask_t wmask = nir_intrinsic_write_mask(intr);
            const unsigned count = util_bitcount(wmask);
            if (count == 0 || count > 4 || wmask != BITFIELD_MASK(count))
               continue;
            if (!null_only && count < 2)
               continue;

            uint32_t align_mul = 0, align_offset = 0;
            if (!nir_get_explicit_deref_align(deref, true, &align_mul,
                                              &align_offset)) {
               align_mul = elem_B;
               align_offset = 0;
            }
            if (nir_combined_align(align_mul, align_offset) < elem_B)
               continue;

            nir_deref_path path;
            nir_deref_path_init(&path, deref, NULL);
            nir_deref_instr *root = path.path[0];
            bool ok = root && root->deref_type == nir_deref_type_cast &&
                      !nir_def_as_deref_or_null(root->parent.ssa) &&
                      root->parent.ssa->bit_size == 32 &&
                      root->parent.ssa->num_components == addr_comps;
            for (unsigned i = 1; ok && path.path[i]; ++i) {
               nir_deref_type t = path.path[i]->deref_type;
               ok = t == nir_deref_type_struct || t == nir_deref_type_array ||
                    t == nir_deref_type_ptr_as_array ||
                    t == nir_deref_type_cast;
            }
            nir_deref_path_finish(&path);
            if (ok)
               util_dynarray_append(&stores, intr);
         }
      }

      if (util_dynarray_num_elements(&stores, nir_intrinsic_instr *) == 0) {
         nir_no_progress(impl);
         continue;
      }

      util_dynarray_foreach(&stores, nir_intrinsic_instr *, p) {
         nir_intrinsic_instr *intr = *p;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         nir_def *val = intr->src[1].ssa;
         const unsigned bit_size = val->bit_size;
         const unsigned elem_B = bit_size / 8;
         const nir_component_mask_t wmask = nir_intrinsic_write_mask(intr);
         const unsigned count = util_bitcount(wmask);
         const enum gl_access_qualifier access = nir_intrinsic_access(intr);

         uint32_t align_mul = 0, align_offset = 0;
         if (!nir_get_explicit_deref_align(deref, true, &align_mul,
                                           &align_offset)) {
            align_mul = elem_B;
            align_offset = 0;
         }

         nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));

         nir_deref_path path;
         nir_deref_path_init(&path, deref, NULL);
         nir_def *root_addr = path.path[0]->parent.ssa;
         nir_def *bound = nir_channel(&b, root_addr, 2);
         nir_def *store_val =
            count == val->num_components ? val : nir_trim_vector(&b, val, count);

         if (null_only) {
            nir_push_if(&b, nir_ine_imm(&b, bound, 0));
            nir_def *addr = root_addr;
            for (unsigned i = 1; path.path[i]; ++i) {
               addr = nir_explicit_io_address_from_deref(&b, path.path[i], addr,
                                                         addr_format);
            }
            nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, addr, 0),
                                                   nir_channel(&b, addr, 1));
            nir_def *offset = nir_channel(&b, addr, 3);
            nir_def *gaddr = nir_iadd(&b, base, nir_u2u64(&b, offset));
            nir_store_global(&b, store_val, gaddr,
                             .write_mask = BITFIELD_MASK(count),
                             .align_mul = align_mul,
                             .align_offset = align_offset, .access = access);
            nir_pop_if(&b, NULL);
         } else {
            nir_def *addr = root_addr;
            for (unsigned i = 1; path.path[i]; ++i) {
               addr = nir_explicit_io_address_from_deref(&b, path.path[i], addr,
                                                         addr_format);
            }
            nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, addr, 0),
                                                   nir_channel(&b, addr, 1));
            nir_def *offset = nir_channel(&b, addr, 3);
            const unsigned total_B = count * elem_B;
            nir_push_if(&b, hk_bounded_store_in_bounds(&b, offset, bound,
                                                       total_B));
            {
               nir_def *gaddr = nir_iadd(&b, base, nir_u2u64(&b, offset));
               nir_store_global(&b, store_val, gaddr,
                                .write_mask = BITFIELD_MASK(count),
                                .align_mul = align_mul,
                                .align_offset = align_offset, .access = access);
            }
            nir_push_else(&b, NULL);
            {
               unsigned opened = 0;
               for (unsigned j = 0; j < count - 1; ++j) {
                  nir_push_if(&b, hk_bounded_store_in_bounds(&b, offset, bound,
                                                             (j + 1) * elem_B));
                  opened++;
                  nir_def *lane_off =
                     j ? nir_iadd_imm(&b, offset, j * elem_B) : offset;
                  nir_def *lane_addr =
                     nir_iadd(&b, base, nir_u2u64(&b, lane_off));
                  nir_store_global(
                     &b, nir_channel(&b, store_val, j), lane_addr,
                     .write_mask = 1, .align_mul = align_mul,
                     .align_offset = (align_offset + j * elem_B) % align_mul,
                     .access = access);
               }
               while (opened--)
                  nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);
         }
         nir_deref_path_finish(&path);

         nir_instr_remove(&intr->instr);
         nir_deref_instr_remove_if_unused(deref);
      }

      any |= nir_progress(true, impl, nir_metadata_none);
   }

   util_dynarray_fini(&stores);
   return any;
}

struct global_load_lowering {
   /* Share the record address where the unfolded check pays a 64-bit add
    * per load anyway. On AGX3B the compiler gives device loads an unscaled
    * 32-bit byte index register (agx_optimize_nir()'s byte_indices), so the
    * unfolded check needs no 64-bit add and a folded record address would
    * add one (low add, carry, high add) for every record. */
   bool fold_field;
   /* The bounded field loads to fold: those whose record (base, index and
    * bound) at least one other bounded field load in the same block also
    * reads. A record read by one field load has no address to share, and
    * folding it alone costs an instruction more than the unfolded check. */
   struct set *shared_fields;
   bool soft_fault;
   /* With soft faults, storage-buffer loads use the soft-fault form as well:
    * load, then zero the value when the access is out of bounds. */
   bool storage_result_select;
};

static bool
is_eligible_physical_sparse_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   const nir_deref_instr *leaf = nir_src_as_deref(intr->src[0]);
   if (!leaf || leaf->modes != nir_var_mem_global)
      return false;

   nir_deref_path path;
   nir_deref_path_init(&path, (nir_deref_instr *)leaf, NULL);
   const nir_deref_instr *root = path.path[0];
   const bool ok = root->deref_type == nir_deref_type_cast &&
                   root->parent.ssa->num_components == 1 &&
                   root->parent.ssa->bit_size == 64;
   nir_deref_path_finish(&path);
   return ok;
}

static bool
lower_physical_sparse_load(nir_builder *b, nir_intrinsic_instr *intr,
                           UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   nir_deref_instr *leaf = nir_src_as_deref(intr->src[0]);
   if (!leaf || leaf->modes != nir_var_mem_global)
      return false;

   /* The direct-refit importer versions its decoder and sibling-bounds
    * reader before inlining. The empty arm keeps native loads. */
   bool known_nonempty = false;
   for (nir_cf_node *node = &intr->instr.block->cf_node;
        b->shader->info.internal && node->parent; node = node->parent) {
      if (node->parent->type != nir_cf_node_if)
         continue;
      nir_if *branch = nir_cf_node_as_if(node->parent);
      nir_instr *condition = nir_def_instr(branch->condition.ssa);
      if (condition->type != nir_instr_type_intrinsic ||
          nir_instr_as_intrinsic(condition)->intrinsic !=
             nir_intrinsic_load_physical_sparse_nonempty_agx)
         continue;
      foreach_list_typed(nir_cf_node, child, node, &branch->then_list)
         known_nonempty |= child == node;
      if (!known_nonempty)
         return false;
      break;
   }

   nir_deref_path path;
   nir_deref_path_init(&path, leaf, NULL);
   nir_deref_instr *root = path.path[0];
   if (root->deref_type != nir_deref_type_cast ||
       root->parent.ssa->num_components != 1 ||
       root->parent.ssa->bit_size != 64) {
      nir_deref_path_finish(&path);
      return false;
   }

   /* Generated read-only aliases are not coherent with the writable VA
    * within an M5 dispatch. Only unbound sparse pages need substituted
    * storage; resident reads must keep the application's original VA. */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *table = nir_load_root_agx(b);
#define MAP_FIELD(field) nir_load_global_constant( \
   b, 1, 64, nir_iadd_imm(b, table, hk_root_descriptor_offset(field)), \
   .align_mul = 8)
   nir_def *map = MAP_FIELD(physical_sparse_map);
   nir_def *heap_base = MAP_FIELD(physical_sparse_base);
   nir_def *heap_size = MAP_FIELD(physical_sparse_size);
#undef MAP_FIELD
   nir_def *address = path.path[0]->parent.ssa;
   for (unsigned i = 1; path.path[i]; i++)
      address = nir_explicit_io_address_from_deref(
         b, path.path[i], address, nir_address_format_64bit_global);
   const unsigned bits = intr->def.bit_size;
   const unsigned memory_bits = bits == 1 ? 32 : bits;
   const unsigned units = memory_bits == 64 ? 2 : 1;
   const unsigned unit_bits = MIN2(memory_bits, 32);
   const unsigned stride = glsl_get_explicit_stride(leaf->type);
   uint32_t align_mul, align_offset;
   if (!nir_get_explicit_deref_align(leaf, true, &align_mul, &align_offset)) {
      align_mul = memory_bits / 8;
      align_offset = 0;
   }
   nir_def *components[NIR_MAX_VEC_COMPONENTS];
   nir_def *direct[NIR_MAX_VEC_COMPONENTS];
   nir_if *sparse_if = NULL;
   if (!known_nonempty) {
      nir_def *count = nir_load_global_constant(b, 1, 32, map, .align_mul = 4);
      sparse_if = nir_push_if(b, nir_ine_imm(b, count, 0));
   }
   for (unsigned c = 0; c < intr->def.num_components; c++) {
      nir_def *parts[2];
      for (unsigned u = 0; u < units; u++) {
         const unsigned byte = c * (stride ? stride : memory_bits / 8) +
                               u * unit_bits / 8;
         nir_def *ptr = nir_iadd_imm(b, address, byte);
         nir_def *relative = nir_isub(b, ptr, heap_base);
         nir_def *valid = nir_ult(b, relative, heap_size);
         nir_def *page = nir_ushr_imm(b, relative, 14);
         nir_def *word = nir_bcsel(b, valid, nir_ushr_imm(b, page, 5),
                                   nir_imm_int64(b, 0));
         nir_def *entry_addr =
            nir_iadd_imm(b, nir_iadd(b, map, nir_ishl_imm(b, word, 2)), 16);
         /* Keep bitmap reads inside the versioned sparse arm. */
         nir_def *entry = known_nonempty
            ? nir_load_global(b, 1, 32, entry_addr, .align_mul = 4)
            : nir_load_global_constant(b, 1, 32, entry_addr, .align_mul = 4);
         nir_def *mask = nir_ishl(b, nir_imm_int(b, 1),
            nir_iand_imm(b, nir_u2u32(b, page), 31));
         nir_def *nonresident = nir_iand(b, valid,
            nir_ine_imm(b, nir_iand(b, entry, mask), 0));
         nir_def *read_address = nir_bcsel(b, nonresident,
            nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS), ptr);
         parts[u] = nir_load_global(b, 1, unit_bits, read_address,
            .align_mul = MIN2(align_mul, unit_bits / 8),
            .align_offset = (align_offset + byte) % MIN2(align_mul, unit_bits / 8),
            .access = nir_intrinsic_access(intr));
      }
      components[c] = units == 2
         ? nir_pack_64_2x32(b, nir_vec2(b, parts[0], parts[1]))
         : bits == 1 ? nir_ine_imm(b, parts[0], 0) : parts[0];
   }
   if (sparse_if) {
      nir_push_else(b, sparse_if);
      for (unsigned c = 0; c < intr->def.num_components; c++) {
         const unsigned byte = c * (stride ? stride : memory_bits / 8);
         direct[c] = nir_load_global(b, 1, memory_bits,
            nir_iadd_imm(b, address, byte),
            .align_mul = align_mul,
            .align_offset = (align_offset + byte) % align_mul,
            .access = nir_intrinsic_access(intr));
         if (bits == 1)
            direct[c] = nir_ine_imm(b, direct[c], 0);
      }
      nir_pop_if(b, sparse_if);
      for (unsigned c = 0; c < intr->def.num_components; c++)
         components[c] = nir_if_phi(b, components[c], direct[c]);
   }
   nir_def_rewrite_uses(&intr->def,
                        nir_vec(b, components, intr->def.num_components));
   nir_instr_remove(&intr->instr);
   nir_deref_path_finish(&path);
   return true;
}


static bool
lower_sparse_refit_condition(nir_builder *b, nir_intrinsic_instr *intr,
                             UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_physical_sparse_nonempty_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *slot = nir_iadd_imm(b, nir_load_root_agx(b),
                              hk_root_descriptor_offset(physical_sparse_map));
   nir_def *map = nir_load_global_constant(b, 1, 64, slot, .align_mul = 8);
   /* The physical sparse map starts with its nonresident page count. */
   nir_def *count = nir_load_global_constant(b, 1, 32, map, .align_mul = 4);
   nir_def_replace(&intr->def, nir_ine_imm(b, count, 0));
   return true;
}

/*
 * Sparse residency for a texel buffer on G13 and G14.
 *
 * hk_buffer_view.c builds a texel buffer as a plain linear 2D texture over
 * the buffer's read-only alias, so the texture unit has no residency to
 * report and every sparse texel fetch or read comes back resident.  Take the
 * residency of the texel's page from the device-wide map of non-resident
 * sparse pages instead.  The data needs no masking: unbound pages read as
 * zero through the read-only alias.
 */
static bool
lower_sparse_texel_buffer_residency(nir_builder *b, nir_instr *instr,
                                    void *data)
{
   const struct hk_device *dev = data;
   nir_def *handle, *coord, *def;

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!tex->is_sparse || tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
         return false;

      const int handle_idx =
         nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
      const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (handle_idx < 0 || coord_idx < 0)
         return false;

      handle = tex->src[handle_idx].src.ssa;
      coord = tex->src[coord_idx].src.ssa;
      def = &tex->def;
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_bindless_image_sparse_load ||
          nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_BUF)
         return false;

      handle = intr->src[0].ssa;
      coord = intr->src[1].ssa;
      def = &intr->def;
   } else {
      return false;
   }

   /* The lookup has control flow, so build it ahead of the access: the code
    * that patches the result below must share the access's block. */
   b->cursor = nir_before_instr(instr);

   nir_def *table = nir_load_root_agx(b);
#define ROOT_FIELD(field) nir_load_global_constant( \
   b, 1, 64, nir_iadd_imm(b, table, hk_root_descriptor_offset(field)), \
   .align_mul = 8)
   nir_def *map = ROOT_FIELD(physical_sparse_map);
   nir_def *heap_base = ROOT_FIELD(physical_sparse_base);
   nir_def *heap_size = ROOT_FIELD(physical_sparse_size);
#undef ROOT_FIELD

   nir_def *nonresident = libagx_buffer_texture_nonresident(
      b, nir_load_from_texture_handle_agx(b, handle),
      nir_channel(b, coord, 0), map, heap_base, heap_size,
      nir_imm_int64(b, dev->dev.sparse_ro_offset));

   b->cursor = nir_after_instr(instr);

   /* The residency code is the last component; bit 0 set is non-resident. */
   const unsigned code_idx = def->num_components - 1;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < code_idx; c++)
      comps[c] = nir_channel(b, def, c);
   comps[code_idx] =
      nir_bcsel(b, nir_ine_imm(b, nonresident, 0),
                nir_imm_intN_t(b, 1, def->bit_size),
                nir_channel(b, def, code_idx));

   nir_def_rewrite_uses_after(def, nir_vec(b, comps, def->num_components));
   return true;
}

/* Whether lower_load_global_bounded() lowers this load: the hard-fault form
 * of a bounded load.
 */
static bool
takes_bounded_check(const nir_intrinsic_instr *intrin,
                    const struct global_load_lowering *state)
{
   return (intrin->intrinsic == nir_intrinsic_load_global_bounded &&
           !(state->soft_fault && state->storage_result_select)) ||
          (intrin->intrinsic == nir_intrinsic_load_global_constant_bounded &&
           !state->soft_fault);
}

/* The record of a bounded field load, within one block: loads of one record
 * in one block can share the record address, which the block's first load
 * computes. Base and bound are compared by SSA def, so this expects the
 * shader to be CSE'd first.
 */
struct bounded_record_key {
   nir_block *block;
   nir_def *base, *bound, *index;
   unsigned index_comp;
};

struct word_record_key {
   nir_def *base, *bound, *record;
   unsigned record_comp;
};

struct word_field_use {
   nir_intrinsic_instr *intr;
   nir_block *block;
};

struct word_record_group {
   nir_block *cur_block;
   unsigned first_field;
   bool cur_shared;
   struct util_dynarray shared_blocks;
   struct util_dynarray loads;
};

static uint32_t
bounded_record_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct bounded_record_key));
}

static bool
bounded_record_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct bounded_record_key));
}

static uint32_t
word_record_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct word_record_key));
}

static bool
word_record_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct word_record_key));
}

/* Collect the bounded field loads that share their record with another one
 * in the same block into state->shared_fields. For strided word-field loads,
 * require two distinct field displacements in the same block and also include
 * loads of that record dominated by such a block.
 */
static void
find_shared_fields(nir_shader *nir, struct global_load_lowering *state)
{
   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *records = _mesa_hash_table_create(
      mem_ctx, bounded_record_key_hash, bounded_record_key_equal);

   nir_foreach_function_impl(impl, nir) {
      struct hash_table *word_groups = NULL;
      bool any_shared_word = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_scalar index;
            unsigned field;
            if (!takes_bounded_check(intr, state))
               continue;

            if (bounded_word_field_parts(intr, &index, &field)) {
               if (!word_groups) {
                  word_groups = _mesa_hash_table_create(
                     mem_ctx, word_record_key_hash, word_record_key_equal);
               }

               struct word_record_key wkey;
               memset(&wkey, 0, sizeof(wkey));
               wkey.base = intr->src[0].ssa;
               wkey.bound = intr->src[2].ssa;
               wkey.record = index.def;
               wkey.record_comp = index.comp;

               struct hash_entry *wentry =
                  _mesa_hash_table_search(word_groups, &wkey);
               struct word_record_group *g;
               if (!wentry) {
                  g = rzalloc(mem_ctx, struct word_record_group);
                  util_dynarray_init(&g->shared_blocks, mem_ctx);
                  util_dynarray_init(&g->loads, mem_ctx);
                  _mesa_hash_table_insert(
                     word_groups, ralloc_memdup(mem_ctx, &wkey, sizeof(wkey)),
                     g);
               } else {
                  g = wentry->data;
               }

               struct word_field_use use = {
                  .intr = intr,
                  .block = block,
               };
               util_dynarray_append(&g->loads, use);

               if (g->cur_block != block) {
                  g->cur_block = block;
                  g->first_field = field;
                  g->cur_shared = false;
               } else if (!g->cur_shared && field != g->first_field) {
                  g->cur_shared = true;
                  util_dynarray_append(&g->shared_blocks, block);
                  any_shared_word = true;
               }
               continue;
            }

            if (!bounded_field_parts(intr, &index, &field))
               continue;

            struct bounded_record_key key;
            memset(&key, 0, sizeof(key));
            key.block = block;
            key.base = intr->src[0].ssa;
            key.bound = intr->src[2].ssa;
            key.index = index.def;
            key.index_comp = index.comp;

            struct hash_entry *entry = _mesa_hash_table_search(records, &key);
            if (!entry) {
               _mesa_hash_table_insert(
                  records, ralloc_memdup(mem_ctx, &key, sizeof(key)), intr);
            } else {
               _mesa_set_add(state->shared_fields, entry->data);
               _mesa_set_add(state->shared_fields, intr);
            }
         }
      }

      if (any_shared_word) {
         nir_metadata_require(impl, nir_metadata_dominance);
         hash_table_foreach(word_groups, wentry) {
            struct word_record_group *g = wentry->data;
            if (!g->shared_blocks.size)
               continue;

            util_dynarray_foreach(&g->loads, struct word_field_use, u) {
               util_dynarray_foreach(&g->shared_blocks, nir_block *, sb) {
                  if (*sb == u->block || nir_block_dominates(*sb, u->block)) {
                     _mesa_set_add(state->shared_fields, u->intr);
                     break;
                  }
               }
            }
         }
      }
   }
   ralloc_free(mem_ctx);
}

static bool
lower_load_global_constant_offset_instr(nir_builder *b,
                                        nir_intrinsic_instr *intrin, void *data)
{
   const struct global_load_lowering *state = data;
   if (takes_bounded_check(intrin, state)) {
      lower_load_global_bounded(
         b, intrin,
         state->fold_field && _mesa_set_search(state->shared_fields, intrin));
      return true;
   }

   if (intrin->intrinsic != nir_intrinsic_load_global_constant_offset &&
       intrin->intrinsic != nir_intrinsic_load_global_constant_bounded &&
       intrin->intrinsic != nir_intrinsic_load_global_bounded)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *base_addr = intrin->src[0].ssa;
   nir_def *offset = intrin->src[1].ssa;
   nir_def *bound = NULL;

   unsigned bit_size = intrin->def.bit_size;
   assert(bit_size >= 8 && bit_size % 8 == 0);
   unsigned byte_size = bit_size / 8;
   unsigned load_size = byte_size * intrin->num_components;

   const bool bounded =
      intrin->intrinsic == nir_intrinsic_load_global_constant_bounded ||
      intrin->intrinsic == nir_intrinsic_load_global_bounded;
   if (bounded) {
      bound = intrin->src[2].ssa;
   }

   unsigned align_mul = nir_intrinsic_align_mul(intrin);
   unsigned align_offset = nir_intrinsic_align_offset(intrin);

   nir_def *addr = nir_iadd(b, base_addr, nir_u2u64(b, offset));
   nir_def *val =
      intrin->intrinsic == nir_intrinsic_load_global_bounded
         ? nir_load_global(b, intrin->def.num_components, intrin->def.bit_size,
                           addr, .align_mul = align_mul,
                           .align_offset = align_offset,
                           .access = nir_intrinsic_access(intrin))
         : nir_load_global_constant(b, intrin->def.num_components,
                                    intrin->def.bit_size, addr,
                                    .align_mul = align_mul,
                                    .align_offset = align_offset,
                                    .access = nir_intrinsic_access(intrin));

   if (bounded) {
      nir_scalar offs = nir_scalar_resolved(offset, 0);
      if (nir_scalar_is_const(offs)) {
         /* Compare the exclusive end against the descriptor's byte size.
          * Do not round the access down: a descriptor ending exactly where
          * this load begins must return zero with robustBufferAccess2. */
         uint64_t end = (uint64_t)nir_scalar_as_uint(offs) + load_size;
         val = end <= UINT32_MAX
                  ? bounds_check(b, val, nir_imm_int(b, end), bound)
                  : nir_imm_zero(b, val->num_components, val->bit_size);
      } else {
         /* (uint64_t)offset + load_size <= bound iff
          * offset < usub_sat(bound, load_size - 1) for every 32-bit offset
          * and bound (including bound == UINT32_MAX). Moving the constant
          * adjustment onto the descriptor bound keeps it uniform so preamble
          * hoisting and CSE replace per-load uadd_sat. */
         nir_def *limit =
            load_size > 1
               ? nir_usub_sat(b, bound, nir_imm_int(b, load_size - 1))
               : bound;
         val = bounds_check_lt(b, val, offset, limit);
      }
   }

   nir_def_replace(&intrin->def, val);
   return true;
}

static nir_cursor
hk_after_def(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   return instr->type == nir_instr_type_phi ? nir_after_phis(instr->block)
                                            : nir_after_instr(instr);
}

static bool
hk_alu_src_is_scalar_def(const nir_alu_src *src, const nir_def *def)
{
   return src->src.ssa == def && src->swizzle[0] == 0;
}

static bool
hk_is_usub_sat_const(const nir_alu_instr *alu, const nir_def *bound,
                     uint32_t k)
{
   return alu->op == nir_op_usub_sat && alu->def.bit_size == 32 &&
          alu->def.num_components == 1 &&
          hk_alu_src_is_scalar_def(&alu->src[0], bound) &&
          nir_src_is_const(alu->src[1].src) &&
          nir_alu_src_as_uint(alu->src[1]) == k;
}

static bool
hk_bounds_data_is_constant_load(const nir_alu_instr *bounds)
{
   nir_scalar data = nir_scalar_resolved(bounds->src[0].src.ssa,
                                         bounds->src[0].swizzle[0]);
   nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(data.def);
   return load && (load->intrinsic == nir_intrinsic_load_global_constant ||
                   load->intrinsic == nir_intrinsic_load_constant_agx);
}

static bool
hk_rem_sub_all_uses_const_bounds_ge(nir_alu_instr *sub, uint32_t min_c)
{
   if (list_is_empty(&sub->def.uses))
      return false;
   nir_foreach_use_including_if(src, &sub->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *use = nir_src_use_instr(src);
      if (use->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(use);
      if (alu->op != nir_op_bounds_agx || alu->def.bit_size != 32 ||
          alu->def.num_components != 1 || src != &alu->src[2].src ||
          alu->src[2].swizzle[0] != 0 || !nir_src_is_const(alu->src[1].src) ||
          nir_alu_src_as_uint(alu->src[1]) < min_c)
         return false;
   }
   return true;
}

/* When dynamic 32-bit loads of a descriptor compute limit = usub_sat(bound, 3),
 * sibling constant-offset SSBO checks bounds_agx(d, end, bound) (end >= 4) and
 * merged-word remainders usub_sat(bound, x) -> bounds_agx(w, c, rem) (c >= 4)
 * can switch to limit via exact identities:
 *
 *   end <= bound              <=>  (end - 4) < usub_sat(bound, 3)
 *   c <= usub_sat(bound, x)   <=>  (c - 3) <= usub_sat(usub_sat(bound, 3), x)
 *
 * Rewriting them whenever doing so leaves no other main-program use of bound
 * avoids exporting both bound and limit from the preamble. Constant-buffer
 * reads (load_global_constant) keep bounds_agx(..., bound) so preamble uniform
 * DMA and word-bounds passes still see their original form. */
bool
hk_nir_share_bound_limits(nir_shader *nir)
{
   bool any = false;
   void *mem_ctx = ralloc_context(NULL);

   nir_foreach_function_impl(impl, nir) {
      struct set *seen = _mesa_pointer_set_create(mem_ctx);
      struct util_dynarray bounds;
      util_dynarray_init(&bounds, mem_ctx);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_usub_sat || alu->def.bit_size != 32 ||
                alu->def.num_components != 1 ||
                !nir_src_is_const(alu->src[1].src) ||
                nir_alu_src_as_uint(alu->src[1]) != 3u)
               continue;
            nir_def *bound = alu->src[0].src.ssa;
            if (bound->bit_size != 32 || bound->num_components != 1 ||
                alu->src[0].swizzle[0] != 0 ||
                nir_def_instr(bound)->type == nir_instr_type_load_const)
               continue;
            bool found = false;
            _mesa_set_search_or_add(seen, bound, &found);
            if (!found)
               util_dynarray_append(&bounds, bound);
         }
      }

      bool progress = false;
      struct util_dynarray limits, const_checks, rem_subs;
      util_dynarray_init(&limits, mem_ctx);
      util_dynarray_init(&const_checks, mem_ctx);
      util_dynarray_init(&rem_subs, mem_ctx);

      util_dynarray_foreach(&bounds, nir_def *, bp) {
         nir_def *bound = *bp;
         util_dynarray_clear(&limits);
         util_dynarray_clear(&const_checks);
         util_dynarray_clear(&rem_subs);
         bool can_kill_in_main = true;

         nir_foreach_use_including_if(src, bound) {
            if (nir_src_is_if(src)) {
               can_kill_in_main = false;
               break;
            }
            nir_instr *use = nir_src_use_instr(src);
            if (use->type != nir_instr_type_alu) {
               can_kill_in_main = false;
               break;
            }
            nir_alu_instr *alu = nir_instr_as_alu(use);
            if (src == &alu->src[0].src && hk_is_usub_sat_const(alu, bound, 3u)) {
               util_dynarray_append(&limits, alu);
            } else if (alu->op == nir_op_bounds_agx && alu->def.bit_size == 32 &&
                       alu->def.num_components == 1 &&
                       src == &alu->src[2].src && alu->src[2].swizzle[0] == 0 &&
                       nir_src_is_const(alu->src[1].src)) {
               if (hk_bounds_data_is_constant_load(alu)) {
                  /* Stays in preamble where bound already lives. */
               } else if (nir_alu_src_as_uint(alu->src[1]) >= 4u) {
                  util_dynarray_append(&const_checks, alu);
               } else {
                  can_kill_in_main = false;
                  break;
               }
            } else if (alu->op == nir_op_usub_sat && alu->def.bit_size == 32 &&
                       alu->def.num_components == 1 &&
                       src == &alu->src[0].src && alu->src[0].swizzle[0] == 0 &&
                       hk_rem_sub_all_uses_const_bounds_ge(alu, 4u)) {
               util_dynarray_append(&rem_subs, alu);
            } else {
               can_kill_in_main = false;
               break;
            }
         }

         if (!can_kill_in_main ||
             util_dynarray_num_elements(&limits, nir_alu_instr *) == 0 ||
             (util_dynarray_num_elements(&const_checks, nir_alu_instr *) == 0 &&
              util_dynarray_num_elements(&rem_subs, nir_alu_instr *) == 0))
            continue;

         nir_builder b = nir_builder_at(hk_after_def(bound));
         nir_def *limit = nir_usub_sat(&b, bound, nir_imm_int(&b, 3u));

         util_dynarray_foreach(&limits, nir_alu_instr *, lp)
            nir_def_replace(&(*lp)->def, limit);

         util_dynarray_foreach(&const_checks, nir_alu_instr *, cp) {
            nir_alu_instr *chk = *cp;
            uint32_t new_off = nir_alu_src_as_uint(chk->src[1]) - 4u;
            chk->op = nir_op_bounds_lt_agx;
            b.cursor = nir_before_instr(&chk->instr);
            nir_src_rewrite(&chk->src[1].src, nir_imm_int(&b, new_off));
            chk->src[1].swizzle[0] = 0;
            nir_src_rewrite(&chk->src[2].src, limit);
            chk->src[2].swizzle[0] = 0;
         }

         util_dynarray_foreach(&rem_subs, nir_alu_instr *, sp) {
            nir_alu_instr *sub = *sp;
            nir_src_rewrite(&sub->src[0].src, limit);
            sub->src[0].swizzle[0] = 0;
            nir_foreach_use_safe(usrc, &sub->def) {
               nir_alu_instr *chk = nir_instr_as_alu(nir_src_use_instr(usrc));
               uint32_t new_c = nir_alu_src_as_uint(chk->src[1]) - 3u;
               b.cursor = nir_before_instr(&chk->instr);
               nir_src_rewrite(&chk->src[1].src, nir_imm_int(&b, new_c));
               chk->src[1].swizzle[0] = 0;
            }
         }

         progress = true;
      }

      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   ralloc_free(mem_ctx);
   return any;
}

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct hk_sampler *
lookup_ycbcr_sampler(const void *_state, uint32_t set, uint32_t binding,
                     uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct hk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->array_size - 1);

   const struct hk_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion ? sampler : NULL;
}

static const struct hk_sampler *
tex_ycbcr_sampler(nir_tex_instr *tex, const void *state)
{
   int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (handle < 0)
      return NULL;
   nir_deref_instr *deref = nir_src_as_deref(tex->src[handle].src);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   unsigned index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return NULL;
      index = nir_src_as_uint(deref->arr.index);
   }
   return lookup_ycbcr_sampler(state, var->data.descriptor_set,
                               var->data.binding, index);
}

/* The LOD bias of a sample's immutable sampler, for
 * hk_lower_g17p_sampler_bias(): the value hk_CreateSampler() stored in the
 * sampler descriptor, and its filters, all of which
 * hk_descriptor_set_layout_hash() keys the shader cache on. A dynamically
 * indexed, non-immutable or YCbCr sampler is not known. */
static bool
hk_immutable_sampler_bias(const nir_tex_instr *tex, const void *_state,
                          struct hk_known_sampler_bias *out)
{
   const struct lower_ycbcr_state *state = _state;
   const int src = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (src < 0)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(tex->src[src].src);
   if (!deref)
      return false;
   unsigned index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false;
      index = nir_src_as_uint(deref->arr.index);
      deref = nir_deref_instr_parent(deref);
   }
   if (!deref || deref->deref_type != nir_deref_type_var)
      return false;

   const nir_variable *var = deref->var;
   const uint32_t set = var->data.descriptor_set;
   if (set >= state->set_layout_count || state->set_layouts[set] == NULL)
      return false;

   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(state->set_layouts[set]);
   if (var->data.binding >= set_layout->binding_count)
      return false;

   const struct hk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[var->data.binding];
   if (bind_layout->immutable_samplers == NULL ||
       index >= bind_layout->array_size ||
       bind_layout->immutable_samplers[index] == NULL)
      return false;

   const struct hk_sampler *sampler = bind_layout->immutable_samplers[index];
   if (sampler->vk.ycbcr_conversion != NULL)
      return false;

   *out = (struct hk_known_sampler_bias){
      .bias = sampler->mip_lod_bias,
      .nearest_mip_adjustment_only = sampler->d3d_nearest_mip_noop_at_zero,
   };
   return true;
}

static const struct hk_sampler *
lookup_packed_ycbcr_sampler(nir_tex_instr *tex, const void *state)
{
   const struct hk_sampler *sampler = tex_ycbcr_sampler(tex, state);
   return sampler && hk_packed_ycbcr_bits(sampler->ycbcr.format) ? sampler : NULL;
}

/* A null converted image occupies just the first descriptor-buffer record.
 * Test the first plane before lowering the sample into its plane accesses
 * and color conversion. The conversion itself can map zero to nonzero.
 */
static bool
guard_null_ycbcr_sample(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (nir_tex_instr_is_query(tex) || !tex_ycbcr_sampler(tex, data))
      return false;

   const struct lower_ycbcr_state *state = data;
   int src = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   nir_variable *var =
      nir_deref_instr_get_variable(nir_src_as_deref(tex->src[src].src));
   if (!(state->set_layouts[var->data.descriptor_set]->flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels,
                                             1, nir_type_int32, false, true);
   nir_def *zero = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
   nir_if *valid = nir_push_if(b, nir_ine_imm(b, levels, 0));
   valid->control = nir_selection_control_dont_flatten;
   nir_instr *sample = nir_instr_clone(b->shader, &tex->instr);
   nir_builder_instr_insert(b, sample);
   nir_pop_if(b, valid);
   nir_def_replace(&tex->def, nir_if_phi(b, &nir_instr_as_tex(sample)->def, zero));
   return true;
}

/* API size queries return luma pixels. Run before adding private word queries. */
static bool
lower_packed_ycbcr_size(nir_builder *b, nir_tex_instr *tex, void *state)
{
   if (tex->op != nir_texop_txs || !lookup_packed_ycbcr_sampler(tex, state))
      return false;
   b->cursor = nir_after_instr(&tex->instr);
   nir_def *size = nir_vector_insert_imm(b, &tex->def,
      nir_imul_imm(b, nir_channel(b, &tex->def, 0), 2), 0);
   nir_def_rewrite_uses_after(&tex->def, size);
   return true;
}

static nir_def *
packed_ycbcr_word(nir_builder *b, nir_tex_instr *orig, nir_def *x,
                  nir_def *y, nir_def *layer, nir_def *word_size)
{
   x = nir_imin(b, nir_imax(b, x, nir_imm_int(b, 0)),
                  nir_iadd_imm(b, nir_channel(b, word_size, 0), -1));
   nir_def *coord = layer ? nir_vec3(b, x, y, layer) : nir_vec2(b, x, y);
   nir_tex_instr *fetch = nir_tex_instr_create(b->shader, 3);
   fetch->op = nir_texop_txf;
   fetch->sampler_dim = GLSL_SAMPLER_DIM_2D;
   fetch->is_array = orig->is_array;
   fetch->dest_type = nir_type_float32;
   fetch->coord_components = coord->num_components;
   fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref,
      orig->src[nir_tex_instr_src_index(orig, nir_tex_src_texture_deref)].src.ssa);
   fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   fetch->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&fetch->instr, &fetch->def, 4, 32);
   nir_builder_instr_insert(b, &fetch->instr);
   return &fetch->def;
}

/* Reconstruct chroma at one luma centre. The outer explicit pass filters these
 * reconstructed samples, including separately chosen luma/chroma filters. */
static bool
lower_packed_ycbcr_center(nir_builder *b, nir_tex_instr *tex, void *state)
{
   if (tex->op != nir_texop_txl)
      return false;
   const struct hk_sampler *sampler = lookup_packed_ycbcr_sampler(tex, state);
   if (!sampler)
      return false;
   const struct vk_ycbcr_conversion_state *conversion = &sampler->ycbcr;
   unsigned bits = hk_packed_ycbcr_bits(conversion->format);
   bool first = hk_packed_ycbcr_luma_first(conversion->format);
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *word_size = nir_get_texture_size(b, tex);
   nir_def *size = nir_vec2(b, nir_imul_imm(b, nir_channel(b, word_size, 0), 2),
                             nir_channel(b, word_size, 1));
   nir_def *coord = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
   nir_def *ij = nir_f2i32(b, nir_ffloor(b,
      nir_fmul(b, nir_channels(b, coord, 3), nir_i2f32(b, size))));
   ij = nir_imin(b, nir_imax(b, ij, nir_imm_int(b, 0)), nir_iadd_imm(b, size, -1));
   nir_def *i = nir_channel(b, ij, 0), *j = nir_channel(b, ij, 1);
   nir_def *layer = NULL;
   if (tex->is_array) {
      layer = nir_f2i32(b, nir_fround_even(b, nir_channel(b, coord, 2)));
      layer = nir_imin(b, nir_imax(b, layer, nir_imm_int(b, 0)),
                         nir_iadd_imm(b, nir_channel(b, word_size, 2), -1));
   }
   nir_def *word_x = nir_ishr_imm(b, i, 1);
   nir_def *word = packed_ycbcr_word(b, tex, word_x, j, layer, word_size);
   nir_def *y = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, i, 1), 0),
      nir_channel(b, word, first ? 2 : 3), nir_channel(b, word, first ? 0 : 1));
   nir_def *chroma = word;
   if (conversion->chroma_filter == VK_FILTER_LINEAR) {
      nir_def *x = nir_fmul_imm(b, nir_i2f32(b, i), 0.5);
      if (conversion->chroma_offsets[0] == VK_CHROMA_LOCATION_MIDPOINT)
         x = nir_fadd_imm(b, x, -0.25);
      nir_def *base = nir_f2i32(b, nir_ffloor(b, x));
      nir_def *a = packed_ycbcr_word(b, tex, base, j, layer, word_size);
      nir_def *z = packed_ycbcr_word(b, tex, nir_iadd_imm(b, base, 1), j, layer, word_size);
      chroma = nir_flrp(b, a, z, nir_ffract(b, x));
      b->shader->info.flrp_lowered = false;
   }
   const float scale = bits == 8 ? 1.0f :
      65535.0f / (((1u << bits) - 1u) << (16 - bits));
   nir_def *raw[4] = {
      nir_fmul_imm(b, nir_channel(b, chroma, first ? 3 : 2), scale),
      nir_fmul_imm(b, y, scale),
      nir_fmul_imm(b, nir_channel(b, chroma, first ? 1 : 0), scale),
      nir_imm_float(b, 1),
   };
   nir_def *mapped[4];
   for (unsigned c = 0; c < 4; ++c) {
      VkComponentSwizzle sw = conversion->mapping[c];
      mapped[c] = sw == VK_COMPONENT_SWIZZLE_ZERO ? nir_imm_float(b, 0) :
                  sw == VK_COMPONENT_SWIZZLE_ONE ? nir_imm_float(b, 1) :
                  raw[sw == VK_COMPONENT_SWIZZLE_IDENTITY ? c : sw - VK_COMPONENT_SWIZZLE_R];
   }
   nir_def *result = nir_vec(b, mapped, 4);
   uint32_t bpcs[4] = {bits, bits, bits, bits};
   if (conversion->ycbcr_model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY)
      result = nir_convert_ycbcr_to_rgb(b, conversion->ycbcr_model,
                                      conversion->ycbcr_range, result, bpcs);
   nir_def_replace(&tex->def, result);
   return true;
}

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *state, uint32_t set, uint32_t binding,
                        uint32_t array_index)
{
   const struct hk_sampler *sampler =
      lookup_ycbcr_sampler(state, set, binding, array_index);
   /* Packed images were reconstructed by the native word-sampling pass. */
   return sampler && !hk_packed_ycbcr_bits(sampler->ycbcr.format) ? &sampler->ycbcr : NULL;
}

/* Reconstruct at full-resolution luma texel centres, then filter the converted
 * values. The common YCbCr pass lowers each centre sample into plane accesses
 * and colour conversion. YCbCr samplers use clamp-to-edge and a single mip. */
static bool
lower_ycbcr_explicit(nir_builder *b, nir_tex_instr *tex, void *state)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
      break;
   default:
      return false;
   }
   const int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (handle < 0)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(tex->src[handle].src);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   unsigned index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false;
      index = nir_src_as_uint(deref->arr.index);
   }
   const struct hk_sampler *sampler = lookup_ycbcr_sampler(
      state, var->data.descriptor_set, var->data.binding, index);
   if (!sampler || !sampler->ycbcr.force_explicit_reconstruction)
      return false;

   assert(tex->sampler_dim == GLSL_SAMPLER_DIM_2D);
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *size =
      nir_u2f32(b, nir_channels(b, nir_get_texture_size(b, tex), 3));
   if (hk_packed_ycbcr_bits(sampler->ycbcr.format))
      size = nir_fmul(b, size, nir_imm_vec2(b, 2, 1));
   nir_def *coord =
      tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
   nir_def *uv = nir_fmul(b, nir_channels(b, coord, 3), size);
   int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (offset >= 0)
      uv = nir_fadd(b, uv, nir_i2f32(b, tex->src[offset].src.ssa));

   nir_def *linear;
   if (sampler->min_filter == sampler->mag_filter) {
      linear = nir_imm_bool(b, sampler->min_filter == VK_FILTER_LINEAR);
   } else {
      nir_def *lod;
      if (tex->op == nir_texop_txl) {
         lod = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_lod)].src.ssa;
         lod = nir_fadd_imm(b, lod, sampler->mip_lod_bias);
      } else if (tex->op == nir_texop_txd) {
         nir_def *dx = nir_fmul(
            b, size,
            tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa);
         nir_def *dy = nir_fmul(
            b, size,
            tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa);
         nir_def *log2_rho =
            nir_flog2(b, nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy)));
         lod = nir_ffma(b, log2_rho,
                        nir_imm_floatN_t(b, 0.5, log2_rho->bit_size),
                        nir_imm_floatN_t(b, sampler->mip_lod_bias,
                                         log2_rho->bit_size));
      } else {
         lod = nir_get_texture_lod(b, tex);
         if (tex->op == nir_texop_txb)
            lod = nir_fadd(
               b, lod,
               tex->src[nir_tex_instr_src_index(tex, nir_tex_src_bias)].src.ssa);
      }
      linear =
         nir_bcsel(b, nir_fle_imm(b, lod, 0.0),
                   nir_imm_bool(b, sampler->mag_filter == VK_FILTER_LINEAR),
                   nir_imm_bool(b, sampler->min_filter == VK_FILTER_LINEAR));
   }

   nir_def *pos = nir_bcsel(b, linear, nir_fadd_imm(b, uv, -0.5), uv);
   nir_def *base = nir_ffloor(b, pos);
   nir_def *weight =
      nir_bcsel(b, linear, nir_ffract(b, pos), nir_imm_vec2(b, 0, 0));
   nir_def *taps[4];
   for (unsigned tap = 0; tap < 4; ++tap) {
      nir_def *xy = nir_fadd(b, base, nir_imm_vec2(b, tap & 1, tap >> 1));
      xy = nir_fmin(b, nir_fmax(b, xy, nir_imm_float(b, 0)),
                    nir_fadd_imm(b, size, -1));
      xy = nir_fdiv(b, nir_fadd_imm(b, xy, 0.5), size);
      nir_def *center = tex->is_array ? nir_vec3(b, nir_channel(b, xy, 0),
                                                 nir_channel(b, xy, 1),
                                                 nir_channel(b, coord, 2))
                                      : xy;
      nir_def *lod_zero = nir_imm_float(b, 0);
      nir_tex_instr *sample =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      /* Register cloned source uses before removing or rewriting them. */
      nir_builder_instr_insert(b, &sample->instr);
      for (int s = sample->num_srcs - 1; s >= 0; --s) {
         switch (sample->src[s].src_type) {
         case nir_tex_src_lod:
         case nir_tex_src_bias:
         case nir_tex_src_ddx:
         case nir_tex_src_ddy:
         case nir_tex_src_offset:
            nir_tex_instr_remove_src(sample, s);
            break;
         case nir_tex_src_coord:
            nir_src_rewrite(&sample->src[s].src, center);
            break;
         default:
            break;
         }
      }
      sample->op = nir_texop_txl;
      nir_tex_instr_add_src(sample, nir_tex_src_lod, lod_zero);
      taps[tap] = &sample->def;
   }
   nir_def *x = nir_channel(b, weight, 0), *y = nir_channel(b, weight, 1);
   /* Frontend preprocessing may already have lowered the original flrps. */
   b->shader->info.flrp_lowered = false;
   nir_def *result = nir_flrp(b, nir_flrp(b, taps[0], taps[1], x),
                              nir_flrp(b, taps[2], taps[3], x), y);
   nir_def_replace(&tex->def, result);
   return true;
}

/* Look up the conversion of a plane access produced by the common pass. */
static const struct vk_ycbcr_conversion_state *
plane_tex_conversion(nir_tex_instr *tex, const void *state, unsigned *plane)
{
   const int plane_src = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const int deref_src = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (plane_src < 0 || deref_src < 0 || !nir_src_is_const(tex->src[plane_src].src))
      return NULL;

   nir_deref_instr *deref = nir_src_as_deref(tex->src[deref_src].src);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   unsigned array_index = 0;
   if (deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type != nir_deref_type_array ||
          !nir_src_is_const(deref->arr.index))
         return NULL;
      array_index = nir_src_as_uint(deref->arr.index);
   }
   *plane = nir_src_as_uint(tex->src[plane_src].src);
   return lookup_ycbcr_conversion(state, var->data.descriptor_set,
                                  var->data.binding, array_index);
}

/* The texture unit filters 16-bit UNORM planes at 16-bit precision: a
 * linear blend of two texels rounds to a whole code, half a code away from
 * the exact result. Chroma reconstruction must keep the format's precision
 * (the conversion tests bound it to a 2^-16 step), so blend 16-bit chroma
 * planes in the shader from nearest fetches. Multi-planar images have one
 * mip level and YCbCr samplers clamp to edge, so the blend of the four
 * clamped neighbours at the sample position is the linear filter result. */
static bool
lower_ycbcr_chroma_blend(nir_builder *b, nir_tex_instr *tex, void *state)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
      break;
   default:
      return false;
   }
   const int coord_src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_src < 0 || tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
      return false;

   unsigned plane;
   const struct vk_ycbcr_conversion_state *conversion =
      plane_tex_conversion(tex, state, &plane);
   if (!conversion || conversion->chroma_filter != VK_FILTER_LINEAR)
      return false;
   const struct vk_format_ycbcr_info *info =
      vk_format_get_ycbcr_info(conversion->format);
   assert(info && plane < info->n_planes);
   if (!info->planes[plane].has_chroma)
      return false;
   switch (info->planes[plane].format) {
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16G16_UNORM:
      break;
   default:
      return false;
   }

   const int deref_src = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   nir_def *texture = tex->src[deref_src].src.ssa;
   b->cursor = nir_before_instr(&tex->instr);

   nir_tex_instr *txs = nir_tex_instr_create(b->shader, 2);
   txs->op = nir_texop_txs;
   txs->sampler_dim = tex->sampler_dim;
   txs->is_array = tex->is_array;
   txs->dest_type = nir_type_int32;
   txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, texture);
   txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_plane, nir_imm_int(b, plane));
   nir_def_init(&txs->instr, &txs->def, nir_tex_instr_dest_size(txs), 32);
   nir_builder_instr_insert(b, &txs->instr);
   nir_def *size = nir_channels(b, &txs->def, 3);

   /* The texture unit converts the coordinate to fixed point with
    * subTexelPrecisionBits fractional bits before filtering. Do the same, so
    * a sample that lies on a texel centre or boundary in that precision gets
    * the exact weight rather than a rounding residue of the float scaling. */
   nir_def *coord = tex->src[coord_src].src.ssa;
   nir_def *pos = nir_fadd_imm(
      b, nir_fmul(b, nir_channels(b, coord, 3), nir_i2f32(b, size)), -0.5);
   pos = nir_fmul_imm(b, nir_fround_even(b, nir_fmul_imm(b, pos, 256.0)),
                      1.0 / 256.0);
   nir_def *base = nir_ffloor(b, pos);
   nir_def *weight = nir_fsub(b, pos, base);
   nir_def *ibase = nir_f2i32(b, base);
   const int offset_src = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (offset_src >= 0)
      ibase = nir_iadd(b, ibase, nir_channels(b, tex->src[offset_src].src.ssa, 3));

   nir_def *layer = NULL;
   if (tex->is_array) {
      layer = nir_f2i32(b, nir_fround_even(b, nir_channel(b, coord, 2)));
      layer = nir_imin(b, nir_imax(b, layer, nir_imm_int(b, 0)),
                       nir_iadd_imm(b, nir_channel(b, &txs->def, 2), -1));
   }

   nir_def *taps[4];
   for (unsigned tap = 0; tap < 4; ++tap) {
      nir_def *xy = nir_iadd(b, ibase, nir_imm_ivec2(b, tap & 1, tap >> 1));
      xy = nir_imin(b, nir_imax(b, xy, nir_imm_int(b, 0)),
                    nir_iadd_imm(b, size, -1));
      nir_def *texel = layer ? nir_vec3(b, nir_channel(b, xy, 0),
                                        nir_channel(b, xy, 1), layer)
                             : xy;
      nir_tex_instr *fetch = nir_tex_instr_create(b->shader, 4);
      fetch->op = nir_texop_txf;
      fetch->sampler_dim = tex->sampler_dim;
      fetch->is_array = tex->is_array;
      fetch->dest_type = tex->dest_type;
      fetch->coord_components = texel->num_components;
      fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, texture);
      fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, texel);
      fetch->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
      fetch->src[3] = nir_tex_src_for_ssa(nir_tex_src_plane, nir_imm_int(b, plane));
      nir_def_init(&fetch->instr, &fetch->def, tex->def.num_components,
                   tex->def.bit_size);
      nir_builder_instr_insert(b, &fetch->instr);
      taps[tap] = &fetch->def;
   }

   nir_def *x = nir_channel(b, weight, 0), *y = nir_channel(b, weight, 1);
   if (tex->def.bit_size != 32) {
      x = nir_f2fN(b, x, tex->def.bit_size);
      y = nir_f2fN(b, y, tex->def.bit_size);
   }
   b->shader->info.flrp_lowered = false;
   nir_def *result = nir_flrp(b, nir_flrp(b, taps[0], taps[1], x),
                              nir_flrp(b, taps[2], taps[3], x), y);
   nir_def_replace(&tex->def, result);
   return true;
}

/* hk_format_to_pipe_format samples X6R10/X4R12 planes through R16_UNORM.
 * Restore their logical UNORM range before range expansion and YCbCr matrix
 * conversion. The correction commutes with filtering; absent channels and
 * alpha must retain their descriptor defaults. */
static bool
lower_ycbcr_plane_range(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const int plane_src = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const int deref_src = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (plane_src < 0 || deref_src < 0 || tex->op == nir_texop_txs ||
       tex->op == nir_texop_query_levels || tex->op == nir_texop_lod)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(tex->src[deref_src].src);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   unsigned array_index = 0;
   if (deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type != nir_deref_type_array ||
          !nir_src_is_const(deref->arr.index))
         return false;
      array_index = nir_src_as_uint(deref->arr.index);
   }

   const struct vk_ycbcr_conversion_state *conversion =
      lookup_ycbcr_conversion(data, var->data.descriptor_set,
                              var->data.binding, array_index);
   if (!conversion)
      return false;

   const struct vk_format_ycbcr_info *info =
      vk_format_get_ycbcr_info(conversion->format);
   const unsigned plane = nir_src_as_uint(tex->src[plane_src].src);
   if (!info || plane >= info->n_planes)
      return false;

   const VkFormat format = info->planes[plane].format;
   unsigned bits;
   switch (format) {
   case VK_FORMAT_R10X6_UNORM_PACK16:
   case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
      bits = 10;
      break;
   case VK_FORMAT_R12X4_UNORM_PACK16:
   case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
      bits = 12;
      break;
   default:
      return false;
   }

   /* hk_format_to_pipe_format samples these MSB-aligned channels as UNORM16.
    * Normalize by the actual channel maximum before YCbCr range/model math.
    * This is linear, so it also commutes with the chroma filtering above. */
   const float scale = 65535.0f / (BITFIELD_MASK(bits) << (16 - bits));
   const unsigned comps =
      util_format_get_nr_components(hk_format_to_pipe_format(format));
   b->cursor = nir_after_instr(&tex->instr);
   nir_def *channels[4];
   for (unsigned c = 0; c < tex->def.num_components; ++c) {
      channels[c] = nir_channel(b, &tex->def, c);
      if (c < comps)
         channels[c] = nir_fmul_imm(b, channels[c], scale);
   }
   nir_def_rewrite_uses_after(&tex->def,
                             nir_vec(b, channels, tex->def.num_components));
   return true;
}

static unsigned
glsl_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/*
 * This is the world's worst multiview implementation. We simply duplicate each
 * draw on the CPU side, changing a uniform in between, and then plumb the view
 * index into the layer ID here. Whatever, it works.
 *
 * The "proper" implementation on AGX would use vertex amplification, but a
 * MacBook is not a VR headset.
 *
 * This must run on the last pre-rasterization stage, since that is the stage
 * whose layer output the rasterizer consumes: see hk_lower_multiview_stage().
 */
/* A multiview fragment shader's gl_Layer is the view index, as
 * hk_lower_multiview() makes the last pre-rasterization stage write it. Read
 * it from the root, like gl_ViewIndex: a G17P mesh shader carries no
 * per-primitive layer for it (hk_lower_multiview()). */
static bool
hk_lower_multiview_fs_layer(nir_builder *b, nir_intrinsic_instr *intr,
                            UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_layer_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_u2uN(b, nir_load_view_index(b),
                                        intr->def.bit_size));
   return true;
}

static void
hk_lower_multiview(nir_shader *nir, bool mesh_vertex_layer)
{
   /* If there's an existing layer ID write, ignore it. This avoids validation
    * splat with vk_meta.
    */
   nir_variable *existing = nir_find_variable_with_location(
      nir, nir_var_shader_out, VARYING_SLOT_LAYER);

   if (existing) {
      existing->data.mode = nir_var_shader_temp;
      existing->data.location = 0;
      nir_fixup_deref_modes(nir);
   }

   /* Now write the view index as the layer.
    *
    * A geometry shader's EmitVertex snapshots the output variables, so the
    * store has to precede them; the view index is a per-draw root constant,
    * so hoisting it to the top of main is correct. Every other stage writes
    * its outputs once, and on G17P the store must stay with them: a store
    * separated from the terminal writeout bundle leaves
    * agx3_g17p_vertex_output_count() with a partial bundle, and the packer
    * then refuses the stranded UVS slot (agx3_pack_binary.c, "User-output
    * graphs outside the qualified scalar shapes").
    */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir->info.stage == MESA_SHADER_GEOMETRY
                                     ? nir_before_impl(impl)
                                     : nir_after_impl(impl));

   if (nir->info.stage == MESA_SHADER_MESH && mesh_vertex_layer &&
       !nir_find_variable_with_location(nir, nir_var_shader_out,
                                        VARYING_SLOT_VIEWPORT)) {
      /* The view is the same for the whole workgroup, so on G17P and M5 it
       * goes to every vertex's layer word (agx_nir_lower_gen1_mesh and
       * agx_nir_lower_m5_mesh, vertex_layer): a per-primitive layer would
       * give each primitive private vertices (and on G17P a primitive
       * record), which large meshes do not fit. Stored first, before any
       * early return: a vertex word nothing writes is undefined. */
      const unsigned verts = nir->info.mesh.max_vertices_out;
      const unsigned threads = nir->info.workgroup_size[0] *
                               nir->info.workgroup_size[1] *
                               nir->info.workgroup_size[2];
      b.cursor = nir_before_impl(impl);
      nir_variable *layer = nir_variable_create(
         nir, nir_var_shader_out, glsl_array_type(glsl_uint_type(), verts, 0),
         "view_layer");
      layer->data.location = VARYING_SLOT_LAYER;
      nir_def *view = nir_load_view_index(&b);
      nir_def *lane = nir_load_local_invocation_index(&b);
      for (unsigned first = 0; first < verts; first += threads) {
         nir_def *vertex = nir_iadd_imm(&b, lane, first);
         nir_push_if(&b, nir_ult_imm(&b, vertex, verts));
         nir_store_deref(&b, nir_build_deref_array(&b,
                            nir_build_deref_var(&b, layer), vertex), view, 1);
         nir_pop_if(&b, NULL);
      }
      nir->info.outputs_written |= VARYING_BIT_LAYER;
      return;
   }

   if (nir->info.stage == MESA_SHADER_MESH) {
      /* Every primitive the workgroup may output goes to the view's layer. */
      const unsigned prims = nir->info.mesh.max_primitives_out;
      const unsigned threads = nir->info.workgroup_size[0] *
                               nir->info.workgroup_size[1] *
                               nir->info.workgroup_size[2];
      nir_variable *layer = nir_variable_create(
         nir, nir_var_shader_out, glsl_array_type(glsl_uint_type(), prims, 0),
         "view_layer");
      layer->data.location = VARYING_SLOT_LAYER;
      layer->data.per_primitive = true;
      nir_def *view = nir_load_view_index(&b);
      nir_def *lane = nir_load_local_invocation_index(&b);
      for (unsigned first = 0; first < prims; first += threads) {
         nir_def *prim = nir_iadd_imm(&b, lane, first);
         nir_push_if(&b, nir_ult_imm(&b, prim, prims));
         nir_store_deref(&b, nir_build_deref_array(&b,
                            nir_build_deref_var(&b, layer), prim), view, 1);
         nir_pop_if(&b, NULL);
      }
      nir->info.outputs_written |= VARYING_BIT_LAYER;
      nir->info.per_primitive_outputs |= VARYING_BIT_LAYER;
      return;
   }

   nir_variable *layer =
      nir_variable_create(nir, nir_var_shader_out, glsl_uint_type(), NULL);

   layer->data.location = VARYING_SLOT_LAYER;

   nir_store_var(&b, layer, nir_load_view_index(&b), nir_component_mask(1));
   b.shader->info.outputs_written |= VARYING_BIT_LAYER;
}

static nir_def *
query_custom_border(nir_builder *b, nir_tex_instr *tex)
{
   nir_def *border = nir_build_texture_query(
      b, tex, nir_texop_custom_border_color_agx, 4, tex->dest_type, false, false);
   if (tex->op == nir_texop_tg4)
      nir_instr_as_tex(nir_def_instr(border))->backend_flags |=
         AGX_TEXTURE_FLAG_BORDER_UNFILTERED;
   return border;
}

static nir_def *
has_custom_border(nir_builder *b, nir_tex_instr *tex)
{
   return nir_build_texture_query(b, tex, nir_texop_has_custom_border_color_agx,
                                  1, nir_type_bool1, false, false);
}

static nir_deref_instr *
hk_tex_sampler_deref(const nir_tex_instr *tex)
{
   int src = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (src < 0)
      src = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (src < 0)
      return NULL;
   return nir_src_as_deref(tex->src[src].src);
}

bool
hk_sampler_deref_known_no_custom_border(
   const nir_deref_instr *deref,
   const struct hk_descriptor_set_layout *const *hk_layouts,
   struct vk_descriptor_set_layout *const *vk_layouts,
   uint32_t set_layout_count)
{
   if (!deref || (!hk_layouts && !vk_layouts))
      return false;

   bool known_index = true;
   uint64_t index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (nir_src_is_const(deref->arr.index))
         index = nir_src_as_uint(deref->arr.index);
      else
         known_index = false;
      deref = nir_deref_instr_parent(deref);
   }
   while (deref && deref->deref_type == nir_deref_type_array) {
      known_index = false;
      deref = nir_deref_instr_parent(deref);
   }
   if (!deref || deref->deref_type != nir_deref_type_var)
      return false;

   const nir_variable *var = deref->var;
   const uint32_t set = var->data.descriptor_set;
   if (set >= set_layout_count)
      return false;

   const struct hk_descriptor_set_layout *set_layout =
      hk_layouts ? hk_layouts[set]
                 : (vk_layouts[set]
                       ? vk_to_hk_descriptor_set_layout(vk_layouts[set])
                       : NULL);
   if (set_layout == NULL || var->data.binding >= set_layout->binding_count)
      return false;

   const struct hk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[var->data.binding];
   if (bind_layout->immutable_samplers == NULL || bind_layout->array_size == 0)
      return false;

   if (known_index) {
      if (index >= bind_layout->array_size ||
          bind_layout->immutable_samplers[index] == NULL)
         return false;
      return !bind_layout->immutable_samplers[index]->has_border;
   }

   for (uint32_t i = 0; i < bind_layout->array_size; ++i) {
      if (bind_layout->immutable_samplers[i] == NULL ||
          bind_layout->immutable_samplers[i]->has_border)
         return false;
   }
   return true;
}

static bool
hk_tex_known_no_custom_border(const nir_tex_instr *tex,
                              const struct lower_ycbcr_state *state)
{
   if (!state || !state->set_layouts)
      return false;

   return hk_sampler_deref_known_no_custom_border(
      hk_tex_sampler_deref(tex), NULL, state->set_layouts,
      state->set_layout_count);
}

#define HK_BORDER_COALESCE_MAX 8

static bool
hk_tex_needs_custom_border(const nir_tex_instr *tex,
                           const struct lower_ycbcr_state *layouts)
{
   if (!nir_tex_instr_need_sampler(tex) || nir_tex_instr_is_query(tex))
      return false;

   /* XXX: this is a really weird edge case, is this even well-defined?
    * Gen5/Gen10 shadow gathers are lowered in hk_nir_lower_descriptors() where
    * the sampler compare op and texture format type are directly accessible. */
   if (tex->is_shadow)
      return false;

   if (hk_tex_known_no_custom_border(tex, layouts))
      return false;

   return true;
}

static bool
hk_cf_list_has_border_tex_in_loop(const struct exec_list *cf_list,
                                  const struct lower_ycbcr_state *layouts,
                                  bool in_loop)
{
   foreach_list_typed(const nir_cf_node, cf, node, cf_list) {
      switch (cf->type) {
      case nir_cf_node_if: {
         const nir_if *nif = nir_cf_node_as_if(cf);
         if (hk_cf_list_has_border_tex_in_loop(&nif->then_list, layouts,
                                               in_loop) ||
             hk_cf_list_has_border_tex_in_loop(&nif->else_list, layouts,
                                               in_loop))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         const nir_loop *loop = nir_cf_node_as_loop(cf);
         if (hk_cf_list_has_border_tex_in_loop(&loop->body, layouts, true) ||
             (nir_loop_has_continue_construct(loop) &&
              hk_cf_list_has_border_tex_in_loop(&loop->continue_list, layouts,
                                                true)))
            return true;
         break;
      }
      case nir_cf_node_block: {
         if (!in_loop)
            break;
         const nir_block *block = nir_cf_node_as_block(cf);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                hk_tex_needs_custom_border(nir_instr_as_tex(instr), layouts))
               return true;
         }
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static bool
hk_nir_has_border_tex_in_loop(const nir_shader *nir,
                              const struct lower_ycbcr_state *layouts)
{
   nir_foreach_function_impl(impl, nir) {
      if (hk_cf_list_has_border_tex_in_loop(&impl->body, layouts, false))
         return true;
   }
   return false;
}

static uint32_t
hk_tex_plane(const nir_tex_instr *tex)
{
   int src = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   if (src < 0)
      return 0;
   if (!nir_src_is_const(tex->src[src].src))
      return UINT32_MAX;
   return nir_src_as_uint(tex->src[src].src);
}

static bool
hk_derefs_equal(const nir_deref_instr *a, const nir_deref_instr *b)
{
   while (a != b) {
      if (!a || !b || a->deref_type != b->deref_type)
         return false;

      switch (a->deref_type) {
      case nir_deref_type_var:
         return a->var == b->var;
      case nir_deref_type_array:
         if (nir_src_is_const(a->arr.index) && nir_src_is_const(b->arr.index)) {
            if (nir_src_as_uint(a->arr.index) != nir_src_as_uint(b->arr.index))
               return false;
         } else if (a->arr.index.ssa != b->arr.index.ssa) {
            return false;
         }
         break;
      case nir_deref_type_struct:
         if (a->strct.index != b->strct.index)
            return false;
         break;
      default:
         return false;
      }

      a = nir_deref_instr_parent(a);
      b = nir_deref_instr_parent(b);
   }
   return true;
}

static bool
hk_instr_blocks_border_group(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
   case nir_instr_type_tex:
      return false;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (!(nir_intrinsic_infos[intr->intrinsic].flags &
            NIR_INTRINSIC_CAN_ELIMINATE))
         return true;
      if (nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE)))
         return true;
      return false;
   }
   default:
      return true;
   }
}

struct hk_border_group_use_ctx {
   nir_tex_instr **group;
   unsigned count;
   bool uses_group;
};

static bool
hk_src_uses_border_group(nir_src *src, void *data)
{
   struct hk_border_group_use_ctx *ctx = data;
   for (unsigned i = 0; i < ctx->count; ++i) {
      if (src->ssa == &ctx->group[i]->def) {
         ctx->uses_group = true;
         return false;
      }
   }
   return true;
}

static bool
hk_instr_uses_border_group(nir_instr *instr, nir_tex_instr **group,
                           unsigned count)
{
   struct hk_border_group_use_ctx ctx = {
      .group = group,
      .count = count,
      .uses_group = false,
   };
   nir_foreach_src(instr, hk_src_uses_border_group, &ctx);
   return ctx.uses_group;
}

struct hk_has_custom_entry {
   const nir_deref_instr *sampler;
   uint32_t plane;
   nir_def *def;
};

static nir_def *
hk_find_dom_has_custom(const struct util_dynarray *dom_cache,
                       const nir_deref_instr *sampler, uint32_t plane)
{
   if (!sampler || plane == UINT32_MAX)
      return NULL;

   util_dynarray_foreach(dom_cache, struct hk_has_custom_entry, e) {
      if (e->plane == plane && hk_derefs_equal(e->sampler, sampler))
         return e->def;
   }
   return NULL;
}

static bool
hk_lower_custom_border_cf_list(nir_builder *b, struct exec_list *cf_list,
                               const struct lower_ycbcr_state *layouts,
                               struct util_dynarray *dom_cache)
{
   bool progress = false;

   foreach_list_typed_safe(nir_cf_node, cf, node, cf_list) {
      switch (cf->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(cf);
         const unsigned saved = dom_cache->size;
         progress |= hk_lower_custom_border_cf_list(b, &nif->then_list, layouts,
                                                    dom_cache);
         dom_cache->size = saved;
         progress |= hk_lower_custom_border_cf_list(b, &nif->else_list, layouts,
                                                    dom_cache);
         dom_cache->size = saved;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(cf);
         const unsigned saved = dom_cache->size;
         progress |= hk_lower_custom_border_cf_list(b, &loop->body, layouts,
                                                    dom_cache);
         dom_cache->size = saved;
         if (nir_loop_has_continue_construct(loop)) {
            progress |= hk_lower_custom_border_cf_list(
               b, &loop->continue_list, layouts, dom_cache);
            dom_cache->size = saved;
         }
         break;
      }
      case nir_cf_node_block: {
         nir_block *cur_block = nir_cf_node_as_block(cf);
         for (;;) {
            nir_tex_instr *first = NULL;
            nir_foreach_instr(instr, cur_block) {
               if (instr->type == nir_instr_type_tex &&
                   hk_tex_needs_custom_border(nir_instr_as_tex(instr),
                                              layouts)) {
                  first = nir_instr_as_tex(instr);
                  break;
               }
            }
            if (!first)
               break;

            nir_tex_instr *group[HK_BORDER_COALESCE_MAX];
            unsigned count = 0;
            group[count++] = first;

            const nir_deref_instr *first_samp = hk_tex_sampler_deref(first);
            const uint32_t first_plane = hk_tex_plane(first);
            const uint32_t first_bias =
               first->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS;

            if (first_samp && first_plane != UINT32_MAX) {
               for (nir_instr *next = nir_instr_next(&first->instr);
                    next && count < HK_BORDER_COALESCE_MAX;
                    next = nir_instr_next(next)) {
                  if (hk_instr_uses_border_group(next, group, count) ||
                      hk_instr_blocks_border_group(next))
                     break;
                  if (next->type == nir_instr_type_tex) {
                     nir_tex_instr *t = nir_instr_as_tex(next);
                     if (!hk_tex_needs_custom_border(t, layouts))
                        continue;
                     if (hk_tex_plane(t) == first_plane &&
                         (t->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS) ==
                            first_bias &&
                         hk_derefs_equal(first_samp, hk_tex_sampler_deref(t))) {
                        group[count++] = t;
                     } else {
                        break;
                     }
                  }
               }
            }

            nir_def *has_custom =
               hk_find_dom_has_custom(dom_cache, first_samp, first_plane);
            if (!has_custom) {
               b->cursor = nir_before_instr(&group[0]->instr);
               has_custom = has_custom_border(b, group[0]);
               if (first_samp && first_plane != UINT32_MAX) {
                  struct hk_has_custom_entry entry = {
                     .sampler = first_samp,
                     .plane = first_plane,
                     .def = has_custom,
                  };
                  util_dynarray_append(dom_cache, entry);
               }
            }

            nir_def *orig[HK_BORDER_COALESCE_MAX];
            for (unsigned i = 0; i < count; ++i) {
               b->cursor = nir_before_instr(&group[i]->instr);
               nir_instr *orig_instr =
                  nir_instr_clone(b->shader, &group[i]->instr);
               nir_builder_instr_insert(b, orig_instr);
               orig[i] = &nir_instr_as_tex(orig_instr)->def;
            }

            b->cursor = nir_after_instr(&group[count - 1]->instr);
            nir_if *nif = nir_push_if(b, has_custom);
            nir_def *replaced[HK_BORDER_COALESCE_MAX];
            for (unsigned i = 0; i < count; ++i) {
               nir_tex_instr *tex = group[i];
               /* Sample again, this time with clamp-to-0 instead of clamp-to-1 */
               nir_instr *clone_instr = nir_instr_clone(b->shader, &tex->instr);
               nir_builder_instr_insert(b, clone_instr);

               nir_tex_instr *tex_0 = nir_instr_as_tex(clone_instr);
               nir_def *clamp_to_0 = &tex_0->def;

               tex_0->backend_flags |= AGX_TEXTURE_FLAG_CLAMP_TO_0;

               /* Grab the border colour */
               nir_def *border = query_custom_border(b, tex_0);

               if (tex->op == nir_texop_tg4) {
                  border = nir_replicate(
                     b, nir_channel(b, border, tex->component), 4);
               }

               /* Combine together with the border */
               if (nir_alu_type_get_base_type(tex->dest_type) ==
                      nir_type_float &&
                   tex->op != nir_texop_tg4) {
                  /* For floats, lerp together:
                   *
                   * For border texels:  (1 * border) + (0 * border      ) = border
                   * For regular texels: (x * border) + (x * (1 - border)) = x.
                   *
                   * Linear filtering is linear (duh), so lerping is compatible.
                   */
                  replaced[i] = nir_flrp(b, clamp_to_0, orig[i], border);
                  b->shader->info.flrp_lowered = false;
               } else {
                  /* For integers, just select componentwise since there is no
                   * linear filtering. Gathers also use this path since they are
                   * unfiltered in each component.
                   */
                  replaced[i] = nir_bcsel(
                     b, nir_ieq(b, clamp_to_0, orig[i]), clamp_to_0, border);
               }
            }
            nir_pop_if(b, nif);

            for (unsigned i = 0; i < count; ++i) {
               nir_def *phi = nir_if_phi(b, replaced[i], orig[i]);
               nir_def_replace(&group[i]->def, phi);
            }

            progress = true;
            cur_block = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
         }
         break;
      }
      default:
         break;
      }
   }

   return progress;
}

static bool
agx_nir_lower_custom_border(nir_shader *nir,
                            const struct lower_ycbcr_state *layouts)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      struct util_dynarray dom_cache = UTIL_DYNARRAY_INIT;
      bool impl_progress = hk_lower_custom_border_cf_list(
         &b, &impl->body, layouts, &dom_cache);
      util_dynarray_fini(&dom_cache);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}

/* Whether nif is the branch agx_nir_lower_custom_border() put around
 * clamp-to-0 sample tex_0, after descriptor lowering: taken iff the sampler's
 * clamp-to-0 index c is not negative, i.e. `if (c >= 0)`, with tex_0 sampling
 * c without its integer-border bit (hk_nir_lower_descriptors()). */
static bool
hk_is_border_emulation_if(nir_if *nif, nir_tex_instr *tex_0,
                          bool has_unbiased_sampler,
                          unsigned descriptor_generation)
{
   const int s = nir_tex_instr_src_index(tex_0, nir_tex_src_sampler_handle);
   if (s < 0)
      return false;

   nir_scalar index =
      nir_scalar_chase_movs(nir_get_scalar(tex_0->src[s].src.ssa, 0));
   if (!nir_scalar_is_alu(index) || nir_scalar_alu_op(index) != nir_op_iand)
      return false;

   nir_scalar mask = nir_scalar_chase_alu_src(index, 1);
   nir_scalar c = nir_scalar_chase_alu_src(index, 0);
   if (!nir_scalar_is_const(mask) ||
       nir_scalar_as_uint(mask) != HK_BORDER_IS_INT_BIT - 1)
      return false;

   nir_scalar cond =
      nir_scalar_chase_movs(nir_get_scalar(nif->condition.ssa, 0));
   if (!nir_scalar_is_alu(cond) || nir_scalar_alu_op(cond) != nir_op_ige)
      return false;

   nir_scalar tested = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   c = nir_scalar_chase_movs(c);
   if (!nir_scalar_is_zero(nir_scalar_chase_alu_src(cond, 1)))
      return false;
   if (nir_scalar_equal(tested, c))
      return true;
   if (!has_unbiased_sampler)
      return false;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(descriptor_generation);
   return hk_nir_border_indices_same_descriptor(
      tested, c,
      native.clamp_0_sampler_index - native.sampler -
         offsetof(struct hk_sampled_image_descriptor_sw,
                  g17p.unbiased_clamp_0_sampler_index));
}

/* The branches of the custom-border emulation, which hold the only
 * clamp-to-0 samples hk makes. Returns false, and the shader keeps the
 * emulation, unless every clamp-to-0 sample sits directly in the then-list
 * of its branch (hk_is_border_emulation_if()). */
static bool
hk_find_border_emulation(nir_shader *nir, struct util_dynarray *ifs,
                         bool has_unbiased_sampler,
                         unsigned descriptor_generation)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex ||
                !(nir_instr_as_tex(instr)->backend_flags &
                  AGX_TEXTURE_FLAG_CLAMP_TO_0))
               continue;

            nir_cf_node *parent = block->cf_node.parent;
            if (parent->type != nir_cf_node_if)
               return false;

            nir_if *nif = nir_cf_node_as_if(parent);
            bool in_then = false;
            foreach_list_typed(nir_cf_node, node, node, &nif->then_list)
               in_then |= node == &block->cf_node;
            if (!in_then ||
                !hk_is_border_emulation_if(nif, nir_instr_as_tex(instr),
                                           has_unbiased_sampler,
                                           descriptor_generation)) {
               return false;
            }

            bool known = false;
            util_dynarray_foreach(ifs, nir_if *, seen)
               known |= *seen == nif;
            if (!known)
               util_dynarray_append(ifs, nif);
         }
      }
   }
   return true;
}

/* Compile without the custom-border emulation: no sampler the device can
 * bind has a custom border, so none of its branches is taken. */
static void
hk_drop_border_emulation(struct util_dynarray *ifs)
{
   util_dynarray_foreach(ifs, nir_if *, nif) {
      nir_builder b = nir_builder_at(nir_before_cf_node(&(*nif)->cf_node));
      nir_src_rewrite(&(*nif)->condition, nir_imm_false(&b));
      nir_progress(true, nir_cf_node_get_function(&(*nif)->cf_node),
                   nir_metadata_control_flow);
   }
}

/* Mark the descriptor reads reached from a texture handle's descriptor
 * address through constant offsets. A load through an address that is itself
 * read from the descriptor (a buffer texture's data) is not reached. */
static bool
speculate_descriptor_reads(nir_def *address)
{
   bool progress = false;
   nir_foreach_use(use, address) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_iadd)
            continue;
         const unsigned other = use == &alu->src[0].src ? 1 : 0;
         if (nir_src_is_const(alu->src[other].src))
            progress |= speculate_descriptor_reads(&alu->def);
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_global_constant ||
             (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
            continue;
         nir_intrinsic_set_access(
            intr, nir_intrinsic_access(intr) | ACCESS_CAN_SPECULATE);
         progress = true;
      }
   }
   return progress;
}

/*
 * A texture or image handle addresses its descriptor in descriptor set
 * memory, at the binding offset hk_nir_lower_descriptors computed. hk reads
 * descriptor set memory with ACCESS_CAN_SPECULATE: the descriptor of a
 * statically used binding stays valid for the whole draw or dispatch, and a
 * partially-bound one still lies inside the set. The texture lowering reads
 * the same memory to answer size and level queries and robust image bounds,
 * through plain constant loads. Give those reads the same access, so a crawl
 * under control flow the preamble cannot prove uniform is hoisted rather than
 * repeated per thread.
 *
 * Only a handle inside its binding qualifies: a constant offset, or any
 * offset when robustness clamps the array index to the binding
 * (load_image_handle). A dynamic index past the binding is undefined only
 * where it executes, so it is not read speculatively.
 *
 * Soft-fault devices already speculate every load (agx_optimize_nir); this
 * matters where faults are not soft, as on G17P.
 */
static bool
hk_speculate_descriptor_crawls(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   const bool *index_clamped = data;
   if (intr->intrinsic != nir_intrinsic_load_from_texture_handle_agx)
      return false;

   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   if (!handle || handle->intrinsic != nir_intrinsic_bindless_image_agx ||
       (!*index_clamped && !nir_src_is_const(handle->src[0])))
      return false;

   return speculate_descriptor_reads(&intr->def);
}

/* Unformatted float images may name scaled views. Their native descriptor
 * uses integer texels; the shader performs the Vulkan numerical conversion.
 * The descriptor's existing type/channel fields avoid a new software ABI. */
static bool
lower_scaled_storage(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct hk_physical_device *pdev = data;
   if (!b->shader->info.internal && pdev && !pdev->scaled_storage)
      return false;

   const bool load = intr->intrinsic == nir_intrinsic_bindless_image_load;
   const bool store = intr->intrinsic == nir_intrinsic_bindless_image_store;
   if ((!load && !store) || nir_intrinsic_format(intr) != PIPE_FORMAT_NONE ||
       (load ? nir_intrinsic_dest_type(intr)
             : nir_intrinsic_src_type(intr)) != nir_type_float32)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *address = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
   nir_def *header =
      nir_load_global_constant(b, 1, 32, address, .align_mul = 4);
   nir_def *type = nir_iand_imm(b, nir_ushr_imm(b, header, 13), 7);
   nir_def *is_signed = nir_ieq_imm(b, type, AGX_TEXTURE_TYPE_SINT);
   nir_def *is_integer = nir_ior(
      b, is_signed, nir_ieq_imm(b, type, AGX_TEXTURE_TYPE_UINT));
   if (load) {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *value = &intr->def;
      nir_def *converted =
         nir_bcsel(b, is_signed, nir_i2f32(b, value), nir_u2f32(b, value));
      nir_def_rewrite_uses_after(
         value, nir_bcsel(b, is_integer, converted, value));
      return true;
   }

   nir_def *channels = nir_iand_imm(b, nir_ushr_imm(b, header, 6), 127);
   nir_def *is_8 = nir_ior(
      b, nir_ieq_imm(b, channels, AGX_CHANNELS_R8),
      nir_ior(b, nir_ieq_imm(b, channels, AGX_CHANNELS_R8G8),
              nir_ieq_imm(b, channels, AGX_CHANNELS_R8G8B8A8)));
   nir_def *is_16 = nir_ior(
      b, nir_ieq_imm(b, channels, AGX_CHANNELS_R16),
      nir_ior(b, nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16),
              nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16B16A16)));
   nir_push_if(b, nir_iand(b, is_integer, nir_ior(b, is_8, is_16)));
   {
      nir_def *limit = nir_bcsel(b, is_8, nir_imm_float(b, 256),
                                 nir_imm_float(b, 65536));
      nir_def *signed_limit = nir_fmul_imm(b, limit, 0.5);
      nir_def *upper = nir_fadd_imm(
         b, nir_bcsel(b, is_signed, signed_limit, limit), -1);
      nir_def *lower = nir_bcsel(b, is_signed, nir_fneg(b, signed_limit),
                                 nir_imm_float(b, 0));
      nir_def *rounded = nir_fround_even(b, intr->src[3].ssa);
      nir_def *clamped = nir_fmin(b, nir_fmax(b, rounded, lower), upper);
      nir_def *value = nir_bcsel(b, is_signed, nir_f2i32(b, clamped),
                                 nir_f2u32(b, clamped));
      nir_push_if(b, is_8);
      for (unsigned wide = 0; wide < 2; ++wide) {
         if (wide)
            nir_push_else(b, NULL);
         nir_intrinsic_instr *copy = nir_instr_as_intrinsic(
            nir_instr_clone(b->shader, &intr->instr));
         nir_builder_instr_insert(b, &copy->instr);
         nir_src_rewrite(&copy->src[3], value);
         /* The descriptor retains signedness and channel count. The typed
          * intrinsic selects the matching raw I8/I16 staging instruction. */
         nir_intrinsic_set_format(copy, wide ? PIPE_FORMAT_R16G16B16A16_UINT
                                             : PIPE_FORMAT_R8G8B8A8_UINT);
         nir_intrinsic_set_src_type(copy, nir_type_uint32);
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   nir_builder_instr_insert(b, nir_instr_clone(b->shader, &intr->instr));
   nir_pop_if(b, NULL);
   nir_instr_remove(&intr->instr);
   return true;
}

/* Driver-internal shaders branch around the scaled-view texel conversion. */
static bool
hk_scaled_sample_guard(const nir_shader *nir)
{
   return nir->info.internal;
}

/* Image-view formats are dynamic descriptor state. Recover scaled samples
 * from the integer descriptor result without changing ordinary float samples. */
static bool
lower_scaled_sample(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct hk_physical_device *pdev = data;
   /* No scaled format is sampleable on this device, so no valid application
    * descriptor carries a nonzero kind and the conversion below is dead code
    * that every float sample would otherwise pay for (about 50 ALU
    * instructions each, unguarded). Driver-internal shaders keep their
    * guarded conversion. */
   if (!b->shader->info.internal && pdev && !pdev->scaled_sampling)
      return false;
   if (tex->dest_type != nir_type_float32 || tex->is_shadow ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF || tex->is_sparse)
      return false;
   switch (tex->op) {
   case nir_texop_tex: case nir_texop_txb: case nir_texop_txl:
   case nir_texop_txd: case nir_texop_txf: case nir_texop_txf_ms:
   case nir_texop_tg4:
      break;
   default:
      return false;
   }
   const int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (handle < 0)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *desc = nir_load_from_texture_handle_agx(b, tex->src[handle].src.ssa);
   /* Read scaled_conversion through an aligned 32-bit load.
    *
    * MEASURED on G17P: as a 16-bit load at descriptor offset 50 this returned
    * the offset-40 word -- sampler_index, the application sampler heap index
    * plus its +28 bias, so kind came back as 29 instead of 0 -- on a subset of
    * waves. A non-zero kind sends an already-float sample through u2f32(), and
    * the affected lanes returned exactly u2f32(bits(value)).
    *
    * The 16-bit form lowers to a load_constant_agx whose offset cannot fold
    * into the scaled index, so the offset is added to the descriptor-set base
    * and the load issues against a general-register base rather than the
    * uniform-register one the other descriptor reads use. Reading the field as
    * the upper half of the aligned 32-bit word at offset 48 (min_lod_uint16
    * occupies 48..49, scaled_conversion 50..51) restores the folded, uniform
    * base form and fixes it.
    *
    * Note this does not fully explain the hardware behaviour: sampled_heap_index
    * at offset 68 is likewise not eight-byte aligned and reads correctly, so
    * alignment alone is not the discriminator. The fix is justified by
    * measurement, not by a complete model, and other narrow descriptor reads
    * (clamp_0 at 42, the lod fields at 44/46) have not been audited for this.
    */
   nir_def *pair = nir_load_global_constant(b, 1, 32,
      nir_iadd_imm(b, desc,
                   32 + offsetof(struct hk_sampled_image_descriptor_sw,
                                 min_lod_uint16)),
      .align_mul = 4);
   nir_def *kind = nir_u2u16(b, nir_ushr_imm(b, pair, 16));
   b->cursor = nir_after_instr(&tex->instr);
   nir_def *value = &tex->def;

   /* Scaled-format sample guard: kind is zero for every
    * view that is not USCALED/SSCALED, and the conversion below is then the
    * identity. Without the guard, every float sample in every shader pays
    * ~50 unconditional ALU instructions (4x i2f/u2f, the per-channel factor
    * select chains, the multiply and the final selects). Branch around the
    * whole conversion instead: kind comes from the descriptor, so the branch
    * is uniform for uniform descriptors and still exact for divergent ones.
    * dont_flatten keeps nir_opt_peephole_select (limit 64) from turning it
    * back into selects. The bits returned for kind == 0 are the raw sample,
    * exactly as the unguarded final bcsel returns.
    *
    * Driver-internal shaders (vk_meta blits, resolves and copies) always take
    * the guard. Their views are almost never scaled, they run once per pixel
    * of a whole surface, and they have no constant program. The guard is not
    * a global default: its branch reaches four Minecraft fragment constant
    * programs as a uniform_store the AGX3 packer cannot encode, and those
    * fragments then build without their constant program
    * (hk_g17p_compile_fs_cprog()), a trade not yet measured. A vk_meta colour
    * blit FS executes ~105 instructions per pixel on the path without a
    * scaled view or custom border unguarded and ~57 guarded (static
    * 211 -> 244). */
   const bool guard = hk_scaled_sample_guard(b->shader);
   nir_def *placeholder = NULL;
   nir_if *guard_if = NULL;
   if (guard) {
      /* Route every existing consumer through a placeholder so the phi
       * below can replace them even though it lives in a later block. */
      placeholder = nir_mov(b, value);
      nir_def_rewrite_uses_after(value, placeholder);
      guard_if = nir_push_if(b, nir_ine_imm(b, kind, 0));
      guard_if->control = nir_selection_control_dont_flatten;
   }

   nir_def *converted = nir_bcsel(b, nir_ieq_imm(b, kind, 1),
      nir_i2f32(b, value), nir_u2f32(b, value));
   nir_def *scale = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, kind, 4), 0),
                             nir_imm_float(b, 65535), nir_imm_float(b, 255));
   scale = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, kind, 128), 0),
                     nir_imm_float(b, 1023), scale);
   nir_def *factors[4];
   for (unsigned c = 0; c < value->num_components; ++c) {
      unsigned component = tex->op == nir_texop_tg4 ? tex->component : c;
      factors[c] = nir_bcsel(b,
         nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(3 + component)), 0),
         nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(
            b, kind, BITFIELD_BIT(8 + component)), 0),
            nir_imm_float(b, 3), scale),
         nir_imm_float(b, 1));
   }
   nir_def *normalized = nir_fmul(b, value, nir_vec(b, factors, value->num_components));
   if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms || tex->op == nir_texop_tg4)
      normalized = nir_fround_even(b, normalized);
   converted = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, kind, 3), 3),
                           normalized, converted);
   if (guard) {
      nir_pop_if(b, guard_if);
      nir_def_replace(placeholder, nir_if_phi(b, converted, value));
      return true;
   }
   nir_def *result = nir_bcsel(b, nir_ine_imm(b, kind, 0), converted, value);
   nir_def_rewrite_uses_after(value, result);
   return true;
}

/*
 * In Vulkan, the VIEWPORT should read 0 in the fragment shader if it is not
 * written by the vertex shader, but in our implementation, the varying would
 * otherwise be undefined. This small pass predicates VIEWPORT reads based on
 * whether the hardware vertex shader writes the VIEWPORT (nonzero UVS index).
 */
static bool
lower_viewport_fs(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_VIEWPORT)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *orig = &intr->def;

   nir_def *uvs = nir_load_uvs_index_agx(b, .io_semantics = sem);
   nir_def *def = nir_bcsel(b, nir_ine_imm(b, uvs, 0), orig, nir_imm_int(b, 0));

   nir_def_rewrite_uses_after(orig, def);
   return true;
}

static bool
lower_subpass_dim(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   else
      return false;

   return true;
}

/* Native texel fetches are memory-safe but can alias another texel within
 * the allocation. Enforce the Vulkan view bounds before narrowing coordinates
 * or LODs for the hardware, and return zero for invalid fetches. */
static bool
hk_lower_native_robust_txf(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const int sample_idx = nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
   nir_def *coord = tex->src[coord_idx].src.ssa;
   const unsigned components = tex->coord_components;
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs,
                                           components, nir_type_uint32,
                                           false, lod_idx >= 0);
   if (lod_idx >= 0) {
      nir_tex_instr *query = nir_instr_as_tex(nir_def_instr(size));
      const int query_lod = nir_tex_instr_src_index(query, nir_tex_src_lod);
      nir_src_rewrite(&query->src[query_lod].src, tex->src[lod_idx].src.ssa);
   }
   nir_def *valid = nir_ball(b, nir_ult(b, coord, size));
   if (lod_idx >= 0 && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF) {
      nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels,
                                               1, nir_type_uint32, false, false);
      nir_def *lod = tex->src[lod_idx].src.ssa;
      valid = nir_iand(b, valid, nir_ult(b, lod, levels));
      nir_src_rewrite(&tex->src[lod_idx].src,
                      nir_bcsel(b, valid, lod, nir_imm_int(b, 0)));
   }
   if (sample_idx >= 0) {
      nir_def *samples = nir_build_texture_query(b, tex, nir_texop_texture_samples,
                                                1, nir_type_uint32, false, false);
      nir_def *sample = tex->src[sample_idx].src.ssa;
      valid = nir_iand(b, valid, nir_ult(b, sample, samples));
      nir_src_rewrite(&tex->src[sample_idx].src,
                      nir_bcsel(b, valid, sample, nir_imm_int(b, 0)));
   }
   nir_src_rewrite(&tex->src[coord_idx].src,
                   nir_bcsel(b, valid, coord, nir_imm_zero(b, components, 32)));
   /* robustImageAccess2: an invalid fetch returns (0,0,0,1) for a view whose
    * format has no alpha channel and (0,0,0,0) otherwise. The descriptor's
    * alpha swizzle is the constant one exactly for alpha-less formats. */
   nir_def *invalid_value = nir_imm_zero(b, tex->def.num_components,
                                         tex->def.bit_size);
   const int deref_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (tex->def.num_components == 4 && deref_idx >= 0) {
      nir_def *word0 = nir_load_texture_descriptor_word_agx(
         b, tex->src[deref_idx].src.ssa);
      nir_def *swizzle_a = nir_ubitfield_extract_imm(b, word0, 25, 3);
      nir_def *one = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float
                        ? nir_imm_floatN_t(b, 1, tex->def.bit_size)
                        : nir_imm_intN_t(b, 1, tex->def.bit_size);
      nir_def *alpha = nir_bcsel(b, nir_ieq_imm(b, swizzle_a, AGX_CHANNEL_1),
                                 one, nir_imm_zero(b, 1, tex->def.bit_size));
      invalid_value = nir_vector_insert_imm(b, invalid_value, alpha, 3);
   }
   b->cursor = nir_after_instr(&tex->instr);
   nir_def *result = nir_bcsel(b, valid, &tex->def, invalid_value);
   nir_def_rewrite_uses_after(&tex->def, result);
   return true;
}

static bool
should_lower_robust(const nir_intrinsic_instr *intr, const void *data)
{
   /* The hardware is robust, but our software image atomics are not. Unlike the
    * GL driver, we don't use the common buffer image lowering, using the
    * agx_nir_lower_texture lowering for robustImageAccess2 semantics.
    */
   if (data && *(const bool *)data &&
       (intr->intrinsic == nir_intrinsic_image_deref_load ||
        intr->intrinsic == nir_intrinsic_image_deref_store))
      return true;

   return intr->intrinsic == nir_intrinsic_image_deref_atomic ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
}

/* robustImageAccess2 returns (0,0,0,1) out of bounds for a view whose format
 * has no alpha channel and (0,0,0,0) otherwise. A load without a format
 * qualifier reads that from the native texture descriptor: hk packs the
 * format's swizzle into it, so the alpha swizzle is the constant one exactly
 * for alpha-less formats, and the null descriptor swizzles alpha to zero. */
static nir_def *
hk_native_robust_oob_alpha(nir_builder *b, nir_intrinsic_instr *load,
                           const void *data)
{
   const nir_alu_type type = nir_intrinsic_dest_type(load);
   const unsigned bit_size = load->def.bit_size;
   nir_def *zero = nir_imm_zero(b, 1, bit_size);
   nir_def *one = nir_alu_type_get_base_type(type) == nir_type_float
                     ? nir_imm_floatN_t(b, 1, bit_size)
                     : nir_imm_intN_t(b, 1, bit_size);

   /* The descriptor read is resolved by hk_nir_lower_descriptors, which runs
    * after this pass; the wrap itself must precede descriptor lowering so
    * the native read path's own coordinate clamp applies inside the branch. */
   if (!(data && *(const bool *)data) ||
       load->intrinsic != nir_intrinsic_image_deref_load)
      return one;

   nir_def *word0 = nir_load_image_descriptor_word_agx(b, load->src[0].ssa);
   nir_def *swizzle_a = nir_ubitfield_extract_imm(b, word0, 25, 3);
   return nir_bcsel(b, nir_ieq_imm(b, swizzle_a, AGX_CHANNEL_1), one, zero);
}

/*
 * ViewIndex reaches the rasterizer as the layer ID, so the ViewIndex -> Layer
 * store belongs in the last pre-rasterization stage and nowhere else: a store
 * in an earlier stage feeds the next shader stage instead of the rasterizer
 * and is dropped. next_stage_mask is the exact next stage in the pipeline
 * (vk_pipeline.c fills it from the sorted stage array, or FRAGMENT for the
 * last geometry stage), so it identifies that stage without a separate
 * stage-set query.
 */
static bool
hk_lower_multiview_stage(mesa_shader_stage stage,
                         VkShaderStageFlags next_stage_mask)
{
   const VkShaderStageFlags later_geom =
      VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
      VK_SHADER_STAGE_GEOMETRY_BIT;

   switch (stage) {
   case MESA_SHADER_VERTEX:
      return !(next_stage_mask & later_geom);
   case MESA_SHADER_TESS_EVAL:
      return !(next_stage_mask & VK_SHADER_STAGE_GEOMETRY_BIT);
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_MESH:
      return true;
   default:
      return false;
   }
}

/* Select the query ABI from the stage that will execute the query. */
static struct agx_gen1_ray_query_layout
hk_gen1_ray_query_layout(struct hk_device *dev, const nir_shader *nir,
                         VkShaderStageFlags next_stage_mask)
{
   return (struct agx_gen1_ray_query_layout){
      .payload_uniform = dev->gen1_rq_candidates ? 118 : 124,
      .bvh_uniform = 96,
      .status_uniform = dev->gen1_rq_candidates ? 128 :
                        dev->gen1_rq_instances ? 130 : 128,
      .instance_traversal = dev->gen1_rq_instances,
      .candidates = dev->gen1_rq_candidates,
      .as_table_first = dev->gen1_rq_instances ? HK_GEN1_AS_TABLE_AS_SLOTS : 1,
      .launch_header = dev->gen1_rq_candidates ? 0x210000 : 0x110000,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .fragment_shader = dev->gen1_native_fragment_rq,
      .graphics_stage = dev->gen1_native_graphics_rq &&
         ((nir->info.stage == MESA_SHADER_VERTEX &&
           !(next_stage_mask & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                VK_SHADER_STAGE_GEOMETRY_BIT))) ||
          (nir->info.stage == MESA_SHADER_TESS_EVAL &&
           !(next_stage_mask & VK_SHADER_STAGE_GEOMETRY_BIT))),
      .compute_kernel = dev->gen1_native_graphics_rq,
      .position_fetch = dev->vk.enabled_features.rayTracingPositionFetch &&
                        dev->gen1_vertex_directory != NULL,
      .dispatch_group_count_offset = nir->info.stage == MESA_SHADER_COMPUTE
         ? hk_root_descriptor_offset(cs.group_count_addr) : 0,
   };
}

/*
 * A native ray query in the post-tessellation hardware vertex program does
 * not execute on G17P: every query-bearing TES case reads back zero, even
 * with a null acceleration structure, where no traversal is issued and only
 * the result store remains. The same lowering, uniform layout and render
 * state work for an API vertex shader drawn directly. Run such a TES in
 * Poly's compute variant instead, whose query context is the one TCS, GS and
 * compute queries use, and rasterize its outputs through a passthrough GS.
 */
/* Whether a GS or TES compiles under the G17P native ray-query profile.
 * The profile also runs passes on shaders without queries, and a shader
 * binary must not depend on which features its device enabled: shader
 * object binaries of one shader from devices with different features must
 * match. A device that enables no ray-tracing feature therefore compiles
 * the query-free shaders it can have the way a ray-tracing device does.
 */
static bool
hk_native_rq_profile(const struct hk_device *dev)
{
   return dev->gen1_native_rq ||
          (hk_g17p_rt_enabled(&dev->dev) &&
           !hk_rt_features_enabled(&dev->vk.enabled_features));
}

bool
hk_tes_ray_queries_in_compute(const struct hk_device *dev)
{
   return agx_chip_gen1_rt(dev->dev.chip) &&
          dev->gen1_native_rq && dev->gen1_native_graphics_rq;
}

/* A uniform buffer does not change during a draw or dispatch. */
static bool
hk_ubo_loads_reorderable(nir_builder *b, nir_intrinsic_instr *intr,
                         UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref ||
       !nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_mem_ubo))
      return false;

   nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) |
                                     ACCESS_CAN_REORDER |
                                     ACCESS_NON_WRITEABLE);
   return true;
}

/* See image_load_needs_memory_path() in hk_nir_lower_descriptors.c: the
 * multi-cluster AGX2 GPUs (G13 and G14 Pro/Max/Ultra). */
static bool
hk_coherent_images_in_memory(const struct agx_device *dev)
{
   return agx_chip_isa_encoding(dev->chip) == AGX_ISA_ENCODING_AGX2 &&
          dev->params.num_clusters_total > 1;
}

static uint8_t
hk_static_set_mask(uint32_t set_layout_count,
                   struct vk_descriptor_set_layout *const *set_layouts);

/* Whether any descriptor set layout in the shader's pipeline layout can
 * mutate a sampled image or sampler descriptor after a draw or dispatch is
 * recorded (update-after-bind, update-unused-while-pending, or a non-push
 * descriptor buffer). */
static bool
hk_layouts_have_late_sampled_descriptors(
   uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts)
{
   if (set_layout_count && !set_layouts)
      return true;
   const VkDescriptorBindingFlags late =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   for (unsigned s = 0; s < set_layout_count; ++s) {
      if (!set_layouts[s])
         continue;
      const VkDescriptorSetLayoutCreateFlags lflags = set_layouts[s]->flags;
      const bool desc_buf =
         (lflags & (VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
                    VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT)) &&
         !(lflags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR);
      const struct hk_descriptor_set_layout *layout =
         vk_to_hk_descriptor_set_layout(set_layouts[s]);
      for (unsigned b = 0; b < layout->binding_count; ++b) {
         const VkDescriptorType type = layout->binding[b].type;
         if (type != VK_DESCRIPTOR_TYPE_SAMPLER &&
             type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
             type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
            continue;
         if (desc_buf || (layout->binding[b].flags & late))
            return true;
      }
   }
   return false;
}

static bool
hk_lazy_min_lod_enabled(struct hk_device *dev, const nir_shader *nir,
                        enum hk_feature_key features,
                        uint32_t set_layout_count,
                        struct vk_descriptor_set_layout *const *set_layouts)
{
   struct hk_instance *instance =
      hk_physical_device_instance(hk_device_physical(dev));
   if (!hk_lazy_border_min_lod_supported(dev->dev.chip) ||
       !hk_image_view_min_lod_supported(instance, dev->dev.chip) ||
       !(features & HK_FEAT_IMAGE_VIEW_MIN_LOD) ||
       nir->info.internal)
      return false;
   if (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2 &&
       hk_layouts_have_late_sampled_descriptors(set_layout_count, set_layouts))
      return false;
   return true;
}

static bool
hk_sparse_bda_guarded(struct hk_device *dev)
{
   return p_atomic_read(&hk_device_physical(dev)->sparse_bda_residency) != 0;
}

static bool
hk_nir_has_sparse_buffer_ops(const struct hk_device *dev, nir_shader *nir)
{
   /* Physical BDA sparse load lowering reads dev->physical_sparse_map, which
    * only M5 allocates and lowers (hk_lower_nir_ex()). */
   const bool check_phys = agx_chip_g17_m5(dev->dev.chip);
   const bool check_ssbo = hk_sparse_buffer_unmapped(&dev->dev);
   bool ssbo_store = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (check_phys && is_eligible_physical_sparse_load(instr))
               return true;

            if (instr->type == nir_instr_type_tex) {
               if (nir_instr_as_tex(instr)->sampler_dim == GLSL_SAMPLER_DIM_BUF)
                  return true;
               continue;
            }

            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (nir_intrinsic_has_image_dim(intr) &&
                nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF)
               return true;

            switch (intr->intrinsic) {
            case nir_intrinsic_image_deref_load:
            case nir_intrinsic_image_deref_sparse_load:
            case nir_intrinsic_image_deref_store:
            case nir_intrinsic_image_deref_atomic:
            case nir_intrinsic_image_deref_atomic_swap:
            case nir_intrinsic_image_deref_size: {
               const nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (d) {
                  const struct glsl_type *t = glsl_without_array(d->type);
                  if (glsl_type_is_image(t) &&
                      glsl_get_sampler_dim(t) == GLSL_SAMPLER_DIM_BUF)
                     return true;
               }
               break;
            }
            case nir_intrinsic_store_deref:
            case nir_intrinsic_store_deref_block_intel:
               if (check_ssbo && !ssbo_store) {
                  const nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
                  ssbo_store = d && (d->modes & nir_var_mem_ssbo);
               }
               break;
            case nir_intrinsic_deref_atomic:
            case nir_intrinsic_deref_atomic_swap:
               if (check_ssbo) {
                  const nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
                  if (d && (d->modes & nir_var_mem_ssbo))
                     return true;
               }
               break;
            default:
               break;
            }
         }
      }
   }

   /* A store takes a residency guard only when the shader can read its
    * binding back (hk_nir_lower_descriptors_ex()), also in a compile after the
    * first sparse buffer. A shader without such a store or another sparse
    * access has nothing to defer and keeps no twin source, so its binary does
    * not depend on whether sparseResidencyBuffer is enabled. */
   return ssbo_store && hk_nir_has_sparse_guarded_ssbo_stores(nir);
}

static bool
hk_lazy_sparse_bda_enabled(const struct hk_device *dev, const nir_shader *nir)
{
   return agx_chip_g17p_or_m5(dev->dev.chip) &&
          dev->vk.enabled_features.sparseResidencyBuffer &&
          !nir->info.internal;
}

/* Optimize once buffer I/O is explicit, then insert the bounds checks
 * (lower_load_global_constant_offset_instr). hk_lower_nir_ex() runs this
 * itself unless it defers sparse-buffer guards; then global and storage-buffer
 * I/O become explicit only after the guards, in hk_lower_nir_post_sparse(),
 * which runs it instead. */
static void
hk_lower_nir_buffer_bounds(struct hk_device *dev, nir_shader *nir,
                           const struct vk_pipeline_robustness_state *rs,
                           bool optimize, bool lowered_push_const)
{
   /* Before inserting bounds checks, we want to do a fair bit of optimization.
    * lower_load_global_constant_offset_instr has special optimizations for
    * constant offsets, so we want as many offsets to be constant as possible.
    */
   const bool soft_fault = agx_has_soft_fault(&dev->dev);
   const enum agx_isa_encoding isa_enc = agx_chip_isa_encoding(dev->dev.chip);
   struct global_load_lowering global_loads = {
      /* On soft-fault targets, takes_bounded_check() rejects both bounded load
       * forms, so keep fold_field off to skip pre-bounds CSE and scanning. */
      .fold_field = !soft_fault &&
                    (isa_enc == AGX_ISA_ENCODING_AGX2 ||
                     isa_enc == AGX_ISA_ENCODING_AGX3B ||
                     isa_enc == AGX_ISA_ENCODING_AGX3C ||
                     isa_enc == AGX_ISA_ENCODING_AGX3D),
      .soft_fault = soft_fault,
      .storage_result_select = soft_fault,
   };
   if (optimize) {
      bool alg_progress;
      do {
         bool cheap;
         do {
            cheap = false;
            NIR_PASS(cheap, nir, nir_opt_copy_prop);
            NIR_PASS(cheap, nir, nir_opt_constant_folding);
            NIR_PASS(cheap, nir, nir_opt_dce);
         } while (cheap);
         alg_progress = false;
         NIR_PASS(alg_progress, nir, nir_opt_algebraic);
      } while (alg_progress);

      nir_move_options opts = nir_move_load_ssbo | nir_move_load_ubo;

      /* Unbounded storage reads are load_global here. Sinking the reorderable
       * ones to their uses keeps large compute kernels from holding every
       * loaded struct across unrelated branches, which is where they spill or
       * drop occupancy. nir_opt_sink never moves these into or out of a loop.
       * Only M5 does this: on M3 and M4 a loop-heavy search kernel lost 10-14 %
       * GPU time with it (mesa#1964).
       */
      nir_move_options sink_opts = opts;
      if (agx_chip_g17_m5(dev->dev.chip))
         sink_opts |= nir_move_load_global;

      NIR_PASS(_, nir, nir_opt_sink, sink_opts);
      NIR_PASS(_, nir, nir_opt_move, opts);

      const bool soft_fault_select =
         global_loads.storage_result_select && global_loads.soft_fault;
      bool cleaned_amul = false;
      NIR_PASS(cleaned_amul, nir, agx_nir_cleanup_amul);
      if (cleaned_amul) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_algebraic);
         NIR_PASS(_, nir, nir_opt_dce);
      }
      const bool merge_words =
         soft_fault_select && m5_has_mergeable_buffer_words(nir);
      if (merge_words || soft_fault_select || !global_loads.soft_fault) {
         if (!cleaned_amul)
            NIR_PASS(_, nir, nir_opt_copy_prop);
         /* Lower provably non-overflowing uadd_sat(aligned, k), redundant
          * alignment masks, and word-index roundtrips before CSE and word
          * merging so robust structured-buffer fields coalesce. */
         bool sat_cleaned = false;
         NIR_PASS(sat_cleaned, nir, hk_nir_lower_aligned_uadd_sat);
         if (sat_cleaned) {
            NIR_PASS(_, nir, nir_opt_copy_prop);
            NIR_PASS(_, nir, nir_opt_constant_folding);
            NIR_PASS(_, nir, nir_opt_algebraic);
            NIR_PASS(_, nir, nir_opt_dce);
         }
      }
      if (merge_words || global_loads.fold_field || soft_fault_select) {
         /* Reads of one descriptor share its base and size only after CSE. */
         NIR_PASS(_, nir, nir_opt_cse);
      }
      if (merge_words) {
         bool versioned = false;
         NIR_PASS(versioned, nir, g16_version_aligned_robust_loops,
                  rs->storage_buffers, rs->uniform_buffers, true);
         if (versioned)
            NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, hk_nir_merge_buffer_words);
      } else if (soft_fault_select) {
         bool versioned = false;
         NIR_PASS(versioned, nir, g16_version_aligned_robust_loops,
                  rs->storage_buffers, rs->uniform_buffers, true);
         if (versioned) {
            NIR_PASS(_, nir, nir_opt_cse);
            if (m5_has_mergeable_buffer_words(nir))
               NIR_PASS(_, nir, hk_nir_merge_buffer_words);
         }
      } else if (!global_loads.soft_fault) {
         /* Reads of one descriptor share its base and size only after CSE. */
         if (!global_loads.fold_field)
            NIR_PASS(_, nir, nir_opt_cse);
         if (isa_enc == AGX_ISA_ENCODING_AGX3B) {
            bool versioned = false;
            NIR_PASS(versioned, nir, g16_version_aligned_robust_loops,
                     rs->storage_buffers, rs->uniform_buffers, false);
            if (versioned)
               NIR_PASS(_, nir, nir_opt_cse);
         }
         NIR_PASS(_, nir, hk_nir_g16_merge_bounded_loads, rs->storage_buffers,
                  rs->uniform_buffers);
      }
      if (rs->storage_buffers !=
          VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT) {
         NIR_PASS(_, nir, hk_nir_merge_bounded_scalar_stores);
      }
   } else if (lowered_push_const) {
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   if (global_loads.fold_field) {
      global_loads.shared_fields = _mesa_pointer_set_create(NULL);
      find_shared_fields(nir, &global_loads);
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            lower_load_global_constant_offset_instr, nir_metadata_none,
            &global_loads);
   if (global_loads.shared_fields)
      _mesa_set_destroy(global_loads.shared_fields, NULL);

   if (global_loads.soft_fault) {
      NIR_PASS(_, nir, hk_nir_share_bound_limits);
      NIR_PASS(_, nir, hk_nir_lower_aligned_uadd_sat);
   }
}

/* Finish what hk_lower_nir_ex() left for deferred sparse-buffer guards:
 * insert the guards when lower_sparse, make global and storage-buffer I/O
 * explicit, then optimize and bound it as hk_lower_nir_ex() would have. */
static void
hk_lower_nir_post_sparse(struct hk_device *dev, nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         bool lower_sparse)
{
   if (HK_PERF(dev, NOROBUST))
      rs = &vk_robustness_disabled;

   const nir_address_format ssbo_addr_format =
      hk_buffer_addr_format(rs->storage_buffers,
                            rs->null_storage_buffer_descriptor,
                            hk_ssbo_addr_has_map(dev->dev.chip));

   if (lower_sparse) {
      if (agx_chip_g17_m5(dev->dev.chip)) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_physical_sparse_load,
                  nir_metadata_none, NULL);
      }
      if (hk_sparse_buffer_unmapped(&dev->dev)) {
         NIR_PASS(_, nir, hk_nir_lower_sparse_ssbo_derefs, ssbo_addr_format,
                  true, dev->dev.sparse_ro_offset);
      }
   } else {
      const bool robust_ssbo =
         rs->storage_buffers !=
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
      NIR_PASS(_, nir, hk_nir_pre_lower_vectorize, nir_var_mem_ssbo,
               robust_ssbo ? nir_var_mem_ssbo : 0, false, robust_ssbo);
   }
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, hk_nir_lower_bounded_ssbo_vector_stores,
            rs->storage_buffers, ssbo_addr_format);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo, ssbo_addr_format);

   hk_lower_nir_buffer_bounds(dev, nir, rs, true, false);
}

struct hk_pre_lower_vectorize_state {
   bool defer_sparse_store_guard;
   bool preserve_ssbo_bit_size;
};

/* Pre-explicit-IO vectorize callback for UBO/SSBO derefs:
 * - Under robust SSBO access (HK_SSBO_BOUNDS_CHECK_ALIGNMENT == 1), never
 *   change SSBO deref bit size (neither widening 8/16-bit loads/stores into
 *   32-bit nor narrowing mixed-width loads/stores such as u16 + u8vec2 into
 *   u8vec4) before nir_lower_explicit_io(): widening turns 1/2-byte bounds
 *   checks into 4-byte checks and zeroes valid tail bytes, while narrowing
 *   splits an out-of-bounds u16 across byte checks so an in-bounds low byte
 *   can leak nonzero bits. Post-lowering merging widens equal-width loads again
 *   while keeping byte-exact per-element bounds.
 * - While sparse-buffer guards are deferred, storage-buffer stores reach the
 *   vectorizer unguarded, and the guarded twin checks one page per store: the
 *   page of its first byte (hk_nir_lower_sparse_ssbo_derefs()). Merge stores
 *   only within one HK_MIN_SSBO_ALIGNMENT block so a merged store never spans
 *   two pages. */
static bool
hk_pre_lower_vectorize_cb(unsigned align_mul, unsigned align_offset,
                          unsigned bit_size, unsigned num_components,
                          int64_t hole_size, nir_intrinsic_instr *low,
                          nir_intrinsic_instr *high, void *data)
{
   if (!agx_mem_vectorize_cb(align_mul, align_offset, bit_size,
                             num_components, hole_size, low, high, data))
      return false;

   const struct hk_pre_lower_vectorize_state *st = data;
   if (!st)
      return true;

   const bool is_load = low->intrinsic == nir_intrinsic_load_deref;
   const bool is_store = low->intrinsic == nir_intrinsic_store_deref;
   if ((!is_load && !is_store) ||
       !nir_deref_mode_may_be(nir_src_as_deref(low->src[0]), nir_var_mem_ssbo))
      return true;

   if (st->preserve_ssbo_bit_size) {
      const unsigned low_bits =
         is_load ? low->def.bit_size : low->src[1].ssa->bit_size;
      const unsigned high_bits =
         is_load ? high->def.bit_size : high->src[1].ssa->bit_size;
      if (bit_size != low_bits || bit_size != high_bits)
         return false;
   }

   if (!st->defer_sparse_store_guard || !is_store)
      return true;

   static_assert(AIL_PAGESIZE % HK_MIN_SSBO_ALIGNMENT == 0,
                 "a storage-buffer alignment block must not span pages");
   const unsigned block = MIN2(align_mul, HK_MIN_SSBO_ALIGNMENT);
   return (align_offset % block) + num_components * (bit_size / 8) <= block;
}

bool
hk_nir_pre_lower_vectorize(nir_shader *nir, nir_variable_mode modes,
                           nir_variable_mode robust_modes,
                           bool defer_sparse_store_guard,
                           bool preserve_ssbo_bit_size)
{
   const struct hk_pre_lower_vectorize_state pre_vec_state = {
      .defer_sparse_store_guard = defer_sparse_store_guard,
      .preserve_ssbo_bit_size = preserve_ssbo_bit_size,
   };
   const nir_load_store_vectorize_options opts = {
      .modes = modes,
      .robust_modes = robust_modes,
      .callback = hk_pre_lower_vectorize_cb,
      .cb_data = (void *)&pre_vec_state,
   };
   return nir_opt_load_store_vectorize(nir, &opts);
}

enum tex_fence_live_mask {
   TEX_FENCE_LIVE_MEM_TO_TEX = 1u << 0,
   TEX_FENCE_LIVE_PBE_TO_TEX = 1u << 1,
   TEX_FENCE_LIVE_BOTH = TEX_FENCE_LIVE_MEM_TO_TEX | TEX_FENCE_LIVE_PBE_TO_TEX,
};

static uint8_t
instr_tex_fence_consumers(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_tex:
   case nir_instr_type_call:
      return TEX_FENCE_LIVE_BOTH;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_barrier:
      case nir_intrinsic_begin_invocation_interlock:
      case nir_intrinsic_end_invocation_interlock:
      case nir_intrinsic_image_load:
      case nir_intrinsic_image_sparse_load:
      case nir_intrinsic_image_samples_identical:
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_sparse_load:
      case nir_intrinsic_image_deref_samples_identical:
      case nir_intrinsic_bindless_image_load:
      case nir_intrinsic_bindless_image_sparse_load:
      case nir_intrinsic_bindless_image_samples_identical:
      case nir_intrinsic_load_from_texture_handle_agx:
      case nir_intrinsic_image_atomic:
      case nir_intrinsic_image_atomic_swap:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
      case nir_intrinsic_bindless_image_atomic:
      case nir_intrinsic_bindless_image_atomic_swap:
      /* A subsequent PBE store can alias a prior lowered image atomic,
       * memory-path image store, or earlier PBE store (which may run on
       * another completion slot on AGX3B/AGX3C), so keep both fences alive. */
      case nir_intrinsic_image_store:
      case nir_intrinsic_image_deref_store:
      case nir_intrinsic_bindless_image_store:
      case nir_intrinsic_image_store_block_agx:
      case nir_intrinsic_image_deref_store_block_agx:
      case nir_intrinsic_bindless_image_store_block_agx:
      /* Deferred ray queries lower later to global traversal loads / HW launch. */
      case nir_intrinsic_rq_initialize:
      case nir_intrinsic_rq_proceed:
      case nir_intrinsic_rq_terminate:
      case nir_intrinsic_rq_confirm_intersection:
      case nir_intrinsic_rq_generate_intersection:
      case nir_intrinsic_rq_load:
         return TEX_FENCE_LIVE_BOTH;
      /* Lowered image atomics and memory-path image loads/stores access image
       * memory via global ops and must observe prior PBE writes. */
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_global_constant_bounded:
      case nir_intrinsic_load_global_constant_offset:
      case nir_intrinsic_load_global_predicated_agx:
      case nir_intrinsic_store_global:
      case nir_intrinsic_global_atomic:
      case nir_intrinsic_global_atomic_swap:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_store_agx:
      case nir_intrinsic_global_atomic_agx:
      case nir_intrinsic_global_atomic_swap_agx:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_store_ssbo:
      case nir_intrinsic_ssbo_atomic:
      case nir_intrinsic_ssbo_atomic_swap:
         return TEX_FENCE_LIVE_PBE_TO_TEX;
      case nir_intrinsic_load_deref:
      case nir_intrinsic_store_deref:
      case nir_intrinsic_deref_atomic:
      case nir_intrinsic_deref_atomic_swap:
         return nir_deref_mode_may_be(
                   nir_src_as_deref(intr->src[0]),
                   nir_var_mem_ssbo | nir_var_mem_global)
                   ? TEX_FENCE_LIVE_PBE_TO_TEX
                   : 0;
      default:
         return 0;
      }
   }
   default:
      return 0;
   }
}

/* Drop invocation-local memory/PBE-to-texture fences that cannot reach any
 * subsequent texture-path read, conflicting image/global op, barrier, or call.
 *
 * Those are the fences a shader ends with. Where the command stream is not
 * known to make its image writes visible to the next dispatch or render pass,
 * they are the only ordering those writes get, so every fence stays. */
bool
hk_nir_opt_dead_tex_fences(nir_shader *nir, const struct hk_device *dev)
{
   if (!hk_cdm_flush_orders_image_writes(dev))
      return false;

   const bool fs_interlock =
      nir->info.stage == MESA_SHADER_FRAGMENT &&
      (nir->info.fs.pixel_interlock_ordered ||
       nir->info.fs.pixel_interlock_unordered ||
       nir->info.fs.sample_interlock_ordered ||
       nir->info.fs.sample_interlock_unordered);

   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      /* Fragment shader interlock releases the pixel class at shader exit
       * (end_invocation_interlock lowers to a no-op), so tail fences must stay
       * to retire writes for the next fragment at the same sample/pixel.
       * Non-entrypoint callees also cannot know what their caller reads. */
      if (fs_interlock || !impl->function->is_entrypoint) {
         nir_no_progress(impl);
         continue;
      }

      bool has_fence = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_fence_mem_to_tex_agx ||
                op == nir_intrinsic_fence_pbe_to_tex_agx) {
               has_fence = true;
               break;
            }
         }
         if (has_fence)
            break;
      }
      if (!has_fence) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index);
      const unsigned nblocks = impl->num_blocks;
      uint8_t *live_in = calloc(nblocks, sizeof(*live_in));
      uint8_t *live_out = calloc(nblocks, sizeof(*live_out));
      uint8_t *block_gen = calloc(nblocks, sizeof(*block_gen));
      if (!live_in || !live_out || !block_gen) {
         free(live_in);
         free(live_out);
         free(block_gen);
         nir_no_progress(impl);
         continue;
      }

      nir_foreach_block(block, impl) {
         uint8_t gen = 0;
         nir_foreach_instr(instr, block) {
            gen |= instr_tex_fence_consumers(instr);
            if (gen == TEX_FENCE_LIVE_BOTH)
               break;
         }
         block_gen[block->index] = gen;
      }

      bool changed;
      do {
         changed = false;
         nir_foreach_block_reverse(block, impl) {
            uint8_t out = 0;
            for (unsigned s = 0; s < 2; ++s) {
               nir_block *succ = block->successors[s];
               if (succ && succ != impl->end_block)
                  out |= live_in[succ->index];
            }
            const uint8_t in = out | block_gen[block->index];
            if (out != live_out[block->index] || in != live_in[block->index]) {
               live_out[block->index] = out;
               live_in[block->index] = in;
               changed = true;
            }
         }
      } while (changed);

      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         uint8_t live = live_out[block->index];
         nir_foreach_instr_reverse_safe(instr, block) {
            live |= instr_tex_fence_consumers(instr);
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op =
               nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_fence_mem_to_tex_agx &&
                !(live & TEX_FENCE_LIVE_MEM_TO_TEX)) {
               nir_instr_remove(instr);
               impl_progress = true;
            } else if (op == nir_intrinsic_fence_pbe_to_tex_agx &&
                       !(live & TEX_FENCE_LIVE_PBE_TO_TEX)) {
               nir_instr_remove(instr);
               impl_progress = true;
            }
         }
      }

      free(live_in);
      free(live_out);
      free(block_gen);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static void
hk_lower_nir_post_tex(struct hk_device *dev, nir_shader *nir,
                      const struct vk_pipeline_robustness_state *rs,
                      bool lower_min_lod, bool lower_sparse_texel,
                      bool can_post_lower)
{
   if (HK_PERF(dev, NOROBUST))
      rs = &vk_robustness_disabled;

   bool lowered_complex = false;
   if (lower_min_lod) {
      NIR_PASS(lowered_complex, nir, hk_nir_lower_image_view_min_lod_post_desc,
               agx_chip_descriptor_generation(dev->dev.chip));
   }

   const bool hw_txf_bounds =
      agx_chip_hw_texel_fetch_bounds(dev->dev.chip) &&
      rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
   const bool native_robust_images =
      agx_chip_explicit_robust_image_bounds(dev->dev.chip) &&
      rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
   const bool lower_agx3_robust_fetches =
      agx_chip_agx3_path(dev->dev.chip) &&
      !native_robust_images &&
      !hw_txf_bounds &&
      rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;

   if (agx_chip_descriptor_generation(dev->dev.chip) == 9) {
      NIR_PASS(lowered_complex, nir, nir_shader_intrinsics_pass,
               lower_scaled_storage, nir_metadata_none,
               hk_device_physical(dev));
      NIR_PASS(lowered_complex, nir, nir_shader_tex_pass, lower_scaled_sample,
               hk_scaled_sample_guard(nir) ? nir_metadata_none
                                           : nir_metadata_control_flow,
               hk_device_physical(dev));
   }

   bool lowered_tex = false;
   if (agx_chip_agx3_path(dev->dev.chip)) {
      /* hk_nir_lower_robust_image_access() leaves formatless loads to this
       * pass. */
      unsigned tex_gen = agx_chip_descriptor_generation(dev->dev.chip);
      if (dev->dev.chip == AGX_CHIP_G18G)
         tex_gen |= AGX_NIR_TEXTURE_IMAGE_SIDEBAND;
      if (agx_chip_texture_descriptor_spare_word(dev->dev.chip) &&
          !nir->info.internal)
         tex_gen |= AGX_NIR_TEXTURE_LEVEL_ZERO_EXTENT;
      if (hw_txf_bounds)
         tex_gen |= AGX_NIR_TEXTURE_HW_TXF_BOUNDS;
      const bool sparse_texel_residency =
         lower_sparse_texel && dev->vk.enabled_features.sparseResidencyBuffer;
      NIR_PASS(lowered_tex, nir, agx_nir_lower_texture_with_buffer_metadata,
               tex_gen, lower_agx3_robust_fetches, dev->dev.sparse_ro_offset,
               sparse_texel_residency);
   } else {
      if (dev->physical_sparse_map &&
          hk_sparse_texel_residency_from_map(&dev->dev)) {
         NIR_PASS(lowered_complex, nir, nir_shader_instructions_pass,
                  lower_sparse_texel_buffer_residency, nir_metadata_none,
                  (void *)dev);
      }

      NIR_PASS(lowered_tex, nir, agx_nir_lower_texture_for_generation,
               agx_chip_descriptor_generation(dev->dev.chip));
   }
   if (agx_chip_native_agx3(dev->dev.chip) || dev->dev.chip == AGX_CHIP_G17G) {
      unsigned ms_gen = agx_chip_descriptor_generation(dev->dev.chip);
      if (ms_gen == 10)
         ms_gen |= AGX_NIR_TEXTURE_IMAGE_SIDEBAND;
      NIR_PASS(lowered_complex, nir,
               agx_nir_lower_multisampled_image_store_for_generation, ms_gen);
   } else {
      NIR_PASS(lowered_complex, nir, agx_nir_lower_multisampled_image_store);
   }
   NIR_PASS(_, nir, hk_nir_opt_dead_tex_fences, dev);

   const bool desc_index_clamped = hk_desc_index_clamped(rs);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_speculate_descriptor_crawls,
            nir_metadata_all, (void *)&desc_index_clamped);

   /* Mesh adds its native UVB shared arena after this frontend lowering.
    * Keep application shared accesses byte addressed until that arena exists;
    * the mesh branch then preprocesses every shared access exactly once.
    * Reprocessing here and there divides preexisting element indices again.
    * The M5 task (object) branch likewise preprocesses after adding its
    * child-grid words, and the G17P task kernel after its payload lowering. */
   const bool post_lower = can_post_lower && !lowered_complex && !lowered_tex;
   if (nir->info.stage != MESA_SHADER_MESH &&
       !(nir->info.stage == MESA_SHADER_TASK &&
         (agx_chip_gen1_mesh(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip)))) {
      if (post_lower)
         agx_preprocess_nir_post_lower(nir, dev->dev.chip);
      else if (agx_chip_native_agx3(dev->dev.chip))
         agx_preprocess_nir_native(nir, dev->dev.chip);
      else if (dev->dev.chip == AGX_CHIP_G18G)
         agx_preprocess_nir_g18g(nir);
      else if (agx_chip_g17_m5(dev->dev.chip))
         agx_preprocess_nir_m5_chip(nir, dev->dev.chip);
      else
         agx_preprocess_nir_for_encoding(nir, agx_chip_isa_encoding(dev->dev.chip));
   }

   nir_opt_peephole_select_options peephole_select_options = {
      .limit = 0,
      .discard_ok = true,
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);
   NIR_PASS(_, nir, nir_opt_if,
            nir_opt_if_optimize_phi_true_false |
               nir_opt_if_avoid_64bit_phis);
}

static void
hk_lower_nir_ex(struct hk_device *dev, nir_shader *nir,
                const struct vk_pipeline_robustness_state *rs,
                bool is_multiview, VkShaderStageFlags next_stage_mask,
                uint32_t set_layout_count,
                struct vk_descriptor_set_layout *const *set_layouts,
                enum hk_feature_key features, bool defer_min_lod,
                bool defer_sparse_bda,
                struct hk_pack_loop_bound *pack_loop_bound)
{
   const bool already_preprocessed = nir->info.io_lowered;
   bool lowered_complex = false;

   if (HK_PERF(dev, NOROBUST)) {
      rs = &vk_robustness_disabled;
   }

   /* This must run before hk_lower_nir_post_tex() lowers image atomics to
    * global atomics, which nir_opt_access does not count as image writes.
    * Otherwise AGX3's memory_can_reorder (agx_compile.c) would drop an image
    * atomic's wait for earlier loads of the same image. */
   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(lowered_complex, nir, nir_lower_input_attachments,
               &(nir_input_attachment_options){
                  .use_view_id_for_layer = is_multiview,
               });

      NIR_PASS(lowered_complex, nir, nir_shader_tex_pass, lower_subpass_dim,
               nir_metadata_all, NULL);
      NIR_PASS(_, nir, nir_lower_wpos_center);

      if (agx_chip_native_agx3(dev->dev.chip)) {
         NIR_PASS(lowered_complex, nir, agx_nir_lower_g17p_helper_samples);
      }
   }

   if (is_multiview &&
       hk_lower_multiview_stage(nir->info.stage, next_stage_mask)) {
      hk_lower_multiview(nir, agx_chip_gen1_mesh(dev->dev.chip) ||
                                 agx_chip_g17_m5(dev->dev.chip));
      lowered_complex = true;
   }

   if (is_multiview && nir->info.stage == MESA_SHADER_FRAGMENT &&
       agx_chip_gen1_mesh(dev->dev.chip))
      NIR_PASS(lowered_complex, nir, nir_shader_intrinsics_pass,
               hk_lower_multiview_fs_layer, nir_metadata_control_flow, NULL);

   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      NIR_PASS(lowered_complex, nir, nir_lower_patch_vertices,
               nir->info.tess.tcs_vertices_out, NULL);
   }

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(lowered_complex, nir, nir_shader_tex_pass, guard_null_ycbcr_sample,
            nir_metadata_none, (void *)&ycbcr_state);
   NIR_PASS(lowered_complex, nir, nir_shader_tex_pass, lower_packed_ycbcr_size,
            nir_metadata_control_flow, (void *)&ycbcr_state);
   NIR_PASS(lowered_complex, nir, nir_shader_tex_pass, lower_ycbcr_explicit,
            nir_metadata_none, (void *)&ycbcr_state);
   NIR_PASS(lowered_complex, nir, nir_shader_tex_pass,
            lower_packed_ycbcr_center, nir_metadata_none,
            (void *)&ycbcr_state);
   NIR_PASS(lowered_complex, nir, nir_vk_lower_ycbcr_tex,
            lookup_ycbcr_conversion, &ycbcr_state);
   NIR_PASS(lowered_complex, nir, nir_shader_tex_pass,
            lower_ycbcr_chroma_blend, nir_metadata_none, (void *)&ycbcr_state);
   if (agx_chip_has_packed_ycbcr(dev->dev.chip)) {
      NIR_PASS(lowered_complex, nir, nir_shader_tex_pass,
               lower_ycbcr_plane_range, nir_metadata_control_flow,
               (void *)&ycbcr_state);
   }

   /* Lower push constants before lower_descriptors */
   bool lowered_push_const = false;
   NIR_PASS(lowered_push_const, nir, nir_lower_explicit_io,
            nir_var_mem_push_const, nir_address_format_32bit_offset);

   /* Lower cooperative-matrix operations per encoding:
    * - AGX2 uses simd_matrix_fmadd16/32 (with bf16 inputs widened to f32) when
    *   all 32 lanes of every subgroup are guaranteed active, and falls back to
    *   software subgroup shuffles + FMA otherwise (e.g. non-32-multiple or
    *   variable workgroup sizes).
    * - AGX3B and M5 (AGX3C) use agx_nir_lower_cmat.
    */
   const enum agx_isa_encoding cmat_enc = agx_chip_isa_encoding(dev->dev.chip);
   const bool robust_cmat_ssbo = hk_cmat_robust_ssbo(
      (features & HK_FEAT_COOPERATIVE_MATRIX_ROBUST_BUFFER_ACCESS) != 0, rs);
   bool cmat_lowered = false;
   if (cmat_enc == AGX_ISA_ENCODING_AGX2) {
      const bool full_subgroups =
         nir->info.stage == MESA_SHADER_COMPUTE &&
         !nir->info.workgroup_size_variable &&
         nir->info.workgroup_size[0] && nir->info.workgroup_size[1] &&
         nir->info.workgroup_size[2] &&
         (((uint64_t)nir->info.workgroup_size[0] *
              nir->info.workgroup_size[1] * nir->info.workgroup_size[2]) %
          32) == 0;
      if (full_subgroups)
         NIR_PASS(cmat_lowered, nir, agx_nir_lower_cmat, true, true,
                  robust_cmat_ssbo);
      else
         NIR_PASS(cmat_lowered, nir, agx_nir_lower_cmat_sw, robust_cmat_ssbo);
   } else if (agx_chip_g17_m5(dev->dev.chip) ||
              cmat_enc == AGX_ISA_ENCODING_AGX3B) {
      NIR_PASS(cmat_lowered, nir, agx_nir_lower_cmat,
               cmat_enc == AGX_ISA_ENCODING_AGX3B ||
               cmat_enc == AGX_ISA_ENCODING_AGX3C, false, robust_cmat_ssbo);
   }

   /* A matrix load becomes per-element loads, and a shader that loads one
    * matrix again for each matrix it multiplies with (one B tile per A row)
    * would read each element that often. While the memory is still derefs,
    * read it once: CSE makes the addresses equal and copy propagation reuses
    * the value until something may have written it.
    */
   if (cmat_lowered) {
      lowered_complex = true;
      /* agx_nir_lower_cmat_sw emits load_workgroup_size, which descriptors
       * lowering expects nir_lower_compute_system_values() to have resolved. */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_copy_prop_vars);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Turn cache flushes into image coherency bits while we still have derefs */
   NIR_PASS(_, nir, nir_lower_memory_model);

   /* G17P's texture/PBE accesses stay inside mapped memory, but native 2D
    * image accesses outside the Vulkan view can alias another texel in the
    * same image. Use the common NIR image-size predicate when the selected
    * pipeline robustness mode requires view-bounds semantics. Older Apple
    * generations already return the specified value in hardware. */
   const bool lower_g17p_robust_images =
      dev->dev.chip == AGX_CHIP_G17P &&
      rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
   const bool native_robust_images =
      agx_chip_explicit_robust_image_bounds(dev->dev.chip) &&
      rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;

   /* A G17P image load does not see a store made earlier in the same
    * invocation; forward the stored value. Run it before the robust lowering
    * so the loads and stores it tracks are still unconditional. */
   if (agx_chip_image_load_misses_own_store(dev->dev.chip))
      NIR_PASS(lowered_complex, nir, hk_nir_forward_image_stores,
               lower_g17p_robust_images || native_robust_images ||
                  (features & HK_FEAT_NULL_DESCRIPTOR));
   NIR_PASS(lowered_complex, nir, hk_nir_lower_robust_image_access,
            lower_g17p_robust_images);
   if (native_robust_images) {
      NIR_PASS(lowered_complex, nir, nir_lower_robust_access_cb,
               should_lower_robust, hk_native_robust_oob_alpha,
               &native_robust_images);
   }
   if (native_robust_images) {
      const nir_lower_tex_options offsets = {.lower_txf_offset = true};
      NIR_PASS(lowered_complex, nir, nir_lower_tex, &offsets);
      NIR_PASS(lowered_complex, nir, nir_shader_tex_pass,
               hk_lower_native_robust_txf, nir_metadata_control_flow, NULL);
   }

   /* We must do early lowering before hk_nir_lower_descriptors, since this will
    * create lod_bias instructions.
    *
    * Only the Gen4 sampler word has no LOD-bias field. On every later
    * generation hk_CreateSampler writes the API bias into the hardware
    * sampler (SAMPLER_HAL200.lod_bias, SAMPLER_GEN5.lod_bias) and
    * keeps ordinary sampling in hardware. Lowering a zero software bias
    * into every shader would add a descriptor crawl that computes
    * nothing: it turns every tex into txb(load 0), and every txd into
    * gradients scaled by exp2(load 0). Skipping it is a no-op for the value
    * and keeps a genuine API bias or gradient as the shader's own operand.
    * G17P txb is handled separately below: its two biases must be added
    * before the sampler/instruction's fixed-point quantization.
    */
   const bool support_lod_bias =
      agx_chip_sampler_generation(dev->dev.chip) == AGX_SAMPLER_GENERATION_GEN4;

   /* G17P's texture_load has no witnessed integer-offset form, and a txf
    * offset is defined as plain integer coordinate addition, so fold it into
    * the coordinate before descriptor binding rather than carrying a backend
    * source the fetch encoder cannot express. Gallium already selects this
    * path; without it here, texelFetchOffset() reaches the packer as a
    * texture_load with a 32-bit immediate source, which trips
    * agx_validate_sources() in a debug build and, in a release build, reaches
    * an encoder with no offset field at all. */
   /* M5 keeps a depth comparison's bias in the sampler descriptor, as the
    * M5 path always has; only a Gen4 sampler moves it into the shader. */
   if (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3D)
      NIR_PASS(lowered_complex, nir, agx_nir_lower_agx3d_texture_early,
               support_lod_bias,
               agx_chip_sampler_has_lod_bias(dev->dev.chip) ||
                  agx_chip_hal300_path(dev->dev.chip));
   else if (agx_chip_agx3_path(dev->dev.chip))
      NIR_PASS(lowered_complex, nir, agx_nir_lower_g17p_texture_early,
               support_lod_bias,
               agx_chip_sampler_has_lod_bias(dev->dev.chip));
   else
      NIR_PASS(lowered_complex, nir, agx_nir_lower_texture_early,
               support_lod_bias);

   const struct lower_ycbcr_state layouts = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   if (agx_chip_native_or_m5(dev->dev.chip) &&
       agx_chip_sampler_has_lod_bias(dev->dev.chip)) {
      const struct hk_sampler_bias_lookup lookup = {
         .known = hk_immutable_sampler_bias,
         .state = &layouts,
      };
      NIR_PASS(lowered_complex, nir, nir_shader_tex_pass,
               hk_lower_g17p_sampler_bias, nir_metadata_control_flow,
               (void *)&lookup);
   }

   struct hk_instance *instance = hk_physical_device_instance(
      (struct hk_physical_device *)dev->vk.physical);

   if (!defer_min_lod &&
       hk_image_view_min_lod_supported(instance, dev->dev.chip) &&
       (features & HK_FEAT_IMAGE_VIEW_MIN_LOD)) {
      NIR_PASS(lowered_complex, nir, hk_nir_lower_image_view_min_lod);
   }

   const bool lower_custom_border =
      ((features & HK_FEAT_CUSTOM_BORDER) ||
       agx_chip_native_agx3(dev->dev.chip)) &&
      !HK_PERF(dev, NOBORDER);
   if (lower_custom_border) {
      if (agx_nir_has_loop(nir) &&
          hk_nir_has_border_tex_in_loop(nir, &layouts)) {
         bool unroll_progress = false;
         NIR_PASS(unroll_progress, nir, nir_opt_loop);
         agx_nir_limit_heavy_branch_unroll(nir);
         NIR_PASS(unroll_progress, nir, nir_opt_loop_unroll);
         if (unroll_progress) {
            NIR_PASS(_, nir, nir_opt_cse);
            lowered_complex = true;
         }
      }
      bool lowered_border = false;
      NIR_PASS(lowered_border, nir, agx_nir_lower_custom_border, &layouts);
      if (lowered_border) {
         NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
         lowered_complex = true;
      }
   }

   if (dev->vk.enabled_features.sparseResidencyBuffer &&
       agx_chip_g17_m5(dev->dev.chip)) {
      if (!defer_sparse_bda) {
         NIR_PASS(lowered_complex, nir, nir_shader_intrinsics_pass,
                  lower_physical_sparse_load, nir_metadata_none, NULL);
         if (nir->info.internal) {
            NIR_PASS(lowered_complex, nir, nir_shader_intrinsics_pass,
                     lower_sparse_refit_condition, nir_metadata_none, NULL);
         }
      }
   }

   /* Unbound pages read as zero through soft faults, but a dropped store
    * stays visible to later reads of its address, so storage-buffer stores
    * still check residency. When deferring sparse-buffer guards, keep the
    * descriptor residency map slot in the SSBO address while skipping deref
    * guard insertion so a later guarded twin sees the real map page. */
   const bool sparse_store_guards =
      dev->vk.enabled_features.sparseResidencyBuffer &&
      hk_sparse_buffer_unmapped(&dev->dev);

   /* Push constants and grid intrinsics still have their canonical NIR form. */
   if (nir->info.stage == MESA_SHADER_COMPUTE && pack_loop_bound &&
       !pack_loop_bound->valid && !nir->info.internal)
      hk_nir_compute_pack_loop_bound(nir, NULL, 0, pack_loop_bound);

   const bool gen5_shadow_gather_border =
      lower_custom_border &&
      agx_chip_sampler_generation(dev->dev.chip) == AGX_SAMPLER_GENERATION_GEN5;

   bool lowered_desc = false;
   NIR_PASS(lowered_desc, nir, hk_nir_lower_descriptors_ex, rs,
            set_layout_count, set_layouts, sparse_store_guards,
            sparse_store_guards, defer_sparse_bda,
            hk_ssbo_addr_has_map(dev->dev.chip), dev->dev.sparse_ro_offset,
            hk_device_physical(dev)->scaled_sampling,
            agx_chip_sampler_has_lod_bias(dev->dev.chip),
            instance->drirc.misc.d3d_nearest_mip,
            hk_coherent_images_in_memory(&dev->dev),
            agx_chip_g17_m5(dev->dev.chip),
            agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3D,
            gen5_shadow_gather_border);
   bool lowered_global_io = false;
   if (!defer_sparse_bda) {
      NIR_PASS(lowered_global_io, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
   }
   /* While UBO and SSBO offsets are still 32-bit deref offsets, merge adjacent
    * scalar and component loads: once lowered to 64-bit base + u2u64(offset32),
    * potential 32-bit wrap hides adjacency from later
    * nir_opt_load_store_vectorize. A uniform buffer does not change during a
    * draw or dispatch, so its loads may also be marked reorderable before CSE
    * and vectorization. */
   const nir_variable_mode pre_lower_vec_modes =
      nir_var_mem_ubo | nir_var_mem_ssbo;
   bool lowered_pre_vec = false;
   NIR_PASS(lowered_pre_vec, nir, nir_lower_array_deref_of_vec,
            pre_lower_vec_modes, NULL,
            nir_lower_direct_array_deref_of_vec_load);
   NIR_PASS(lowered_pre_vec, nir, nir_shader_intrinsics_pass,
            hk_ubo_loads_reorderable, nir_metadata_control_flow, NULL);
   if (!already_preprocessed || lowered_desc || lowered_pre_vec ||
       lowered_global_io) {
      const nir_variable_mode robust_modes =
         (rs->uniform_buffers ==
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
             ? 0
             : nir_var_mem_ubo) |
         (rs->storage_buffers ==
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
             ? 0
             : nir_var_mem_ssbo);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, hk_nir_pre_lower_vectorize, pre_lower_vec_modes,
               robust_modes, defer_sparse_bda && sparse_store_guards,
               rs->storage_buffers !=
                  VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
   }
   bool lowered_buf_io = false;
   if (!defer_sparse_bda) {
      const nir_address_format ssbo_addr_format = hk_buffer_addr_format(
         rs->storage_buffers, rs->null_storage_buffer_descriptor,
         hk_ssbo_addr_has_map(dev->dev.chip));
      NIR_PASS(lowered_buf_io, nir, hk_nir_lower_bounded_ssbo_vector_stores,
               rs->storage_buffers, ssbo_addr_format);
      NIR_PASS(lowered_buf_io, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
               ssbo_addr_format);
   }
   if (rs->uniform_buffers ==
       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT) {
      uint8_t static_set_mask =
         hk_static_set_mask(set_layout_count, set_layouts);
      NIR_PASS(lowered_buf_io, nir, hk_lower_aligned_ubo_nir, static_set_mask);
   }
   NIR_PASS(lowered_buf_io, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            hk_ubo_addr_format(rs->uniform_buffers));

   /* Ray queries lower to a software traversal loop of ALU and global loads.
    * It has to run after descriptor lowering, because rq_initialize's
    * acceleration-structure source must already be a resolved 64-bit address
    * by the time the traversal reads a node through it, and before shared
    * memory is laid out, because the pass introduces shader temporaries that
    * nir_lower_vars_to_ssa still has to promote. */
   /* Poly replays a GS in a hardware vertex shader. Keep native queries until
    * that split so the raster variant gets the graphics query ABI and Poly
    * cannot strip stores introduced by query lowering as API side effects.
    */
   /* A TES likewise has a hardware vertex variant and a CDM variant, so its
    * native queries are lowered per variant in hk_compile_nir().
    */
   /* A GS on the M5 software traversal waits for the split too: lowered
    * before it, the traversal loop is control flow Poly cannot delete, so an
    * atomic whose result only guards a query stays in the main kernel and
    * runs once more than the replayed invocation (hk_nir_lower_gs()).
    */
   if (nir->info.ray_queries > 0 &&
       !(dev->gen1_native_rq &&
         (nir->info.stage == MESA_SHADER_GEOMETRY ||
          nir->info.stage == MESA_SHADER_TESS_EVAL)) &&
       !(!dev->gen1_native_rq && dev->m5_native_as &&
         nir->info.stage == MESA_SHADER_GEOMETRY)) {
      lowered_complex = true;
      if(dev->gen1_native_rq) {
         NIR_PASS(_, nir, nir_opt_ray_queries);
         NIR_PASS(_, nir, nir_opt_ray_query_ranges);
         const struct agx_gen1_ray_query_layout layout =
            hk_gen1_ray_query_layout(dev, nir, next_stage_mask);
         if(!agx_nir_lower_gen1_ray_query(nir,&layout)) {
            mesa_loge("Gen1 native ray query: unsupported shape or operation");
            return;
         }
      } else if (dev->m5_native_as) {
         /* Sequential queries share one state before it is expanded. */
         NIR_PASS(_, nir, nir_opt_ray_queries);
         NIR_PASS(_, nir, nir_opt_ray_query_ranges);
         struct hk_m5_rt_hw_config m5_hw = {0};
         const struct hk_m5_rt_hw_config *m5_hw_ptr = NULL;
         if (nir->info.stage == MESA_SHADER_COMPUTE &&
             dev->m5_rt.enabled && dev->m5_as_table_va &&
             dev->m5_rt.as_table_uniform) {
            const struct hk_m5_rt *rt = &dev->m5_rt;
            m5_hw = (struct hk_m5_rt_hw_config){
               .scs_layout = rt->scs_layout,
               .cliques = rt->layout.cliques,
               .stacks_end = rt->stacks_end,
               .driver_end = rt->driver_end,
               .user_start = rt->user_start,
               .levels = rt->layout.levels,
               .user_B = rt->layout.user_B,
               .driver_B = rt->layout.driver_B,
            };
            m5_hw_ptr = &m5_hw;
         }
         NIR_PASS(_, nir, hk_nir_lower_m5_ray_queries, m5_hw_ptr);
      } else {
         NIR_PASS(_, nir, hk_nir_lower_ray_queries);
      }

      /* The pass replaces every ray-query variable with ordinary temporaries
       * and lowers every rq_* intrinsic, so the source count is now stale.
       * That is not cosmetic: the AGX3 backend refuses outright any shader
       * whose info.ray_queries is nonzero (`agx_compile.c:8610-8613`), and it
       * also derives uses_ray_traversal / ray_traversal_depth_nonzero from it
       * (`:8776-8781`).  Measured on the g17p drm-shim: an ordinary ray-query
       * compute pipeline already reaches agx_compile_shader_nir() with
       * ray_queries == 0 -- refreshed somewhere downstream of this call -- so
       * zeroing it here changes nothing for the path that measured 43/45 on
       * Neo.  The ray-tracing megakernel gets no such refresh, and without
       * this every ray query inside a ray-tracing-pipeline stage fails
       * creation with "AGX backend cannot encode compute shader for G17P". */
      nir->info.ray_queries = 0;
   }

   /* Deferred sparse-buffer guards leave global and storage-buffer I/O to
    * hk_lower_nir_post_sparse(), which bounds all buffer I/O once it is
    * explicit. */
   if (!defer_sparse_bda) {
      const bool need_pre_bounds_opt =
         !already_preprocessed || lowered_desc || lowered_global_io ||
         lowered_buf_io || lowered_complex;
      hk_lower_nir_buffer_bounds(dev, nir, rs, need_pre_bounds_opt,
                                 lowered_push_const);
   }

   bool lowered_shared_io = false;
   if (nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH) {
      NIR_PASS(lowered_shared_io, nir, nir_lower_vars_to_explicit_types,
               nir_var_mem_task_payload, shared_var_info);
      NIR_PASS(lowered_shared_io, nir, nir_lower_explicit_io,
               nir_var_mem_task_payload, nir_address_format_32bit_offset);
   }
   assert(nir->info.shared_size == 0);

   NIR_PASS(lowered_shared_io, nir, nir_lower_vars_to_explicit_types,
            nir_var_mem_shared, shared_var_info);
   NIR_PASS(lowered_shared_io, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0 &&
       !hk_nir_shared_memory_fully_initialized(nir)) {
      lowered_complex = true;
      /* Align everything up to 16B so we can write whole vec4s. */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

   /* G17P's f32interp names its coefficient with an immediate field. Apple's
    * native compiler therefore lowers a dynamically indexed fragment-input
    * array to direct interpolations and selection. Do the same while the I/O
    * is still represented by derefs, so each resulting interpolation keeps a
    * constant coefficient and no temporary array reaches scratch memory.
    * AGX2 retains its native indirect fragment-input path. */
   nir_variable_mode lower_indirect_modes = 0;
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      lower_indirect_modes |= nir_var_shader_out;

      if (agx_chip_agx3_path(dev->dev.chip))
         lower_indirect_modes |= nir_var_shader_in;
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      lower_indirect_modes |= nir_var_shader_in | nir_var_shader_out;
   }

   NIR_PASS(lowered_complex, nir, nir_lower_indirect_derefs_to_if_else_trees,
            lower_indirect_modes, UINT32_MAX);

   /* SPIR-V represents a fragment gl_Layer read as load_layer_id, and the
    * generic AGX options deliberately keep that system-value form for AGX2.
    * AGX3 reads the API fragment layer as a flat input: Apple's shaders consume the
    * raster layer through a flat coefficient. Convert the sysval back to a
    * shader input here, after the generic system-value lowering but before IO
    * lowering, so the regular varying linker builds the coefficient binding. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       agx_chip_agx3_path(dev->dev.chip)) {
      const nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .layer_id = true,
      };
      NIR_PASS(lowered_complex, nir, nir_lower_sysvals_to_varyings,
               &sysvals_to_varyings);
   }

   /* Tess levels are compact float arrays: nir_lower_io turns an indirect
    * element index into an IO offset counted in components, while poly's
    * TCS/TES buffer addressing counts IO offsets in slots. A control shader
    * writing gl_TessLevelOuter[gl_InvocationID] therefore stored levels 1/2
    * into other slots, left them zero and culled every patch. Make the
    * levels vectors so indexed accesses become per-component accesses. */
   if (agx_chip_hal300_path(dev->dev.chip) &&
       (nir->info.stage == MESA_SHADER_TESS_CTRL ||
        nir->info.stage == MESA_SHADER_TESS_EVAL))
      NIR_PASS(lowered_complex, nir, nir_lower_tess_level_array_vars_to_vec);

   /* Mesh outputs are per-vertex/per-primitive arrays, so a component
    * write such as gl_MeshVerticesEXT[i].gl_Position.y reaches here as an
    * array deref of a vector, which nir_lower_io would store to component
    * 0. Turn those into masked vector accesses first. */
   bool lowered_mesh_out = false;
   if (nir->info.stage == MESA_SHADER_MESH)
      NIR_PASS(lowered_mesh_out, nir, nir_lower_array_deref_of_vec,
               nir_var_shader_out, NULL,
               nir_lower_direct_array_deref_of_vec_load |
               nir_lower_indirect_array_deref_of_vec_load |
               nir_lower_direct_array_deref_of_vec_store |
               nir_lower_indirect_array_deref_of_vec_store);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   bool lowered_viewport = false;
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(lowered_viewport, nir, nir_shader_intrinsics_pass,
               lower_viewport_fs, nir_metadata_control_flow, NULL);
   }

   if (defer_min_lod || defer_sparse_bda)
      return;

   const bool lowered_io_only =
      lowered_desc || lowered_global_io || lowered_buf_io;
   const bool can_post_lower =
      already_preprocessed && !lowered_complex && !lowered_shared_io &&
      !lowered_viewport && !lowered_mesh_out &&
      (!lowered_io_only || !agx_nir_has_loop(nir));
   hk_lower_nir_post_tex(dev, nir, rs, false, true, can_post_lower);
}

static void
hk_lower_nir(struct hk_device *dev, nir_shader *nir,
             const struct vk_pipeline_robustness_state *rs, bool is_multiview,
             VkShaderStageFlags next_stage_mask, uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             enum hk_feature_key features)
{
   hk_lower_nir_ex(dev, nir, rs, is_multiview, next_stage_mask,
                   set_layout_count, set_layouts, features, false, false, NULL);
}

static bool
hk_queue_lacks_vertex_scratch(const struct agx_device *dev)
{
   return agx_chip_isa_encoding(dev->chip) == AGX_ISA_ENCODING_AGX2 &&
          (dev->params.features & DRM_ASAHI_FEATURE_SCHEDULED_QUEUES) &&
          !(dev->params.features & DRM_ASAHI_FEATURE_SCHEDULED_VERTEX_SCRATCH);
}

bool
hk_vertex_scratch_needs_compute(const struct agx_device *dev,
                                const struct hk_shader *shader)
{
   return shader->b.info.stage == MESA_SHADER_VERTEX &&
          (shader->b.info.scratch_size || shader->b.info.preamble_scratch_size) &&
          hk_queue_lacks_vertex_scratch(dev);
}

/* Free the duplicate CPU malloc() copy of shader code once the exact same
 * bytes live in a persistently CPU-mapped GPU code BO. */
static void
hk_shader_alias_bo_code(struct hk_shader *s)
{
   if (!s->code_ptr || !s->code_size || s->code_is_bo_mapped)
      return;

   const void *bo_code = NULL;
   if (s->bo && s->b.info.binary_size == s->code_size) {
      void *map = agx_bo_map(s->bo);
      if (map)
         bo_code = (const uint8_t *)map + s->bo_offset;
   } else if (s->only_linked && s->only_linked->b.bo && !s->linked.ht &&
              !s->info.uvs.relocatable &&
              s->info.stage != MESA_SHADER_FRAGMENT &&
              !s->b.info.agx3_uvs_reloc_count && s->b.info.main_offset == 0 &&
              s->b.info.main_size == s->code_size) {
      void *map = agx_bo_map(s->only_linked->b.bo);
      if (map)
         bo_code = (const uint8_t *)map + s->only_linked->b.entry_offset;
   }

   if (!bo_code)
      return;

   free((void *)s->code_ptr);
   s->code_ptr = bo_code;
   s->b.binary = (void *)bo_code;
   s->code_is_bo_mapped = true;
}

/* Report a failed executable-preamble upload, so the caller's error path
 * destroys the half-built shader instead of keeping one with preamble_addr
 * 0. */
static VkResult
hk_upload_shader(struct hk_device *dev, struct hk_shader *shader)
{
   /* API vertex and evaluation shaders have a compute variant. A geometry
    * shader's raster replay is itself a vertex program and cannot take that
    * route recursively. */
   if (shader->info.stage != MESA_SHADER_VERTEX &&
       shader->info.stage != MESA_SHADER_TESS_EVAL &&
       hk_vertex_scratch_needs_compute(&dev->dev, shader))
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "scheduled render queue cannot provide vertex scratch");

   /* Allocator addresses can be recycled after a shader is destroyed while
    * earlier commands still own an upload of its constants. Do not key those
    * uploads by a shader or malloc pointer. This is not serialized. */
   static uint64_t next_constant_data_id;
   if (shader->data_size && !shader->constant_data_id)
      shader->constant_data_id = p_atomic_inc_return(&next_constant_data_id);

   if (shader->b.info.has_preamble || shader->b.info.rodata.size_16) {
      /* TODO: Do we wnat to compact? Revisit when we rework prolog/epilogs. */
      size_t size = shader->b.info.binary_size;
      assert(size > 0);

      shader->bo = hk_code_alloc(dev, size, &shader->bo_offset);
      if (!shader->bo)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      memcpy((uint8_t *)agx_bo_map(shader->bo) + shader->bo_offset,
             shader->b.binary, size);
      agx_bo_assert_range(shader->bo, shader->bo_offset, size);
      shader->preamble_addr =
         hk_shader_code_va(shader) + shader->b.info.preamble_offset;
   }

   if (!shader->linked.ht) {
      /* If we only have a single variant, link now. */
      shader->only_linked = hk_fast_link_vertex(dev, shader, NULL, 0, 0);
      if (!shader->only_linked)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   if (shader->info.stage == MESA_SHADER_FRAGMENT) {
      agx_pack_fragment_face_2(&shader->frag_face, 0, &shader->b.info);
   }

   agx_pack(&shader->counts, COUNTS, cfg) {
      cfg.uniform_register_count = shader->b.info.push_count;
      cfg.preshader_register_count = shader->b.info.nr_preamble_gprs;
      cfg.sampler_state_register_count = agx_translate_sampler_state_count(
         shader->b.info.sampler_state_count, false);
      cfg.texture_state_register_count = shader->b.info.texture_state_count;
   }

   hk_shader_alias_bo_code(shader);

   return VK_SUCCESS;
}

DERIVE_HASH_TABLE(hk_fast_link_key_vs);
DERIVE_HASH_TABLE(hk_fast_link_key_fs);

static VkResult
hk_init_link_ht(struct hk_shader *shader, mesa_shader_stage sw_stage)
{
   simple_mtx_init(&shader->linked.lock, mtx_plain);

   bool multiple_variants =
      sw_stage == MESA_SHADER_VERTEX || sw_stage == MESA_SHADER_FRAGMENT;

   if (!multiple_variants)
      return VK_SUCCESS;

   if (sw_stage == MESA_SHADER_VERTEX)
      shader->linked.ht = hk_fast_link_key_vs_table_create(NULL);
   else
      shader->linked.ht = hk_fast_link_key_fs_table_create(NULL);

   return (shader->linked.ht == NULL) ? VK_ERROR_OUT_OF_HOST_MEMORY
                                      : VK_SUCCESS;
}

bool
hk_shader_ensure_link_ht_locked(struct hk_shader *shader)
{
   simple_mtx_assert_locked(&shader->linked.lock);

   if (shader->linked.ht)
      return true;
   if (!shader->linked.lazy_ht)
      return false;

   if (shader->info.stage == MESA_SHADER_VERTEX)
      shader->linked.ht = hk_fast_link_key_vs_table_create(NULL);
   else if (shader->info.stage == MESA_SHADER_FRAGMENT)
      shader->linked.ht = hk_fast_link_key_fs_table_create(NULL);
   else
      return false;

   if (shader->linked.ht)
      shader->linked.lazy_ht = false;
   return shader->linked.ht != NULL;
}

/* Sentinel load_preamble base emitted by hk_mesh_launch_index() before
 * hk_compile_nir_impl() knows the final root uniform offset, rewritten to
 * (root - 4) in lower_uniforms(). */
#define HK_MESH_LAUNCH_PREAMBLE_SENTINEL 0xfff0u

static bool
lower_uniforms(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   /* Root is first, descriptor sets follow immediately. */
   unsigned *root_ = data;
   unsigned root = *root_;
   unsigned sets = root + 4;

   if (intr->intrinsic == nir_intrinsic_load_preamble &&
       nir_intrinsic_base(intr) == HK_MESH_LAUNCH_PREAMBLE_SENTINEL) {
      assert(root >= 4);
      nir_intrinsic_set_base(intr, root - 4);
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      /* Change of units from sets to uniforms */
      nir_intrinsic_set_desc_set(intr,
                                 sets + (nir_intrinsic_desc_set(intr) * 4));
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_root_agx &&
       intr->intrinsic != nir_intrinsic_load_descriptor_set_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *rep;

   if (intr->intrinsic == nir_intrinsic_load_descriptor_set_agx) {
      unsigned s = nir_intrinsic_desc_set(intr);
      rep = nir_load_preamble(b, 1, 64, .base = sets + (4 * s));
   } else {
      rep = nir_load_preamble(b, 1, 64, .base = root);
   }

   nir_def_replace(&intr->def, rep);
   return true;
}

/* Divide a descriptor byte offset by the G17P PBE record size. Descriptor
 * layouts keep every storage PBE on a record boundary, and the offset is built
 * from the binding offset and stride, so it divides term by term. Rebuilding
 * the expression keeps an ordinary array index on the multiply-add the backend
 * already encodes instead of adding a run-time shift.
 */
static nir_def *
hk_g17p_pbe_record(nir_builder *b, nir_scalar s)
{
   const unsigned record_log2 = util_logbase2(HK_G17P_PBE_RECORD_SIZE);

   if (nir_scalar_is_const(s)) {
      const uint64_t v = nir_scalar_as_uint(s);
      return (v % HK_G17P_PBE_RECORD_SIZE) == 0
                ? nir_imm_int(b, v >> record_log2)
                : NULL;
   }

   if (!nir_scalar_is_alu(s))
      return NULL;

   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_imul && op != nir_op_amul &&
       op != nir_op_ishl)
      return NULL;
   nir_scalar x = nir_scalar_chase_alu_src(s, 0);
   nir_scalar y = nir_scalar_chase_alu_src(s, 1);

   switch (op) {
   case nir_op_iadd: {
      nir_def *x_record = hk_g17p_pbe_record(b, x);
      nir_def *y_record = x_record ? hk_g17p_pbe_record(b, y) : NULL;
      return y_record ? nir_iadd(b, x_record, y_record) : NULL;
   }

   case nir_op_imul:
   case nir_op_amul:
      if (nir_scalar_is_const(x))
         SWAP(x, y);
      if (!nir_scalar_is_const(y) ||
          (nir_scalar_as_uint(y) % HK_G17P_PBE_RECORD_SIZE) != 0)
         return NULL;
      return nir_build_alu2(b, op, nir_mov_scalar(b, x),
                            nir_imm_int(b, nir_scalar_as_uint(y) >>
                                           record_log2));

   case nir_op_ishl:
      if (!nir_scalar_is_const(y) || nir_scalar_as_uint(y) < record_log2)
         return NULL;
      return nir_ishl_imm(b, nir_mov_scalar(b, x),
                          nir_scalar_as_uint(y) - record_log2);

   default:
      return NULL;
   }
}

/* Honeykrisp names a storage image by the byte offset of its PBE in the
 * descriptor set. G17P's imgwci and imgwblk instead take a PBE heap from a
 * uniform and the index of a PBE record in that heap, so the set itself is
 * the heap and the store carries its record index.
 */
static bool
hk_g17p_lower_storage_records(nir_builder *b, nir_intrinsic_instr *intr,
                              UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_bindless_image_store &&
       intr->intrinsic != nir_intrinsic_bindless_image_store_block_agx)
      return false;

   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   assert(handle->intrinsic == nir_intrinsic_bindless_image_agx);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *record =
      hk_g17p_pbe_record(b, nir_get_scalar(handle->src[0].ssa, 0));
   if (!record) {
      record = nir_ushr_imm(b, handle->src[0].ssa,
                            util_logbase2(HK_G17P_PBE_RECORD_SIZE));
   }

   nir_src_rewrite(&intr->src[0],
                   nir_bindless_image_agx(
                      b, record, .desc_set = nir_intrinsic_desc_set(handle)));
   return true;
}

/* A first-provoking triangle fan stores the flat value in coefficient B;
 * every other supported topology stores it in C. agx_nir_lower_interpolation
 * introduces this intrinsic after descriptor lowering, so lower it to the
 * draw-root provoking selector here. The later G17P root-resource pass then
 * publishes the root pointer through the normal native uniform contract. */
static bool
hk_g17p_lower_is_first_fan(nir_builder *b, nir_intrinsic_instr *intr,
                           void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_is_first_fan_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   if (data) {
      nir_def_replace(&intr->def, nir_imm_false(b));
      return true;
   }
   const unsigned offset = hk_root_descriptor_offset(draw.provoking);
   nir_def *addr = nir_iadd(
      b, nir_load_root_agx(b), nir_imm_int64(b, offset));
   nir_def *provoking = nir_load_global_constant(
      b, 1, 16, addr, .align_mul = 2, .access = ACCESS_CAN_SPECULATE);
   nir_def_replace(&intr->def, nir_ieq_imm(b, provoking, 1));
   return true;
}


static bool
kill_psiz_write(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
      return false;

   if (nir_remove_sysval_output(intr, MESA_SHADER_FRAGMENT)) {
      b->shader->info.outputs_written &= ~VARYING_BIT_PSIZ;
   }

   return true;
}

static bool
hk_mesh_default_point_size(nir_builder *b, nir_intrinsic_instr *intr,
                           void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_per_vertex_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_store_per_vertex_output(b, nir_imm_float(b, 1.0), intr->src[1].ssa,
                               nir_imm_int(b, 0), .write_mask = 1,
                               .src_type = nir_type_float32,
                               .io_semantics = {
                                  .location = VARYING_SLOT_PSIZ,
                                  .num_slots = 1});
   b->shader->info.outputs_written |= VARYING_BIT_PSIZ;
   return true;
}

/* Whether a lowered store writes this varying slot. */
static bool
hk_store_writes_slot(const nir_intrinsic_instr *intr, gl_varying_slot slot)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_store_per_view_output:
      break;
   default:
      return false;
   }
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   return sem.location <= slot && slot < sem.location + sem.num_slots;
}

/* A fragment shader reading gl_Layer links that input to the layer word of
 * the mesh shader's UVS, and an M5 mesh shader that writes neither
 * gl_PrimitiveLayerEXT nor gl_ViewportIndex has no such word. A vertex shader
 * compiled without its fragment shader gets a zero layer output for that
 * reason (agx_nir_lower_default_layer()). Give an M5 mesh shader compiled
 * without its fragment shader the same: a zero layer for every vertex the
 * workgroup may output. The layer is the same for the whole workgroup, so it
 * takes the form hk_lower_multiview() gives the view index (vertex_layer in
 * agx_nir_lower_m5_mesh()): a vertex word, which keeps the shader's shared
 * vertices. A per-primitive layer would give every primitive private
 * vertices. The stores come first in main, where every invocation of the
 * workgroup executes them. A written viewport already exports a zero layer
 * word.
 *
 * Runs on lowered I/O, after nir_lower_io_to_scalar(), and returns whether
 * it added the stores.
 */
static bool
hk_m5_mesh_default_layer(nir_shader *nir)
{
   const unsigned verts = nir->info.mesh.max_vertices_out;
   const unsigned threads = nir->info.workgroup_size[0] *
                            nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];
   if (nir->info.stage != MESA_SHADER_MESH ||
       (nir->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ||
       nir->info.workgroup_size_variable || verts == 0 || threads == 0)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (hk_store_writes_slot(intr, VARYING_SLOT_LAYER) ||
             hk_store_writes_slot(intr, VARYING_SLOT_VIEWPORT))
            return false;
      }
   }

   /* Invocation i stores vertices i, i + threads, ... below verts. */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *lane = nir_load_local_invocation_index(&b);
   for (unsigned first = 0; first < verts; first += threads) {
      nir_def *vertex = nir_iadd_imm(&b, lane, first);
      nir_if *partial = NULL;
      if (first + threads > verts)
         partial = nir_push_if(&b, nir_ult_imm(&b, vertex, verts));
      /* nir_lower_io's form of a per-vertex gl_Layer store. */
      nir_store_per_vertex_output(&b, nir_imm_int(&b, 0), vertex,
                                  nir_imm_int(&b, 0), .base = 0, .range = 1,
                                  .write_mask = 1, .component = 0,
                                  .src_type = nir_type_uint32,
                                  .io_semantics = {
                                     .location = VARYING_SLOT_LAYER,
                                     .num_slots = 1});
      if (partial)
         nir_pop_if(&b, partial);
   }

   nir->info.outputs_written |= VARYING_BIT_LAYER;
   return nir_progress(true, impl, nir_metadata_none);
}

static bool
kill_mesh_triangle_psiz_write(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_per_vertex_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
      return false;

   nir_instr_remove(&intr->instr);
   b->shader->info.outputs_written &= ~VARYING_BIT_PSIZ;
   return true;
}

static bool
hk_nir_reads_intrinsic(const nir_shader *nir, nir_intrinsic_op op)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               return true;
         }
      }
   }

   return false;
}

static bool
hk_nir_uses_root(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_root_agx)
               return true;
         }
      }
   }

   return false;
}

/* The value of an integer offset built from immediates: the descriptor
 * lowering adds, scales and widens immediates without folding them. */
static bool
hk_nir_constant_offset(nir_scalar s, unsigned depth, uint64_t *value)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      *value = nir_scalar_as_uint(s);
      return true;
   }
   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_u2u32 && op != nir_op_u2u64 && op != nir_op_iadd &&
       op != nir_op_imul && op != nir_op_amul && op != nir_op_ishl)
      return false;
   uint64_t a, b = 0;
   if (!hk_nir_constant_offset(nir_scalar_chase_alu_src(s, 0), depth - 1, &a))
      return false;
   if (nir_op_infos[op].num_inputs == 2 &&
       !hk_nir_constant_offset(nir_scalar_chase_alu_src(s, 1), depth - 1, &b))
      return false;

   switch (op) {
   case nir_op_u2u32:
   case nir_op_u2u64:
      *value = a;
      break;
   case nir_op_iadd:
      *value = a + b;
      break;
   case nir_op_imul:
   case nir_op_amul:
      *value = a * b;
      break;
   case nir_op_ishl:
      *value = a << (b & (s.def->bit_size - 1));
      break;
   default:
      return false;
   }
   *value &= BITFIELD64_MASK(s.def->bit_size);
   return true;
}

/* The HK_ROOT_READS_* classes of the root bytes one use of load_root_agx can
 * read: an immediate offset loaded as is falls in the classes of its bytes,
 * with statically indexed dynamic_buffers[] slots recorded in *dynbuf_reads
 * instead of the opaque HK_ROOT_READS_DYNAMIC_BUFFERS bit; anything else could
 * read any byte. */
static uint8_t
hk_nir_root_use_reads(nir_src *use, uint64_t *dynbuf_reads,
                      uint64_t *push_reads, bool *cs_reads_group_count)
{
   const uint8_t any = HK_ROOT_READS_ADDRESS | HK_ROOT_READS_VERTEX_INPUT |
                       HK_ROOT_READS_DYNAMIC_BUFFERS | HK_ROOT_READS_PUSH;
   if (nir_src_is_if(use) ||
       nir_src_use_instr(use)->type != nir_instr_type_alu) {
      *push_reads = UINT64_MAX;
      *cs_reads_group_count = true;
      return any;
   }

   nir_alu_instr *add = nir_instr_as_alu(nir_src_use_instr(use));
   if (add->op != nir_op_iadd) {
      *push_reads = UINT64_MAX;
      *cs_reads_group_count = true;
      return any;
   }

   const unsigned other = use == &add->src[0].src ? 1 : 0;
   uint64_t offset;
   if (!hk_nir_constant_offset(nir_get_scalar(add->src[other].src.ssa,
                                              add->src[other].swizzle[0]),
                               8, &offset)) {
      *push_reads = UINT64_MAX;
      *cs_reads_group_count = true;
      return any;
   }

   const uint64_t push_start = hk_root_descriptor_offset(push);
   const uint64_t push_end = push_start + HK_MAX_PUSH_SIZE;
   static_assert(HK_MAX_PUSH_SIZE <= 64 * sizeof(uint32_t),
                 "agx3_push_read_dwords bitmask fits all push constant dwords");

   const uint64_t dyn_start = hk_root_descriptor_offset(dynamic_buffers);
   const uint64_t dyn_stride = sizeof(struct hk_buffer_address);
   const uint64_t dyn_end = dyn_start + HK_MAX_DYNAMIC_BUFFERS * dyn_stride;
   static_assert(HK_MAX_DYNAMIC_BUFFERS <= 64,
                 "agx3_dynbuf_reads bitmask fits all dynamic buffer slots");

   const uint64_t cs_gc_start = hk_root_descriptor_offset(cs.group_count_addr);
   const uint64_t cs_gc_end =
      cs_gc_start +
      sizeof(((struct hk_root_descriptor_table *)0)->cs.group_count_addr);

   uint8_t reads = 0;
   nir_foreach_use_including_if(load_use, &add->def) {
      if (nir_src_is_if(load_use) ||
          nir_src_use_instr(load_use)->type != nir_instr_type_intrinsic) {
         *push_reads = UINT64_MAX;
         *cs_reads_group_count = true;
         return any;
      }

      nir_intrinsic_instr *load =
         nir_instr_as_intrinsic(nir_src_use_instr(load_use));
      if ((load->intrinsic != nir_intrinsic_load_global_constant &&
           load->intrinsic != nir_intrinsic_load_global) ||
          load_use != &load->src[0]) {
         *push_reads = UINT64_MAX;
         *cs_reads_group_count = true;
         return any;
      }

      const uint64_t end =
         offset + load->def.num_components * load->def.bit_size / 8;
      if (offset < cs_gc_end && end > cs_gc_start)
         *cs_reads_group_count = true;
      uint8_t span_reads = hk_root_reads_of(offset, end);
      if (span_reads & HK_ROOT_READS_ADDRESS)
         *cs_reads_group_count = true;
      if (span_reads & HK_ROOT_READS_PUSH) {
         const uint64_t lo = MAX2(offset, push_start);
         const uint64_t hi = MIN2(end, push_end);
         if (hi > lo) {
            const unsigned first = (unsigned)((lo - push_start) >> 2);
            const unsigned last = (unsigned)((hi - 1 - push_start) >> 2);
            for (unsigned dw = first; dw <= last; ++dw)
               *push_reads |= BITFIELD64_BIT(dw);
         }
      }
      if (span_reads & HK_ROOT_READS_DYNAMIC_BUFFERS) {
         const uint64_t lo = MAX2(offset, dyn_start);
         const uint64_t hi = MIN2(end, dyn_end);
         if (hi > lo) {
            const unsigned first = (unsigned)((lo - dyn_start) / dyn_stride);
            const unsigned last = (unsigned)((hi - 1 - dyn_start) / dyn_stride);
            for (unsigned slot = first; slot <= last; ++slot)
               *dynbuf_reads |= BITFIELD64_BIT(slot);
         }
         span_reads &= ~HK_ROOT_READS_DYNAMIC_BUFFERS;
      }
      reads |= span_reads;
   }
   return reads;
}

/* hk_shader_info::agx3_root_reads, agx3_dynbuf_reads and agx3_push_read_dwords,
 * gathered where hk_nir_uses_root() is. */
static uint8_t
hk_nir_root_reads(const nir_shader *nir, uint64_t *dynbuf_reads_out,
                  uint64_t *push_reads_out, bool *cs_reads_group_count_out)
{
   uint8_t reads = 0;
   uint64_t dynbuf_reads = 0;
   uint64_t push_reads = 0;
   bool cs_reads_group_count = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_root_agx)
               continue;

            nir_foreach_use_including_if(use,
                                         &nir_instr_as_intrinsic(instr)->def)
               reads |= hk_nir_root_use_reads(use, &dynbuf_reads, &push_reads,
                                              &cs_reads_group_count);
         }
      }
   }

   *dynbuf_reads_out = dynbuf_reads;
   *push_reads_out = push_reads;
   if (cs_reads_group_count_out)
      *cs_reads_group_count_out = cs_reads_group_count;
   return reads;
}

/* The layer and viewport index each occupy a 16-bit half of the shared UVS
 * scalar. Apple's G17P compiler saturates a wider index into its half rather
 * than truncating it: every vertex program writing render_target_array_index
 * or viewport_array_index from a value that may exceed 16 bits carries one
 * isel, identical to the one it emits for an explicit min(value, 0xffff),
 * which it drops once the value is known to fit (value & 0xffff). metal-nt
 * -arch applegpu_g17p, layer = vid: 02012e030502; layer = min(vid, 0xffff):
 * the same single 02012e030502; layer = vid & 0xffff: no isel. */
static bool
hk_g17p_saturate_layer_viewport(nir_builder *b, nir_intrinsic_instr *intr,
                                UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const unsigned location = nir_intrinsic_io_semantics(intr).location;
   nir_def *value = intr->src[0].ssa;
   if ((location != VARYING_SLOT_LAYER && location != VARYING_SLOT_VIEWPORT) ||
       value->bit_size <= 16)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0],
                   nir_umin(b, value, nir_imm_intN_t(b, 0xffff,
                                                     value->bit_size)));
   return true;
}

static bool
hk_nir_is_base_instance_load(const nir_intrinsic_instr *intr,
                             unsigned base_instance_uniform)
{
   return intr->intrinsic == nir_intrinsic_load_base_instance ||
          (intr->intrinsic == nir_intrinsic_load_preamble &&
           nir_intrinsic_base(intr) == base_instance_uniform &&
           intr->def.num_components == 1 && intr->def.bit_size == 32);
}

static bool
hk_nir_is_instance_index_add(nir_def *def, bool expect_instance_id,
                             unsigned base_instance_uniform)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;

      const nir_instr *parent = nir_src_use_instr(src);
      if (parent->type != nir_instr_type_alu)
         return false;

      const nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op != nir_op_iadd || alu->def.num_components != 1 ||
          alu->def.bit_size != 32)
         return false;

      const unsigned idx =
         src == &alu->src[0].src ? 0u : (src == &alu->src[1].src ? 1u : 2u);
      if (idx >= 2u)
         return false;

      const nir_alu_src *other = &alu->src[1u - idx];
      const nir_instr *other_parent = nir_def_instr(other->src.ssa);
      if (other_parent->type != nir_instr_type_intrinsic)
         return false;

      const nir_intrinsic_instr *other_intr =
         nir_instr_as_intrinsic(other_parent);
      if (expect_instance_id) {
         if (other_intr->intrinsic != nir_intrinsic_load_instance_id)
            return false;
      } else {
         if (!hk_nir_is_base_instance_load(other_intr, base_instance_uniform))
            return false;
      }
   }

   return true;
}

static bool
hk_nir_vs_instance_index_only(nir_shader *nir, unsigned base_instance_uniform,
                              unsigned draw_id_uniform)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_draw_id:
            return false;
         case nir_intrinsic_load_base_instance:
            if (!hk_nir_is_instance_index_add(&intr->def, true,
                                              base_instance_uniform))
               return false;
            break;
         case nir_intrinsic_load_instance_id:
            if (!hk_nir_is_instance_index_add(&intr->def, false,
                                              base_instance_uniform))
               return false;
            break;
         case nir_intrinsic_load_preamble: {
            const unsigned start = nir_intrinsic_base(intr);
            const unsigned halves =
               (intr->def.num_components * intr->def.bit_size + 15u) / 16u;
            const unsigned end = start + halves;
            if (start < draw_id_uniform + 2u && end > draw_id_uniform)
               return false;
            if (start < base_instance_uniform + 2u &&
                end > base_instance_uniform) {
               if (!hk_nir_is_base_instance_load(intr, base_instance_uniform) ||
                   !hk_nir_is_instance_index_add(&intr->def, true,
                                                 base_instance_uniform))
                  return false;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   return true;
}

static void
hk_lower_hw_vs(struct hk_device *dev, nir_shader *nir, struct hk_shader *shader,
               bool kill_psiz, bool layer_as_varying, bool default_layer,
               bool clip_m1_1, int layer_zero_root_offset)
{
   /* Point size must be clamped, excessively large points don't render
    * properly on G13.
    *
    * Must be synced with pointSizeRange.
    */
   NIR_PASS(_, nir, nir_lower_point_size, 1.0f, 511.95f);

   if (kill_psiz) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, kill_psiz_write,
               nir_metadata_control_flow, NULL);
   }

   if (clip_m1_1)
      NIR_PASS(_, nir, agx_nir_lower_clip_m1_1);

   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, nir, agx_nir_lower_cull_distance_vs);

   /* Hardware rasterizer Layer defaults to 0 when the last pre-rasterization
    * stage does not explicitly write Layer and is not viewport-relative.
    * Native AGX3 fragment Layer reads additionally require a flat varying. */
   shader->info.default_layer_zero =
      !nir->info.layer_viewport_relative &&
      !(nir->info.outputs_written & VARYING_BIT_LAYER);
   if (layer_as_varying && default_layer)
      NIR_PASS(_, nir, agx_nir_lower_default_layer);

   /* On G17P a vertex shader that stores a varying at a UVS index it loaded
    * at run time can have the varying land in the wrong place while another
    * context renders, so a shader compiled without its fragment shader writes
    * each varying at a constant index that linking relocates.
    */
   NIR_PASS(_, nir, agx_nir_lower_uvs, &shader->info.uvs,
            layer_as_varying, dev->dev.chip == AGX_CHIP_G17P,
            layer_zero_root_offset);
}

/* G17P unrolls per-sample fragment execution for a pipeline that fixes two or
 * four samples. Every sample's colours, depth and stencil need their own
 * export registers inside the register file.
 *
 * The fragment ABI gives each colour location a four-component slot, and the
 * unroll repeats the whole set once per sample, so eight two-component
 * targets at four samples ask for 276 halves of a 192-half file -- 128 of
 * them for components the shader never writes. Pack the exports by what each
 * location actually writes and the same fragment needs 148, which is what
 * lets it run per sample at all. hk_compile_nir() lays out the same thing
 * from the link info once the split has recorded it exactly.
 */
static unsigned
hk_native_fs_samples(enum agx_chip chip, const struct hk_fs_key *key)
{
   return agx_chip_hal300_path(chip) ? key->m5_position_samples
                                     : key->g17p_samples;
}

static unsigned
hk_native_fs_registers(enum agx_chip chip)
{
   return agx_chip_hal300_path(chip) ? AGX_NUM_REGS : AGX3B_NUM_REGS;
}

static bool
hk_native_sample_shading_supported(const nir_shader *nir,
                               const struct hk_fs_key *key, enum agx_chip chip)
{
   const unsigned samples = hk_native_fs_samples(chip, key);
   if (samples != 2 && samples != 4 &&
       !(agx_chip_g17_m5(chip) && samples == 8))
      return false;

   uint8_t locations =
      (nir->info.outputs_written >> FRAG_RESULT_DATA0) & BITFIELD_MASK(8);
   if (nir->info.fs.color_is_dual_source)
      locations |= BITFIELD_BIT(1);

   uint8_t gathered = 0, size_32 = 0;
   uint32_t comps = 0;
   agx_nir_gather_fs_colour_exports(nir, &gathered, &size_32, &comps);

   /* Charge a location the gather did not see the ABI's whole slot, so this
    * never admits a shader the exact layout would not fit. */
   u_foreach_bit(loc, (unsigned)(locations & ~gathered)) {
      comps |= 0xfu << (4 * loc);
      size_32 |= BITFIELD_BIT(loc);
   }

   struct agx_g17p_colour_layout layout;

   agx_g17p_colour_layout_init(&layout, locations, size_32, comps, false);
   if (agx_g17p_sample_exports_end(&layout, samples) <=
       hk_native_fs_registers(chip))
      return true;

   agx_g17p_colour_layout_init(&layout, locations, size_32, comps, true);
   return agx_g17p_sample_exports_end(&layout, samples) <=
          hk_native_fs_registers(chip) ||
          (agx_chip_g17_m5(chip) && samples == 8);
}

static void
hk_g17p_vertex_compile_info_init(const struct hk_shader *shader,
                                 bool constant_program_allowed,
                                 struct hk_agx3_g17p_vertex_compile_info *info)
{
   *info = (struct hk_agx3_g17p_vertex_compile_info){
      .hardware_vertex = shader->b.info.stage == MESA_SHADER_VERTEX,
      .has_preamble = shader->b.info.has_preamble,
      .constant_program_allowed = constant_program_allowed,
      .preamble_staging_known = shader->b.info.agx3_preamble_staging_known,
      .preamble_staging_halfs = shader->b.info.agx3_preamble_staging_halfs,
      .nr_preamble_gprs = shader->b.info.nr_preamble_gprs,
      .preamble_scratch_size = shader->b.info.preamble_scratch_size,
      .uvs_written = shader->info.uvs.written,
      .position_off = shader->info.uvs.group_offs[UVS_POSITION],
      .varyings_off = shader->info.uvs.group_offs[UVS_VARYINGS],
      .psiz_off = shader->info.uvs.group_offs[UVS_PSIZ],
      .layer_viewport_off = shader->info.uvs.group_offs[UVS_LAYER_VIEWPORT],
      .clip_off = shader->info.uvs.group_offs[UVS_CLIP_DIST],
      .uvs_size = shader->info.uvs.size,
      .user_size = shader->info.uvs.user_size,
   };
}

static void
hk_shader_init_vdm_no_cprog(enum agx_chip chip, struct hk_shader *shader)
{
   memset(&shader->agx3_vdm_state_update_no_cprog, 0,
          sizeof(shader->agx3_vdm_state_update_no_cprog));
   if (!agx_chip_agx3_path(chip) || chip == AGX_CHIP_G18G ||
       shader->b.info.stage != MESA_SHADER_VERTEX ||
       !shader->b.info.agx3_preamble_hoistable)
      return;

   struct hk_agx3_g17p_vertex_compile_info compiler_info;
   hk_g17p_vertex_compile_info_init(shader, false, &compiler_info);
   compiler_info.has_preamble = false;
   compiler_info.nr_preamble_gprs = 0;
   compiler_info.preamble_scratch_size = 0;
   compiler_info.preamble_staging_known = false;
   compiler_info.preamble_staging_halfs = 0;
   hk_agx3_g17p_vertex_program_info(chip, &compiler_info,
                                    &shader->agx3_vdm_state_update_no_cprog);
}

static void
hk_shader_save_preamble_nir(struct hk_shader *shader, nir_shader *vs_nir)
{
   nir_function_impl *src_preamble = nir_shader_get_preamble(vs_nir);
   if (!src_preamble)
      return;

   const unsigned root_uniform = shader->info.agx3_root_uniform;
   const unsigned out_start = shader->b.info.agx3_preamble_out_start_half;
   const unsigned out_size = shader->b.info.agx3_preamble_out_size_halfs;
   if (!out_size)
      return;

   nir_shader *pre =
      nir_shader_create(NULL, MESA_SHADER_COMPUTE, &agx_nir_options);
   if (!pre)
      return;

   pre->info.internal = true;
   pre->info.io_lowered = true;
   pre->info.workgroup_size[0] = 1;
   pre->info.workgroup_size[1] = 1;
   pre->info.workgroup_size[2] = 1;

   nir_function *entry = nir_function_create(pre, "main");
   entry->is_entrypoint = true;
   nir_function_impl *impl = nir_function_impl_clone(pre, src_preamble);
   nir_function_set_impl(entry, impl);

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *root_ptr =
      nir_load_preamble(&b, 1, 64, .base = AGX_ABI_AGX3_PRECOMP_ARG_HALFS);
   nir_def *out_ptr =
      nir_load_preamble(&b, 1, 64, .base = AGX_ABI_AGX3_PRECOMP_ARG_HALFS + 4);
   nir_instr *root_instr = nir_def_instr(root_ptr);
   nir_instr *out_instr = nir_def_instr(out_ptr);

   bool ok = true;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr == root_instr || instr == out_instr ||
             instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_preamble) {
            unsigned base = nir_intrinsic_base(intr);
            unsigned bit_size = intr->def.bit_size;
            unsigned comps = intr->def.num_components;
            if (!shader->info.agx3_uses_root || base < root_uniform) {
               ok = false;
               break;
            }
            unsigned off = base - root_uniform;
            b.cursor = nir_before_instr(instr);
            nir_def *repl = NULL;
            if (off == 0 && bit_size == 64 && comps == 1) {
               repl = root_ptr;
            } else if (off == 0 && bit_size == 32 && comps == 1) {
               repl = nir_unpack_64_2x32_split_x(&b, root_ptr);
            } else if (off == 2 && bit_size == 32 && comps == 1) {
               repl = nir_unpack_64_2x32_split_y(&b, root_ptr);
            } else if (off == 0 && bit_size == 32 && comps == 2) {
               repl = nir_unpack_64_2x32(&b, root_ptr);
            } else {
               ok = false;
               break;
            }
            nir_def_rewrite_uses(&intr->def, repl);
            nir_instr_remove(instr);
         } else if (intr->intrinsic == nir_intrinsic_store_preamble) {
            unsigned base = nir_intrinsic_base(intr);
            nir_def *val = intr->src[0].ssa;
            unsigned halves =
               val->num_components * DIV_ROUND_UP(val->bit_size, 16);
            if (base < out_start || base - out_start + halves > out_size) {
               ok = false;
               break;
            }
            b.cursor = nir_before_instr(instr);
            unsigned off_B = (base - out_start) * 2u;
            nir_def *addr = off_B ? nir_iadd_imm(&b, out_ptr, off_B) : out_ptr;
            unsigned align_mul = (val->bit_size == 64 && (off_B % 8u) == 0) ? 8u
                               : ((off_B % 4u) == 0) ? 4u : 2u;
            nir_store_global(&b, val, addr,
                             .write_mask =
                                nir_component_mask(val->num_components),
                             .align_mul = align_mul);
            nir_instr_remove(instr);
         }
      }
      if (!ok)
         break;
   }

   if (ok) {
      nir_progress(true, impl, nir_metadata_control_flow);
      nir_shader_gather_info(pre, impl);
      nir_validate_shader(pre, "hoisted AGX3 vertex preamble");
      struct blob blob;
      blob_init(&blob);
      nir_serialize(&blob, pre, false);
      if (!blob.out_of_memory && blob.size > 0) {
         shader->preamble_nir = malloc(blob.size);
         if (shader->preamble_nir) {
            memcpy(shader->preamble_nir, blob.data, blob.size);
            shader->preamble_nir_size = blob.size;
         }
      }
      blob_finish(&blob);
   }

   ralloc_free(pre);
}

/*
 * Compile a G17P hardware vertex program with its native constant program.
 * The compiler hoists uniform-only work into the preamble (nothing, for a
 * shader without any) and the launch runs it once per draw.
 *
 * A preamble outside the bounded native protocol -- a CProg that spills
 * beyond its imported-input TPS frame, a texture/sampler state register, or
 * TI resources the VertexProgramVariant cannot encode -- is not launchable.
 * Such a shader is reported loudly and compiled without the preamble instead
 * of failing pipeline creation; every occurrence is a protocol gap to close,
 * not an alternative path (the bench corpus hits none). The compile uses a
 * clone so that guard keeps the original NIR. On success the clone replaces
 * `*nir`; otherwise `shader->b` is cleared and `*nir` is untouched.
 */
static bool
hk_g17p_compile_vs_cprog(struct hk_device *dev, nir_shader **nir,
                         const struct agx_shader_key *key,
                         struct hk_shader *shader)
{
   nir_shader *attempt = nir_shader_clone(NULL, *nir);
   if (!attempt)
      return false;

   struct agx_shader_key cprog_key = *key;
   cprog_key.no_preamble = false;
   cprog_key.agx3_native_cprog = true;

   const char *declined = "compile";
   if (agx_compile_shader_nir(attempt, &cprog_key, &shader->b)) {
      const struct agx_shader_info *info = &shader->b.info;
      struct hk_agx3_g17p_vertex_compile_info compiler_info;
      struct agx_vdm_state_update_program_info program = {0};
      hk_g17p_vertex_compile_info_init(shader, true, &compiler_info);

      if (!info->has_preamble)
         declined = NULL;
      else if (!hk_g17p_native_cprog_qualified(info))
         declined = "cprog-shape";
      else if (info->texture_state_count != 0 || info->uses_sampler_heap ||
               (info->sampler_state_count != 0 &&
                !(shader->info.agx3_indexed_sampler_valid &&
                  info->sampler_state_count == 1)))
         declined = "texture-state";
      else if (!hk_agx3_g17p_vertex_program_info(dev->dev.chip,
                                                 &compiler_info, &program))
         declined = "vdm-state";
      else
         declined = NULL;

      if (agx_get_compiler_debug() & AGX_DBG_SHADERDB) {
         fprintf(stderr,
                 "HK G17P VS CProg: %s%s preamble=%uB inputs=%u tps=%uB "
                 "gprs=%u staging=%u uniforms=%u main=%uB state=%u/%u\n",
                 declined ? "declined:"
                 : info->has_preamble ? "admitted" : "none",
                 declined ? declined : "",
                 info->preamble_size, info->agx3_preamble_inputs.count,
                 info->preamble_scratch_size, info->nr_preamble_gprs,
                 info->agx3_preamble_staging_halfs, info->push_count,
                 info->main_size,
                 program.template_info.raw_state_load_count_12,
                 program.template_info.raw_state_load_count_18);
      }

      if (!declined) {
         ralloc_free(*nir);
         *nir = attempt;
         return true;
      }

      mesa_loge("G17P vertex constant program not launchable (%s): "
                "preamble=%uB tps=%uB inputs=%uB gprs=%u staging_known=%u "
                "textures=%u samplers=%u; compiling without it",
                declined, info->preamble_size, info->preamble_scratch_size,
                info->agx3_preamble_inputs.storage_bytes,
                info->nr_preamble_gprs, info->agx3_preamble_staging_known,
                info->texture_state_count, info->sampler_state_count);
      free(shader->b.binary);
   } else {
      if (agx_get_compiler_debug() & AGX_DBG_SHADERDB)
         fprintf(stderr, "HK G17P VS CProg: declined:%s\n", declined);
      mesa_loge("G17P vertex constant program failed to compile (%s); "
                "compiling without it", agx_last_compile_refusal());
   }

   memset(&shader->b, 0, sizeof(shader->b));
   ralloc_free(attempt);
   return false;
}

/*
 * An M5 hardware vertex shader on a kernel with render stage prefixes
 * (hk_m5_vs_cprog_beside_main_tps()): compile a clone without the vertex
 * constant program, as such a kernel otherwise does. When that main body
 * uses TPS (spills or scratch), the shader already has vertex TPS, so compile
 * it again with the constant program through hk_g17p_compile_vs_cprog() and
 * keep that compile unless its main body needs more TPS. *vs_cprog reports
 * which was kept.
 *
 * Returns true with `shader->b` and `*nir` set to the kept compile. Returns
 * false, with `shader->b` cleared and `*nir` untouched, only when the clone
 * did not compile; the caller then compiles `*nir` itself and reports why.
 */
static bool
hk_m5_compile_vs_cprog_beside_main_tps(struct hk_device *dev, nir_shader **nir,
                                       const struct agx_shader_key *key,
                                       struct hk_shader *shader, bool *vs_cprog)
{
   nir_shader *plain = nir_shader_clone(NULL, *nir);
   if (!plain)
      return false;

   struct agx_shader_key plain_key = *key;
   if (!agx_compile_shader_nir(plain, &plain_key, &shader->b)) {
      memset(&shader->b, 0, sizeof(shader->b));
      ralloc_free(plain);
      return false;
   }

   const unsigned plain_tps_B =
      MAX2(shader->b.info.scratch_size,
           shader->b.info.agx3_spectpr_scratch_size);
   if (!plain_tps_B) {
      ralloc_free(*nir);
      *nir = plain;
      *vs_cprog = false;
      return true;
   }

   const struct agx_shader_part plain_part = shader->b;
   memset(&shader->b, 0, sizeof(shader->b));
   if (hk_g17p_compile_vs_cprog(dev, nir, key, shader) &&
       MAX2(shader->b.info.scratch_size,
            shader->b.info.agx3_spectpr_scratch_size) <= plain_tps_B) {
      free(plain_part.binary);
      ralloc_free(plain);
      *vs_cprog = true;
      return true;
   }

   /* hk_g17p_compile_vs_cprog() either declined (shader->b cleared, *nir
    * untouched) or kept a compile that needs more TPS; keep the plain one. */
   free(shader->b.binary);
   shader->b = plain_part;
   ralloc_free(*nir);
   *nir = plain;
   *vs_cprog = false;
   return true;
}

/*
 * The fragment constant program (formed when a fragment reads
 * descriptor-backed memory it can hoist) is launched by the same bounded
 * native protocol as the vertex one, and hk_g17p_basic_graphics_program_
 * supported() refuses every draw of a fragment whose preamble falls outside
 * it -- a CProg that spills beyond its imported-input TPS frame above all.
 * Decide that once, here, exactly as hk_g17p_compile_vs_cprog() does for the
 * vertex stage: compile a clone with the constant program and keep it only
 * when it is launchable; otherwise build the fragment the way a
 * push-constant-only fragment is built (no preamble). A shader whose
 * constant program does not compile at all (an
 * unencodable preamble instruction) takes the same route.
 *
 * On success the clone replaces `*nir`. Otherwise `shader->b` is cleared,
 * `*nir` is untouched and `key` (and the monolithic relink key) no longer
 * asks for a preamble.
 */
static bool
hk_g17p_compile_fs_cprog(nir_shader **nir, struct agx_shader_key *key,
                         struct hk_shader *shader, struct blob *mono_blob)
{
   nir_shader *attempt = nir_shader_clone(NULL, *nir);
   if (!attempt)
      return false;

   const char *declined = "compile";
   if (agx_compile_shader_nir_capture(attempt, key, &shader->b, mono_blob)) {
      const struct agx_shader_info *info = &shader->b.info;
      if (!info->has_preamble || hk_g17p_native_cprog_qualified(info)) {
         ralloc_free(*nir);
         *nir = attempt;
         return true;
      }

      declined = "cprog-shape";
      mesa_logw("G17P fragment constant program not launchable (%s): "
                "preamble=%uB tps=%uB inputs=%uB gprs=%u staging_known=%u; "
                "compiling without it",
                declined, info->preamble_size, info->preamble_scratch_size,
                info->agx3_preamble_inputs.storage_bytes,
                info->nr_preamble_gprs, info->agx3_preamble_staging_known);
      free(shader->b.binary);
   } else {
      mesa_logw("G17P fragment constant program failed to compile (%s); "
                "compiling without it", agx_last_compile_refusal());
   }

   if (mono_blob)
      mono_blob->size = 0;

   memset(&shader->b, 0, sizeof(shader->b));
   ralloc_free(attempt);

   key->no_preamble = true;
   key->g17p_native_uniforms = false;
   if (shader->g17p_mono_nir) {
      shader->g17p_mono_key.no_preamble = true;
      shader->g17p_mono_key.g17p_native_uniforms = false;
   }
   return false;
}

/* This deliberately accepts only direct constant-offset push loads. The root
 * access set is unchanged when their arithmetic moves into a constant program. */
static bool
hk_push_colour_load(const nir_intrinsic_instr *load)
{
   if (load->intrinsic != nir_intrinsic_load_global_constant ||
       load->def.bit_size != 32 || load->def.num_components > 4)
      return false;

   nir_scalar address = nir_scalar_chase_movs(nir_get_scalar(load->src[0].ssa, 0));
   if (!nir_scalar_is_alu(address) || nir_scalar_alu_op(address) != nir_op_iadd)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar root = nir_scalar_chase_movs(nir_scalar_chase_alu_src(address, i));
      uint64_t offset;
      if (nir_def_instr(root.def)->type != nir_instr_type_intrinsic ||
          !hk_nir_constant_offset(nir_scalar_chase_alu_src(address, 1 - i),
                                  8, &offset))
         continue;
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(root.def));
      const uint64_t start = hk_root_descriptor_offset(push);
      if (intr->intrinsic == nir_intrinsic_load_preamble &&
          intr->def.bit_size == 64 && intr->def.num_components == 1 &&
          nir_intrinsic_base(intr) == AGX_ABI_FUNI_ROOT && offset >= start &&
          offset - start <= HK_MAX_PUSH_SIZE &&
          load->def.num_components * 4 <= HK_MAX_PUSH_SIZE - (offset - start))
         return true;
   }
   return false;
}

/* Keep straight-line uniform RT0 exports without descriptors or hidden effects.
 * The clone retains the original clamps and floating-point controls. */
static bool
hk_uniform_colour(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || nir->info.internal ||
       nir->info.writes_memory || nir->info.fs.uses_discard ||
       nir->info.fs.uses_sample_shading || nir->info.fs.early_fragment_tests ||
       nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0) ||
       nir->info.num_ubos || nir->info.num_ssbos || nir->info.num_textures ||
       nir->info.num_images)
      return false;

   nir_divergence_analysis(nir);
   unsigned blocks = 0, exports = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      if (++blocks != 1)
         return false;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const)
            continue;
         if (instr->type != nir_instr_type_intrinsic)
            return false;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_export_agx:
            if (intr->src[0].ssa->divergent)
               return false;
            exports++;
            break;
         case nir_intrinsic_load_preamble:
            if (intr->def.bit_size != 64 || intr->def.num_components != 1 ||
                nir_intrinsic_base(intr) != AGX_ABI_FUNI_ROOT)
               return false;
            break;
         case nir_intrinsic_load_global_constant:
            if (!hk_push_colour_load(intr))
               return false;
            break;
         default:
            return false;
         }
      }
   }
   return exports != 0;
}

/* Whether any set layout is a descriptor-buffer layout. */
static bool
hk_set_layouts_use_buffers(uint32_t set_layout_count,
                           struct vk_descriptor_set_layout *const *set_layouts)
{
   for (unsigned s = 0; set_layouts && s < set_layout_count; ++s) {
      if (set_layouts[s] &&
          (set_layouts[s]->flags &
           (VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT)))
         return true;
   }
   return false;
}

/* The descriptor sets whose buffer descriptors a draw's launch may copy
 * from when it is recorded (AGX3_UNIFORM_DMA_BUFFER): sets no binding of
 * which may be updated after it is bound or while a command buffer using it
 * is pending. Push descriptor sets are recorded too; descriptor buffers can
 * change until the commands execute. */
static uint8_t
hk_static_set_mask(uint32_t set_layout_count,
                   struct vk_descriptor_set_layout *const *set_layouts)
{
   const VkDescriptorBindingFlags late =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   uint8_t mask = 0;
   for (unsigned s = 0; s < MIN2(set_layout_count, 8); ++s) {
      if (!set_layouts || !set_layouts[s] ||
          (set_layouts[s]->flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))
         continue;
      if ((set_layouts[s]->flags &
           (VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT)) &&
          !(set_layouts[s]->flags &
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR))
         continue;

      const struct hk_descriptor_set_layout *layout =
         vk_to_hk_descriptor_set_layout(set_layouts[s]);
      bool fixed = true;
      for (unsigned b = 0; b < layout->binding_count; ++b)
         fixed &= !(layout->binding[b].flags & late);
      if (fixed)
         mask |= BITFIELD_BIT(s);
   }
   return mask;
}

/* Bindless (descriptor-heap) samples leave num_textures at zero, yet their
 * descriptor reads are exactly the per-draw work a constant program hoists. */
static bool
hk_nir_has_tex(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               return true;
         }
      }
   }
   return false;
}

static bool
hk_fold_tests_zs(nir_builder *b, nir_intrinsic_instr *intr,
                 UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_imm_intN_t(b, UINT16_MAX, intr->def.bit_size));
   return true;
}

/* Whether a function writes external memory, by the predicate
 * nir_shader_gather_info uses, following any remaining direct calls. */
static bool
hk_nir_function_writes_external_memory(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_intrinsic_writes_external_memory(nir_instr_as_intrinsic(instr)))
            return true;
         if (instr->type == nir_instr_type_call) {
            nir_function *callee = nir_instr_as_call(instr)->callee;
            if (callee->impl &&
                hk_nir_function_writes_external_memory(callee->impl))
               return true;
         }
      }
   }
   return false;
}

/* Transform feedback counts as a write before its buffer-store lowering. */
static bool
hk_shader_writes_external_memory(nir_shader *nir)
{
   return nir->info.has_transform_feedback_varyings ||
          hk_nir_function_writes_external_memory(nir_shader_get_entrypoint(nir));
}

/* Whether a shader accesses image texel data: a texture instruction other
 * than a size or sample-count query, or any image intrinsic other than those
 * queries. Bindless handles count, so the answer holds for any descriptor. */
static bool
hk_shader_reads_images(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               const nir_texop op = nir_instr_as_tex(instr)->op;
               if (op != nir_texop_txs && op != nir_texop_query_levels &&
                   op != nir_texop_texture_samples)
                  return true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               const char *name = nir_intrinsic_infos[
                  nir_instr_as_intrinsic(instr)->intrinsic].name;
               if (strstr(name, "image") && !strstr(name, "_size") &&
                   !strstr(name, "_samples") && !strstr(name, "descriptor"))
                  return true;
            }
         }
      }
   }
   return false;
}

/* Whether a shader may write or atomically modify image texel data (PBE stores
 * or image atomics/texel-address ops). Read-only texture/image loads and
 * size/sample/descriptor queries return false. */
static bool
hk_shader_writes_images(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const char *name = nir_intrinsic_infos[
               nir_instr_as_intrinsic(instr)->intrinsic].name;
            if (!strstr(name, "image"))
               continue;
            if (strstr(name, "_size") || strstr(name, "_samples") ||
                strstr(name, "descriptor") || strstr(name, "_load") ||
                !strcmp(name, "bindless_image_agx"))
               continue;
            return true;
         }
      }
   }
   return false;
}

/* Whether a fragment shader may leave a covered pixel unwritten: it discards,
 * demotes, terminates or writes the sample mask. */
static bool
hk_fs_may_kill(const nir_shader *fs)
{
   nir_foreach_function_impl(impl, fs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_demote_samples:
               return true;
            case nir_intrinsic_store_output:
               if (nir_intrinsic_io_semantics(intr).location ==
                   FRAG_RESULT_SAMPLE_MASK)
                  return true;
               break;
            default:
               break;
            }
         }
      }
   }
   return false;
}

/* The clip-space position a vertex shader stores for vertex k of a direct
 * draw that starts at vertex 0 and instance 0, when it is a constant once the
 * vertex index is: written once, at the top level of the shader, every
 * component by a constant. */
static bool
hk_vs_constant_position(const nir_shader *vs, unsigned k, float pos[4])
{
   nir_shader *s = nir_shader_clone(NULL, vs);
   /* The shader as the front end produced it: system values still read from
    * the draw, outputs possibly still variables (io_lowered is set before the
    * outputs are). Lowering what is already lowered changes nothing. */
   NIR_PASS(_, s, nir_lower_system_values);
   NIR_PASS(_, s, nir_lower_io, nir_var_shader_out, glsl_type_size, 0);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);

   /* Substitute the draw's system values. */
   nir_foreach_function_impl(fimpl, s) {
      nir_builder b = nir_builder_create(fimpl);
      nir_foreach_block(block, fimpl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            uint64_t v;
            switch (intr->intrinsic) {
            case nir_intrinsic_load_vertex_id:
            case nir_intrinsic_load_vertex_id_zero_base:
               v = k;
               break;
            case nir_intrinsic_load_first_vertex:
            case nir_intrinsic_load_base_vertex:
            case nir_intrinsic_load_base_instance:
            case nir_intrinsic_load_instance_id:
            case nir_intrinsic_load_draw_id:
            /* Base vertex lowers to is_indexed_draw ? first_vertex : 0. */
            case nir_intrinsic_load_is_indexed_draw:
               v = 0;
               break;
            default:
               continue;
            }
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def,
                            nir_imm_intN_t(&b, v, intr->def.bit_size));
         }
      }
   }

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, nir_opt_remove_phis);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);

   unsigned written = 0;
   bool ok = true;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
            continue;
         const unsigned mask = nir_intrinsic_write_mask(intr)
                               << nir_intrinsic_component(intr);
         if (block->cf_node.parent != &impl->cf_node ||
             !nir_src_is_const(intr->src[0]) || intr->src[0].ssa->bit_size != 32 ||
             !nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) ||
             (written & mask)) {
            ok = false;
            continue;
         }
         u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
            pos[c + nir_intrinsic_component(intr)] =
               nir_src_comp_as_float(intr->src[0], c);
         }
         written |= mask;
      }
   }
   ralloc_free(s);
   return ok && written == 0xf;
}

/* A vertex shader whose first three vertices, by the vertex index alone, form
 * a triangle that contains the whole clip-space square in front of the viewer
 * and inside the depth range: the full-screen triangle of a post-processing
 * pass. One such triangle covers every sample of a render area its viewport
 * and scissor cover. Clip and cull distances could cut it, so a shader writing
 * them never qualifies. */
static bool
hk_vs_covers_clip_square(const nir_shader *vs)
{
   if (vs->info.stage != MESA_SHADER_VERTEX ||
       (vs->info.outputs_written &
        (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 |
         VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1 |
         VARYING_BIT_CLIP_VERTEX)))
      return false;

   float x[3], y[3];
   for (unsigned k = 0; k < 3; ++k) {
      float pos[4];
      if (!hk_vs_constant_position(vs, k, pos) || !(pos[3] > 0.0f) ||
          !(pos[2] >= 0.0f && pos[2] <= pos[3]))
         return false;
      x[k] = pos[0] / pos[3];
      y[k] = pos[1] / pos[3];
   }

   /* Every corner of [-1, 1]^2 on the same side of each edge as the
    * opposite vertex (or on the edge). */
   for (unsigned e = 0; e < 3; ++e) {
      const unsigned a = e, b2 = (e + 1) % 3, o = (e + 2) % 3;
      const float ex = x[b2] - x[a], ey = y[b2] - y[a];
      const float side = ex * (y[o] - y[a]) - ey * (x[o] - x[a]);
      if (side == 0.0f)
         return false;
      for (unsigned c = 0; c < 4; ++c) {
         const float cx = (c & 1) ? 1.0f : -1.0f, cy = (c & 2) ? 1.0f : -1.0f;
         const float d = ex * (cy - y[a]) - ey * (cx - x[a]);
         if (d * side < 0.0f)
            return false;
      }
   }
   return true;
}

struct hk_agx3_tex_image_ops {
   bool has_tex;
   bool has_bindless_image_read;
   bool has_bindless_image_store;
   bool has_bindless_image_atomic;
};

static struct hk_agx3_tex_image_ops
hk_agx3_scan_tex_image_ops(const nir_shader *nir)
{
   struct hk_agx3_tex_image_ops ops = {0};

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               ops.has_tex = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_bindless_image_load:
               case nir_intrinsic_bindless_image_sparse_load:
                  ops.has_bindless_image_read = true;
                  break;
               case nir_intrinsic_bindless_image_store:
                  ops.has_bindless_image_store = true;
                  break;
               case nir_intrinsic_bindless_image_atomic:
               case nir_intrinsic_bindless_image_atomic_swap:
                  ops.has_bindless_image_atomic = true;
                  break;
               default:
                  break;
               }
            }
         }
      }
   }

   return ops;
}

/* G18G compute: keep a lowered clone of the shader if its pass succeeded,
 * otherwise drop the clone and keep the shader as it was. */
static bool
hk_g18g_keep_lowered(nir_shader **nir, nir_shader *clone, bool lowered)
{
   if (!lowered) {
      ralloc_free(clone);
      return false;
   }

   ralloc_free(*nir);
   *nir = clone;
   return true;
}

/* G18G compute: whether an image access is left on the AGX2 bindless or
 * deref form. Such accesses compiled but silently did nothing on G18G when
 * tested, so they are refused at dispatch. bindless_image_agx only forms a
 * descriptor handle (the indexed sampler route keeps it); it is not an
 * access. */
static bool
hk_g18g_has_unlowered_image(nir_shader *nir, bool indexed_reads_ok)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (indexed_reads_ok &&
                (op == nir_intrinsic_bindless_image_load ||
                 op == nir_intrinsic_bindless_image_sparse_load))
               continue;
            /* Bindless image stores are lowered by hk_g17p_lower_storage_records()
             * to a descriptor-set heap uniform + 32-byte PBE record index and
             * encoded (or refused at compile time) by
             * agx3_emit_storage_image_write_g18g(). */
            if (op == nir_intrinsic_bindless_image_store)
               continue;
            const char *name = nir_intrinsic_infos[op].name;
            if ((!strncmp(name, "bindless_image_", 15) &&
                 strcmp(name, "bindless_image_agx")) ||
                !strncmp(name, "image_deref_", 12))
               return true;
         }
      }
   }
   return false;
}

static VkResult
hk_compile_nir_impl(struct hk_device *dev, const VkAllocationCallbacks *pAllocator,
               nir_shader *nir, VkShaderCreateFlagsEXT shader_flags,
               const struct vk_pipeline_robustness_state *rs,
               const union hk_key *key, enum hk_feature_key features,
               struct hk_shader *shader, mesa_shader_stage sw_stage, bool hw,
               nir_xfb_info *xfb_info, unsigned set_count,
               uint8_t static_set_mask, bool keep_mono)
{
   const bool writes_external_memory = hk_shader_writes_external_memory(nir);
   const bool reads_images = hk_shader_reads_images(nir);
   const bool writes_images = hk_shader_writes_images(nir);
   /* Facts recorded before lowering obscures them. */
   if (sw_stage == MESA_SHADER_FRAGMENT) {
      shader->info.fs.reads_layer =
         (nir->info.inputs_read & VARYING_BIT_LAYER) ||
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_LAYER_ID);
      if (agx_chip_native_or_m5(dev->dev.chip))
         shader->info.fs.may_kill = hk_fs_may_kill(nir);
   }
   unsigned nr_vbos = 0;
   bool kill_psiz = false;
   bool default_layer = true;
   if ((sw_stage == MESA_SHADER_FRAGMENT && dev->gen1_native_fragment_rq) ||
       (sw_stage != MESA_SHADER_FRAGMENT && sw_stage != MESA_SHADER_COMPUTE &&
        dev->gen1_native_graphics_rq)) {
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_intersect_ray_gen1_agx)
                  shader->info.agx3_gen1_fragment_rq = true;
            }
         }
      }
   }

   /* The last VS/TES variant may pass xfb_info owned by this very NIR.
    * Resource lowering can replace and free that NIR below. Preserve its
    * transform-feedback layout before any such replacement or stage lowering,
    * and use the shader-owned copy for the remaining compile decisions. */
   if (xfb_info) {
      if (xfb_info->output_count > ARRAY_SIZE(shader->info.xfb_outputs)) {
         ralloc_free(nir);
         return vk_errorf(dev, VK_ERROR_UNKNOWN,
                          "%u transform feedback outputs exceed %zu",
                          xfb_info->output_count,
                          ARRAY_SIZE(shader->info.xfb_outputs));
      }
      memcpy(&shader->info.xfb_info, xfb_info,
             nir_xfb_info_size(xfb_info->output_count));
      typed_memcpy(shader->info.xfb_stride, nir->info.xfb_stride, 4);
      xfb_info = &shader->info.xfb_info;
   }

   /* AGX3B native backends keep an array comparison's constant level or bias
    * in a register (agx_optimizer_inline_imm), so native AGX3 chips admit one
    * to the sampler lowerings below. */
   const bool native_agx3 = agx_chip_native_agx3(dev->dev.chip);
   if (agx_chip_native_or_g18g(dev->dev.chip) &&
       nir->info.stage == MESA_SHADER_VERTEX) {
      /* Software vertex variants feed geometry/tessellation through CDM.
       * They use the same indexed texture heap and shifted vertex uniforms
       * as hardware VS variants; legacy descriptor-base/index operands do
       * not encode as native G17P texture fetches. Lower before changing the
       * NIR stage so both variants retain the vertex preamble convention. */
      if (agx_nir_lower_g17p_indexed_samplers(nir, native_agx3)) {
         shader->info.agx3_indexed_sampler_valid = true;

         /* Native G17P publishes texture/sampler heap pointers in halves
          * 0..7. The monolithic VBO lowering may already have materialized
          * vertex ABI preamble loads, so move those as one unit before root
          * and descriptor-set lowering allocates the following ranges.
          * A native query owns halves 0..167 and its heaps start at 168, so
          * only the vertex ABI above the query state moves: the query
          * lowering has already read its state from fixed halves, which the
          * driver publishes there (hk_gen1_upload_fragment_query_state()).
          * This covers an API vertex shader and a geometry shader's raster
          * replay alike. */
         NIR_PASS(_, nir, hk_nir_shift_vertex_preamble,
                  AGX_ABI_G17P_TEXTURE_POINTER_HALFS,
                  shader->info.agx3_gen1_fragment_rq);
      }
   } else if (agx_chip_native_or_g18g(dev->dev.chip) &&
              (nir->info.stage == MESA_SHADER_GEOMETRY ||
               nir->info.stage == MESA_SHADER_TESS_CTRL ||
               nir->info.stage == MESA_SHADER_TESS_EVAL ||
               nir->info.stage == MESA_SHADER_MESH ||
               sw_stage == MESA_SHADER_TASK)) {
      /* Poly executes geometry variants through CDM, so they use the native
       * indexed texture/sampler heaps just like compute shaders; so does the
       * G17P software task kernel. Metal has no
       * geometry stage, but its indexed explicit-level vertex witness emits
       * the same register-operand SMP form selected after this rewrite. The
       * VDM-launched mesh program takes the heaps in uniform halves 0..7 like
       * the vertex program (hk_g17p_graphics_uniform_ranges()). */
      if (agx_nir_lower_g17p_indexed_samplers(nir, native_agx3))
         shader->info.agx3_indexed_sampler_valid = true;
   } else if (agx_chip_native_or_g18g(dev->dev.chip) &&
              nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* The combined-sampler lowering can refuse after changing the shader,
       * so it works on a copy -- made only for a shader it may apply to. */
      nir_shader *candidate =
         !dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind &&
               !(features & HK_FEAT_DESCRIPTOR_BUFFER) &&
               agx_nir_g17p_combined_sampler_candidate(nir, native_agx3)
            ? nir_shader_clone(NULL, nir)
            : NULL;
      struct agx_g17p_combined_sampler_binding binding;
      if (candidate &&
          agx_nir_lower_g17p_combined_sampler(candidate, &binding,
                                              native_agx3)) {
         ralloc_free(nir);
         nir = candidate;
         shader->info.agx3_combined_sampler_valid = true;
         shader->info.agx3_combined_sampler = binding;

         /* Texture and sampler table pointers occupy uniform halves 0..7.
          * Keep ordinary push-root accesses at AGX_ABI_FUNI_ROOT (half 12);
          * the lowering removes descriptor accesses, not push constants.
          */
         set_count = 0;
      } else {
         ralloc_free(candidate);
         if (agx_nir_lower_g17p_indexed_samplers(nir, native_agx3))
            shader->info.agx3_indexed_sampler_valid = true;
      }
   } else if (dev->dev.chip == AGX_CHIP_G18G &&
              nir->info.stage == MESA_SHADER_COMPUTE) {
      /* The storage routes go first: the state-0 route takes a single
       * storage image (write-only, or Gallium's read-write texture/PBE
       * pair) and declines shaders with texture instructions, which the
       * indexed sampler lowering would otherwise claim -- including the
       * image_load of a read-write image, which that lowering cannot encode
       * on G18G. Then several images in one set, then textures and images
       * through per-dispatch tables, then the indexed samplers. */
      const struct hk_agx3_tex_image_ops ops = hk_agx3_scan_tex_image_ops(nir);
      const bool has_bindless_image = ops.has_bindless_image_read ||
                                      ops.has_bindless_image_store ||
                                      ops.has_bindless_image_atomic;
      struct agx_g17p_storage_image_binding storage;
      struct agx_g18g_table_binding tables;
      bool storage_ok = false;

      if (!ops.has_tex && has_bindless_image) {
         nir_shader *c = nir_shader_clone(NULL, nir);
         storage_ok = hk_g18g_keep_lowered(
            &nir, c, c && agx_nir_lower_g18g_storage_image(c, &storage));
         if (!storage_ok) {
            c = nir_shader_clone(NULL, nir);
            storage_ok = hk_g18g_keep_lowered(
               &nir, c, c && agx_nir_lower_g18g_storage_images(c, &storage));
         }
      }

      if (storage_ok) {
         shader->info.agx3_storage_image_valid = true;
         shader->info.agx3_storage_image = storage;
      } else if (ops.has_tex || has_bindless_image) {
         /* agx_nir_lower_g18g_combined_tables() snapshots bound descriptor sets
          * at command-buffer recording time; skip it when descriptor buffers or
          * update-after-bind are enabled so the shader uses the bindless/heap
          * path instead of failing at dispatch time. */
         const bool record_time_tables =
            !(features & HK_FEAT_DESCRIPTOR_BUFFER) &&
            !dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind &&
            !dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind;
         bool tables_ok = false;
         if (record_time_tables) {
            nir_shader *c = nir_shader_clone(NULL, nir);
            tables_ok = hk_g18g_keep_lowered(
               &nir, c, c && agx_nir_lower_g18g_combined_tables(c, &tables));
         }
         if (tables_ok) {
            shader->info.agx3_storage_image_valid = true;
            shader->info.agx3_storage_image =
               (struct agx_g17p_storage_image_binding){0};
            shader->info.agx3_g18_tables_valid = true;
            shader->info.agx3_g18_tables = tables;
         } else if (ops.has_tex || ops.has_bindless_image_read) {
            nir_shader *c = nir_shader_clone(NULL, nir);
            shader->info.agx3_indexed_sampler_valid = hk_g18g_keep_lowered(
               &nir, c, c && agx_nir_lower_g17p_indexed_samplers(c, native_agx3));
         }
      }
      shader->info.g18_unlowered_image =
         hk_g18g_has_unlowered_image(nir, shader->info.agx3_indexed_sampler_valid);
   } else if (agx_chip_native_agx3(dev->dev.chip) &&
              nir->info.stage == MESA_SHADER_COMPUTE) {
      /* Descriptor buffers keep only the heap-indexed paths, which never
       * decode set contents while recording. */
      const bool record_time_sets = !(features & HK_FEAT_DESCRIPTOR_BUFFER);
      const bool sampled_uab =
         dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind;
      const struct hk_agx3_tex_image_ops ops = hk_agx3_scan_tex_image_ops(nir);
      const bool has_bindless_image = ops.has_bindless_image_read ||
                                      ops.has_bindless_image_store ||
                                      ops.has_bindless_image_atomic;
      bool lowered = false;

      if (record_time_sets && !sampled_uab && ops.has_tex &&
          ops.has_bindless_image_store) {
         nir_shader *candidate = nir_shader_clone(NULL, nir);
         struct agx_g17p_sampled_storage_binding sampled_storage;
         if (candidate &&
             agx_nir_lower_g17p_sampled_storage(candidate, &sampled_storage)) {
            ralloc_free(nir);
            nir = candidate;
            shader->info.agx3_sampled_storage_valid = true;
            shader->info.agx3_sampled_storage = sampled_storage;
            lowered = true;
         } else {
            ralloc_free(candidate);
         }
      }

      if (!lowered && record_time_sets && !ops.has_tex && has_bindless_image) {
         nir_shader *candidate = nir_shader_clone(NULL, nir);
         struct agx_g17p_storage_image_binding storage;
         if (candidate &&
             agx_nir_lower_g17p_storage_image(candidate, &storage)) {
            ralloc_free(nir);
            nir = candidate;
            shader->info.agx3_storage_image_valid = true;
            shader->info.agx3_storage_image = storage;
            lowered = true;
         } else {
            ralloc_free(candidate);
         }
      }

      if (!lowered && record_time_sets && !sampled_uab && ops.has_tex &&
          agx_nir_g17p_combined_sampler_candidate(nir, native_agx3)) {
         nir_shader *candidate = nir_shader_clone(NULL, nir);
         struct agx_g17p_combined_sampler_binding sampled_binding;
         if (candidate &&
             agx_nir_lower_g17p_combined_sampler(candidate, &sampled_binding,
                                                 native_agx3)) {
            ralloc_free(nir);
            nir = candidate;
            shader->info.agx3_combined_sampler_valid = true;
            shader->info.agx3_combined_sampler = sampled_binding;
            shader->info.agx3_txf_texture_valid = true;
            shader->info.agx3_txf_texture.texture_offset_B =
               sampled_binding.texture_offset_B;
            lowered = true;
         } else {
            ralloc_free(candidate);
         }
      }

      if (!lowered && (ops.has_tex || ops.has_bindless_image_read)) {
         nir_shader *candidate = nir_shader_clone(NULL, nir);
         if (candidate &&
             agx_nir_lower_g17p_indexed_samplers(candidate, native_agx3)) {
            /* Keep the storage image BINDLESS alongside indexed
             * samplers.
             *
             * agx_nir_lower_g17p_indexed_storage() rewrites the image
             * store to the immediate-slot form: image_write with a zero
             * base and a constant resource index, with the PBE
             * descriptor delivered through the launch's argument slots
             * by hk_agx3_g17p_indexed_storage_pointers()
             * (hk_cmd_dispatch.c).  Measured on G17P with the
             * image_2d_view_3d_image compute sampler cases: in that
             * combination the store lands nowhere at all -- the
             * destination reads back byte-identical to its pre-dispatch
             * clear -- at resource index 1 and at index 2 alike.  The
             * ordinary bindless image write, which the fragment stage
             * and every non-sampling compute shader already use on this
             * chip, stores correctly: 8 fail -> 0 fail, with 2823
             * neighbouring cases per-case identical.
             *
             * WHY the immediate-slot store fails here is NOT understood.
             * Only that it does, and that the bindless form does not.
             * The slot layout is a plausible suspect -- slots 0/1 carry
             * the texture and sampler heap bases that the shader
             * dereferences itself -- but that is a hypothesis, not a
             * measurement, and the driver does build a combined pointer
             * set for exactly this case rather than ignoring it.
             */
            ralloc_free(nir);
            nir = candidate;
            shader->info.agx3_indexed_sampler_valid = true;
            shader->info.agx3_indexed_storage_valid = false;
            lowered = true;
         } else {
            ralloc_free(candidate);
         }
      }

      if (!lowered && record_time_sets && ops.has_tex) {
         nir_shader *candidate = nir_shader_clone(NULL, nir);
         struct agx_g17p_txf_binding binding;
         if (candidate &&
             agx_nir_lower_g17p_txf(candidate, &binding) &&
             (!(binding.texture_offset_B &
                (HK_G17P_TEXTURE_STATE_ALIGN - 1)) ||
              !sampled_uab)) {
            ralloc_free(nir);
            nir = candidate;
            shader->info.agx3_txf_texture_valid = true;
            shader->info.agx3_txf_texture = binding;
         } else {
            ralloc_free(candidate);
         }
      }
   }

   if (agx_chip_g17_m5(dev->dev.chip) &&
       agx_nir_lower_g17g_indexed_reads(nir)) {
      shader->info.agx3_indexed_sampler_valid = true;
      if (nir->info.stage == MESA_SHADER_VERTEX) {
         /* Both native AGX3 shader ABIs reserve halves 0..7 for the texture
          * and sampler heaps. Move already-lowered VBO uniforms together.
          * A native query owns halves 0..167 and its heaps start at 168, so
          * only the vertex ABI above the query state moves. */
         NIR_PASS(_, nir, hk_nir_shift_vertex_preamble,
                  AGX_ABI_G17P_TEXTURE_POINTER_HALFS,
                  shader->info.agx3_gen1_fragment_rq);
      }
   }

   /* For now, only shader objects are supported */
   if (sw_stage == MESA_SHADER_VERTEX) {
      nr_vbos = DIV_ROUND_UP(
         BITSET_LAST_BIT(shader->info.vs.attrib_components_read), 4);
      kill_psiz = key->vs.kill_psiz;
      default_layer = !key->vs.no_default_layer;
   } else if (sw_stage == MESA_SHADER_FRAGMENT) {
      shader->info.fs.writes_memory = nir->info.writes_memory;
      shader->info.fs.interp.linear = nir->info.linear_varyings;
      shader->info.fs.interp.flat =
         ~(nir->info.linear_varyings | nir->info.perspective_varyings);

      /* Before the depth store becomes store_zs_agx, and before the root
       * footprint is measured below. */
      NIR_PASS(_, nir, hk_nir_clamp_frag_depth);
      /* Discards must be lowering before lowering MSAA to handle discards */
      NIR_PASS(_, nir, agx_nir_lower_discard_zs_emit);
      /* A shader that writes gl_SampleMask owns its coverage update. Apply
       * draw-time alpha-to-coverage before that update so killed samples also
       * skip depth/stencil tests, colour stores and occlusion accounting. */
      if (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) {
         nir_builder b = nir_builder_at(
            nir_before_impl(nir_shader_get_entrypoint(nir)));
         nir_def *enable =
            nir_ine_imm(&b, nir_load_alpha_to_coverage_agx(&b), 0);
         NIR_PASS(_, nir, nir_lower_alpha_to_coverage, false, enable);
      }

      shader->info.fs.colour_unit_range =
         agx_nir_fs_colour_outputs_unit_range(nir);

      /* Only a shader that already discards has an early coverage update to
       * carry the kill. A shader with no way to apply it keeps it in the
       * epilog. Early fragment tests and memory writes make the epilog
       * lowering fold every demote into the exported sample mask, so the
       * alpha-to-coverage demote would not survive to the coverage update:
       * those shaders keep alpha-to-coverage in the epilog too. */
      /* A fragment tests its coverage once. G17P unrolls a sample-shaded
       * main into one copy of its body per sample (below); lowered before
       * that, the testing coverage update after the last discard is cloned
       * with the body and the fragment tests once per sample. A pass of such
       * fragments can stall the GPU when another context's fragment work
       * runs beside it. So these shaders unroll their demotes -- each copy
       * keeps its own sample's -- and lower them afterwards: one update
       * tests whatever the copies left of the pixel, as in a per-pixel
       * shader that discards several times. Alpha-to-coverage stays in the
       * epilog for them, as for a shader that never discards.
       *
       * Forced-early fragments test once at the start already (the unroll
       * hoists that update ahead of the copies) and keep their order. */
      const bool g17p_test_once =
         agx_chip_native_agx3(dev->dev.chip) && nir->info.fs.uses_sample_shading &&
         !nir->info.fs.early_fragment_tests;
      /* M5 unrolls its sample-shaded mains the same way. A main too large
       * to unroll here (inlined with its epilog at draw time) keeps the
       * lowering before that unroll. */
      const bool m5_test_once =
         agx_chip_hal300_path(dev->dev.chip) && nir->info.fs.uses_sample_shading &&
         !nir->info.fs.early_fragment_tests;

      bool a2c_in_main = false;
      if (agx_chip_native_agx3(dev->dev.chip) && key && key->fs.static_a2c &&
          !g17p_test_once &&
          nir->info.fs.uses_discard && !nir->info.fs.early_fragment_tests &&
          !nir->info.writes_memory &&
          !(nir->info.outputs_written &
            BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)))
         NIR_PASS(a2c_in_main, nir, nir_lower_alpha_to_coverage, false, NULL);

      NIR_PASS(_, nir, agx_nir_lower_fs_output_to_epilog_for_device,
               dev->dev.chip, &shader->info.fs.epilog_key);
      if (agx_chip_hal300_path(dev->dev.chip)) {
         if (!m5_test_once)
            NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_m5,
                     agx_chip_g17_m5(dev->dev.chip));
      } else if (agx_chip_native_agx3(dev->dev.chip)) {
         if (!g17p_test_once) {
            NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_g17p,
                     a2c_in_main ? &a2c_in_main : NULL);
         }
         shader->info.fs.a2c_in_main = a2c_in_main;
      } else
         NIR_PASS(_, nir, agx_nir_lower_sample_mask);

      /* With alpha-to-coverage statically off or in the main part and no
       * depth/stencil export, no epilog of this shader discards, so on the
       * native AGX3 parts the main part always owns the depth/stencil tests
       * while no read-only early reject can apply
       * (hk_g17p_static_no_early_reject()): the draw-time
       * selector (hk_root_descriptor_table::draw.no_epilog_discard) is all
       * ones for every draw that can use it. Fold it, leaving the single
       * unconditional testing coverage update of the native form instead of
       * a uniform branch between a testing and a killing one. */
      const bool fold_tests =
         agx_chip_native_or_m5(dev->dev.chip) &&
         key && (key->fs.static_tests || a2c_in_main) &&
         !shader->info.fs.epilog_key.write_z &&
         !shader->info.fs.epilog_key.write_s;
      if (fold_tests && !g17p_test_once && !m5_test_once) {
         bool folded = false;
         NIR_PASS(folded, nir, nir_shader_intrinsics_pass,
                  hk_fold_tests_zs, nir_metadata_control_flow, NULL);
         shader->info.fs.static_tests = folded;
      }

      NIR_PASS(_, nir, agx_nir_apply_api_mask_to_force_early, dev->dev.chip);

      if (nir->info.fs.uses_sample_shading &&
          agx_chip_agx3_path(dev->dev.chip)) {
         /* A split shader exports each sample through fixed registers. M5
          * fragments that exceed that file retain one sample's NIR until
          * the epilog can be inlined, then unroll the complete body. */
         const unsigned raster_samples = hk_native_fs_samples(dev->dev.chip, &key->fs);
         const unsigned registers = hk_native_fs_registers(dev->dev.chip);
         assert(raster_samples == 2 || raster_samples == 4 ||
                (agx_chip_g17_m5(dev->dev.chip) && raster_samples == 8));

         /* M5/G18G unroll in the larger HAL300 register file, matching what
          * hk_native_sample_shading_supported() admitted. */
         if (!agx_nir_lower_g17p_sample_shading_file(
                nir, &shader->info.fs.epilog_key, raster_samples, registers,
                agx_chip_hal300_path(dev->dev.chip))) {
            if (agx_chip_g17_m5(dev->dev.chip) && raster_samples == 8) {
               shader->info.fs.m5_inline_sample_shading = true;
               /* Not unrolled here: lower as before. */
               if (m5_test_once) {
                  NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_m5, true);
                  if (fold_tests) {
                     bool folded = false;
                     NIR_PASS(folded, nir, nir_shader_intrinsics_pass,
                              hk_fold_tests_zs, nir_metadata_control_flow,
                              NULL);
                     shader->info.fs.static_tests = folded;
                  }
               }
            } else {
               ralloc_free(nir);
               return vk_errorf(dev, VK_ERROR_UNKNOWN,
                                "G17P: %u-sample colour exports exceed the %u-half register file",
                                raster_samples, registers);
            }
         }

         if (g17p_test_once) {
            /* The copies' one-hot sample masks, so that the lowering sees
             * each demote's constant sample. */
            NIR_PASS(_, nir, nir_opt_constant_folding);
            /* Kills go into the one testing update where they can: a
             * kill-only update of part of a multisampled pixel loses the
             * killed samples' previous contents. Depth/stencil exports and
             * memory writes keep the kills where they happen. */
            const uint64_t zs = BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                BITFIELD64_BIT(FRAG_RESULT_STENCIL);
            if (!(nir->info.outputs_written & zs) && !nir->info.writes_memory)
               NIR_PASS(_, nir, agx_nir_lower_sample_mask_one_update);
            else
               NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_g17p, NULL);
            if (fold_tests) {
               bool folded = false;
               NIR_PASS(folded, nir, nir_shader_intrinsics_pass,
                        hk_fold_tests_zs, nir_metadata_control_flow, NULL);
               shader->info.fs.static_tests = folded;
            }
         } else if (m5_test_once && !shader->info.fs.m5_inline_sample_shading) {
            NIR_PASS(_, nir, nir_opt_constant_folding);
            /* As on G17P: kills go into the one testing update where they
             * can. */
            const uint64_t zs = BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                BITFIELD64_BIT(FRAG_RESULT_STENCIL);
            if (!(nir->info.outputs_written & zs) && !nir->info.writes_memory)
               NIR_PASS(_, nir, agx_nir_lower_sample_mask_one_update_m5);
            else
               NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_m5,
                        agx_chip_g17_m5(dev->dev.chip));
            if (fold_tests) {
               bool folded = false;
               NIR_PASS(folded, nir, nir_shader_intrinsics_pass,
                        hk_fold_tests_zs, nir_metadata_control_flow, NULL);
               shader->info.fs.static_tests = folded;
            }
         }
      } else if (nir->info.fs.uses_sample_shading) {
         /* Ensure the sample mask is preserved in register */
         nir_builder b =
            nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));

         nir_def *mask =
            nir_load_exported_agx(&b, 1, 16, .base = AGX_ABI_FIN_SAMPLE_MASK);

         nir_export_agx(&b, mask, .base = AGX_ABI_FOUT_SAMPLE_MASK);

         NIR_PASS(_, nir, agx_nir_lower_to_per_sample_agx2);
      }

      /* Explicit interpolateAtSample() is not sample shading. Fold its
       * single-sample clamp too, without cloning the per-pixel shader body
       * or guessing a samples-log2 special-register encoding: neither G17P
       * nor M5 has a grounded AGX3 encoding for that SR, and the packer
       * refuses it. M5 keys the count as m5_position_samples. */
      const unsigned native_samples =
         hk_native_fs_samples(dev->dev.chip, &key->fs);
      if (agx_chip_agx3_path(dev->dev.chip) &&
          native_samples)
         NIR_PASS(_, nir, agx_nir_specialize_sample_count, native_samples);

      if (!shader->info.fs.m5_inline_sample_shading)
         NIR_PASS(_, nir, agx_nir_lower_fs_active_samples_to_register);
      /* G17P exposes the raster layer through the flat coefficient table.
       * SR28 is the compute grid-Z register and does not hold a fragment
       * layer on this generation. */
      NIR_PASS(_, nir, agx_nir_lower_interpolation,
               agx_chip_agx3_path(dev->dev.chip));
      if (agx_chip_native_agx3(dev->dev.chip)) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  hk_g17p_lower_is_first_fan,
                  nir_metadata_control_flow,
                  (void *)(uintptr_t)(key && key->fs.static_non_first_fan));
      }
   } else if (sw_stage == MESA_SHADER_TESS_EVAL ||
              sw_stage == MESA_SHADER_TESS_CTRL) {

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      if (sw_stage == MESA_SHADER_TESS_CTRL) {
         shader->info.tess.tcs_output_patch_size =
            nir->info.tess.tcs_vertices_out;
         shader->info.tess.tcs_per_vertex_outputs =
            poly_tcs_per_vertex_outputs(nir);
         shader->info.tess.tcs_nr_patch_outputs =
            util_last_bit(nir->info.patch_outputs_written);
         shader->info.tess.tcs_output_stride = poly_tcs_output_stride(nir);
      } else {
         /* This destroys info so it needs to happen after the gather */
         struct agx_gen1_ray_query_layout rq_layout =
            hk_gen1_ray_query_layout(dev, nir, 0);
         if (!hk_nir_lower_tes_variant(nir, hw,
                                       hk_native_rq_profile(dev) ? &rq_layout
                                                                 : NULL)) {
            ralloc_free(nir);
            return vk_errorf(dev, VK_ERROR_UNKNOWN,
                             "Gen1 native TES ray query lowering failed");
         }

         /* The query-state flag above was gathered before this lowering. */
         if (dev->gen1_native_graphics_rq)
            shader->info.agx3_gen1_fragment_rq = hk_nir_has_ray_query(nir);
      }
   }

   /* Normally, vertex shaders need to write a default point size. However, if
    * we have a geometry/tessellation shader, the hardware vertex (software
    * GS/TES) will handle this itself instead.
    */
   if ((sw_stage == MESA_SHADER_VERTEX || sw_stage == MESA_SHADER_TESS_EVAL) &&
       hw && !kill_psiz) {
      /* An evaluation shader is the hardware vertex shader too, and with
       * shader objects point mode may come from the control shader alone;
       * HLSL domain shaders write no point size
       * (shader_object.tessellation.hlsl.point_mode*). */
      NIR_PASS(_, nir, nir_lower_default_point_size);
   }

   uint64_t outputs = nir->info.outputs_written;
   if (sw_stage == MESA_SHADER_VERTEX || sw_stage == MESA_SHADER_TESS_EVAL) {
      if (hw) {
         if (agx_chip_native_agx3(dev->dev.chip)) {
            NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                     hk_g17p_saturate_layer_viewport,
                     nir_metadata_control_flow, NULL);
         }
         if (sw_stage == MESA_SHADER_VERTEX &&
             agx_chip_native_or_m5(dev->dev.chip))
            NIR_PASS(_, nir, agx_nir_preserve_position_order);
         hk_lower_hw_vs(dev, nir, shader, kill_psiz,
                        agx_chip_agx3_path(dev->dev.chip),
                        default_layer, hk_clip_m1_1(dev, features),
                        hk_root_descriptor_offset(draw.no_attachments));
         outputs = nir->info.outputs_written;
      } else {
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
      }
   }

   unsigned root =
      dev->dev.chip == AGX_CHIP_G18G && shader->info.agx3_storage_image_valid
         ? AGX_G18G_STORAGE_ROOT_HALFS
      : (shader->info.agx3_storage_image_valid ||
                    shader->info.agx3_sampled_storage_valid ||
                    shader->info.agx3_indexed_storage_valid)
                      ? AGX_G17P_STORAGE_ROOT_HALFS
                   : (shader->info.agx3_txf_texture_valid ||
                      shader->info.agx3_indexed_sampler_valid)
                      ? AGX_G17P_TXF_ROOT_HALFS
                      : 0;
   const unsigned vertex_uniform_base =
      (sw_stage == MESA_SHADER_VERTEX &&
       shader->info.agx3_indexed_sampler_valid
         ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS
         : 0) +
      (sw_stage == MESA_SHADER_VERTEX && shader->info.agx3_gen1_fragment_rq
         ? 168 : 0);
   if (sw_stage == MESA_SHADER_FRAGMENT)
      root = AGX_ABI_FUNI_ROOT;
   else if (sw_stage == MESA_SHADER_VERTEX)
      root = vertex_uniform_base + AGX_ABI_VUNI_COUNT_VK(nr_vbos);

   /* On M5, intersect_ray implicitly reads the 64-bit AS-ID table base VA
    * from fixed uniform half-registers u32..u35 (byte offset +0x40..+0x47).
    * Reserve u0..u39 below root, texture pointers, rodata, preamble, and
    * uniform DMA so nothing clobbers u32..u35. */
   const unsigned texture_uniform_base =
      ((sw_stage == MESA_SHADER_COMPUTE && dev->gen1_native_rq &&
        hk_nir_has_ray_query(nir)) ||
       shader->info.agx3_gen1_fragment_rq) ? 168 :
      (sw_stage == MESA_SHADER_COMPUTE && dev->m5_rt.enabled &&
       hk_nir_has_m5_ray_traversal(nir)) ? 40 : 0;
   if (sw_stage != MESA_SHADER_VERTEX || !shader->info.agx3_gen1_fragment_rq)
      root += texture_uniform_base;
   if (agx_chip_gen1_mesh(dev->dev.chip) && sw_stage == MESA_SHADER_MESH)
      root += 4;
   shader->info.set_count = set_count;
   shader->info.agx3_root_uniform = root;

   /* XXX: rename */
   NIR_PASS(_, nir, hk_lower_uvs_index, sw_stage, nr_vbos,
            vertex_uniform_base);
   if (sw_stage == MESA_SHADER_VERTEX && hw) {
      shader->info.vs.instance_index_only = hk_nir_vs_instance_index_only(
         nir, vertex_uniform_base + AGX_ABI_VUNI_BASE_INSTANCE(nr_vbos),
         vertex_uniform_base + AGX_ABI_VUNI_DRAW_ID(nr_vbos));
   }
   /* Stage lowering can introduce driver sysvals (for example discard's
    * no_epilog_discard mask). hk_lower_uvs_index turns those into root
    * accesses, so gather the resource requirement after that pass and before
    * lower_uniforms removes the load_root_agx markers.
    *
    * G18G publishes its graphics and compute uniforms through the same
    * range builders (hk_g17p_graphics_uniform_ranges(), which G18G's
    * hk_upload_usc_words_internal() calls), so it needs the flag too:
    * without it a shader that reads the root but binds no descriptor set --
    * push constants -- got no root range and read its push constants from
    * address 0 + offset, i.e. as zero. */
   bool wg_coalesce_cand = false;
   if (agx_chip_agx3_path(dev->dev.chip)) {
      bool cs_reads_group_count = true;
      shader->info.agx3_uses_root = hk_nir_uses_root(nir);
      shader->info.agx3_root_reads =
         hk_nir_root_reads(nir, &shader->info.agx3_dynbuf_reads,
                           &shader->info.agx3_push_read_dwords,
                           &cs_reads_group_count);
      if (sw_stage == MESA_SHADER_COMPUTE &&
          nir->info.stage == MESA_SHADER_COMPUTE && !cs_reads_group_count)
         shader->info.agx3_root_reads |= HK_ROOT_PROVEN_CS_NO_GROUP_COUNT;
      if (agx_chip_is_agx3_single_die(dev->dev.chip) &&
          sw_stage == MESA_SHADER_COMPUTE &&
          hk_nir_can_coalesce_workgroup(nir))
         wg_coalesce_cand = true;
   }

   /* Measure while root markers are still explicit, so that
    * hk_cmd_buffer_upload_root() uploads only the prefix a compute shader
    * reads (on every generation) or a native HAL200 graphics shader reads.
    * Uniform lowering loads the root pointer and set bases separately, so
    * retain that prefix too: it is also all that a compute launch preloads
    * from the root on every generation (the AGX2 USC root uniform and the
    * AGX3 Ioto root range are both root_desc_addr plus set_count set bases).
    * Uniform DMA spans over the root come from loads measured here. Hardware
    * VS and FS prologs/epilogs access only the draw arm preceding push
    * constants, so flooring HAL200 graphics stages at offsetof(push) preserves
    * every driver-synthesized root load while trimming unused push-constant,
    * dynamic-buffer and trailing tail bytes. Round up for native
    * uniform/global load granularity. Every other stage keeps the whole table. */
   /* Lower 64-bit shared atomics before root_descriptor_size is measured so
    * shaders on the 32 KiB overflow path record their root table read. */
   NIR_PASS(_, nir, agx_nir_lower_shared_atomic64_ex,
            hk_root_descriptor_offset(shared_atomic64_locks));

   const bool gfx_trimmed_root =
      agx_chip_native_or_m5(dev->dev.chip) ||
      agx_chip_command_stream_generation(dev->dev.chip) ==
         AGX_CS_GENERATION_AGX2;
   shader->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   if (sw_stage == MESA_SHADER_COMPUTE ||
       (gfx_trimmed_root &&
        (sw_stage == MESA_SHADER_FRAGMENT ||
         (sw_stage == MESA_SHADER_VERTEX &&
          nir->info.stage == MESA_SHADER_VERTEX)))) {
      shader->root_descriptor_size = hk_shader_root_descriptor_size(
         nir, sw_stage, set_count, hk_root_descriptor_offset(sets),
         hk_root_descriptor_offset(push),
         sizeof(struct hk_root_descriptor_table));
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_uniforms,
            nir_metadata_control_flow, &root);

   if (agx_chip_agx3_path(dev->dev.chip)) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               hk_g17p_lower_storage_records, nir_metadata_control_flow,
               NULL);
   }

#if 0
   /* TODO */
   nir_variable_mode robust2_modes = 0;
   if (rs->uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
      robust2_modes |= nir_var_mem_ubo;
   if (rs->storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
      robust2_modes |= nir_var_mem_ssbo;
#endif

   /* Native AGX3 compute launches with native preamble support (G17P and M5)
    * publish invariant inputs through TPS and execute a separate constant
    * program. Apply that same compile/launch contract to every compute
    * pipeline, including ordinary compute and meta compute, while excluding
    * graphics variants dispatched on CDM. */
   const bool m5_compute_cprog = agx_chip_g17_m5(dev->dev.chip) &&
      sw_stage == MESA_SHADER_COMPUTE && nir->info.stage == MESA_SHADER_COMPUTE;
   const bool g17p_compute_cprog = agx_chip_native_agx3(dev->dev.chip) &&
      agx_dev_native_compute_preamble(&dev->dev) &&
      sw_stage == MESA_SHADER_COMPUTE && nir->info.stage == MESA_SHADER_COMPUTE;
   const bool compute_cprog = m5_compute_cprog || g17p_compute_cprog;

   /* A fragment shader that reads descriptor-backed memory forms its native
    * constant program, as on G17P. The native HAL300 fragment program state
    * uses the same constant-calculation program setup of the state-load
    * encoder as compute and publishes the TI
    * spill/IPR quads in its PPP records (agx_ppp_hal300_graphics_core_pack).
    * An M5 fragment unrolled inline over 8 samples keeps no preamble: its
    * launch needs the monolithic program, whose preamble need not match.
    * Ray-query fragments keep their qualified launch unchanged, as their
    * vertex programs do. */
   const bool fs_reads_descriptors =
      nir->info.stage == MESA_SHADER_FRAGMENT &&
      (nir->info.num_ubos || nir->info.num_ssbos || nir->info.num_textures ||
       nir->info.num_images || hk_nir_has_tex(nir));
   const bool m5_fs_cprog = agx_chip_g17_m5(dev->dev.chip) &&
      sw_stage == MESA_SHADER_FRAGMENT && fs_reads_descriptors &&
      !shader->info.fs.m5_inline_sample_shading &&
      !shader->info.agx3_gen1_fragment_rq;

   const bool relocatable_uvs = hw && nir->info.stage == MESA_SHADER_VERTEX &&
                                shader->info.uvs.relocatable;
   /* CDM has its own TPS admission limits. Hardware graphics programs
    * use the same ceiling here and when the linked shader is launched. */
   const bool cdm_stage =
      nir->info.stage == MESA_SHADER_COMPUTE ||
      nir->info.stage == MESA_SHADER_GEOMETRY ||
      nir->info.stage == MESA_SHADER_TESS_CTRL;
   uint32_t max_scratch_B = AGX3_G17P_MAX_SPILL_B;
   if (!nir->info.internal) {
      if (!agx_chip_agx3_path(dev->dev.chip))
         max_scratch_B = 2u * AGX_NUM_MODELED_REGS;
      else if (cdm_stage && agx_chip_native_agx3(dev->dev.chip))
         max_scratch_B = AGX3_G17P_MAX_COMPUTE_SPILL_B;
      else if (cdm_stage && agx_chip_g17_m5(dev->dev.chip))
         max_scratch_B = 1u << 16;
      else if (hw)
         max_scratch_B = hk_graphics_max_scratch_B(&dev->dev, nir->info.stage);
   }
   struct agx_shader_key backend_key = {
      .reserved_preamble = root + (4 * (1 + set_count)),
      .g17p_texture_uniform_base = texture_uniform_base,
      .g17p_storage_image_pair = shader->info.agx3_storage_image_valid &&
                                 !shader->info.agx3_storage_image.write_only,
      .dev = agx_gather_device_key(&dev->dev),
      .no_stop = nir->info.stage == MESA_SHADER_FRAGMENT,
      .has_scratch = !nir->info.internal,
      .max_scratch_B = max_scratch_B,
      .optional_spills =
         !nir->info.internal && sw_stage == MESA_SHADER_COMPUTE &&
         hk_compute_launch_takes_scratch(&dev->dev),
      .promote_constants = true,
      .promote_textures = true,
      /* hk_buffer_addr_format() and hk_ubo_addr_format() bound robust
       * buffers, and nir_lower_explicit_io then checks each access's 32-bit
       * offset. Null-descriptor bounds need no exact offset: their size is
       * zero, so every access fails the check. */
      .checked_offsets =
         rs && (rs->storage_buffers !=
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
                rs->uniform_buffers !=
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT),
      .g17p_sparse_vertex_outputs =
         agx_chip_native_agx3(dev->dev.chip) && hw &&
         hk_g17p_sparse_vertex_outputs(&nir->info, sw_stage,
                                       xfb_info && xfb_info->output_count),
      /* The placeholder indices of a relocatable UVS layout, which the
       * fast link rewrites for the bound fragment shader. */
      .g17p_uvs_reloc_base = relocatable_uvs
                                ? shader->info.uvs.group_offs[UVS_VARYINGS]
                                : 0,
      .g17p_uvs_reloc_size = relocatable_uvs ? shader->info.uvs.user_size : 0,
      /* The fragment constant program is formed only when the fragment reads
       * descriptor-backed memory (UBO/SSBO/texture/image) it can hoist. A
       * push-constant-only fragment keeps uniform DMA: its CProg measured
       * longer offline (light FS main 48 -> 52 + 12-instruction CProg, and
       * the loop's uniform compare/early compare were lost). Descriptor
       * lowering above uses immediate native state slots, never the AGX2
       * texture/sampler-state-store protocol. Only G17P's constant program
       * is qualified among the AGX3B chips; G15 forms one only for compute,
       * with the spill-carrying launch (agx_dev_native_compute_preamble()).
       * G18G never forms a preamble. */
      .agx3_native_cprog = compute_cprog,
      .no_preamble = dev->dev.chip == AGX_CHIP_G18G ||
         (agx_chip_g17_m5(dev->dev.chip) && !m5_compute_cprog &&
          !m5_fs_cprog) ||
         /* Native AGX3B forms a preamble when the device supports native
          * graphics preambles (or compute preambles for compute shaders);
          * fragment shaders that read no descriptors skip it here (uniform
          * export shaders can still form one during monolithic linking). */
         (agx_chip_native_agx3(dev->dev.chip) &&
          ((!agx_dev_native_graphics_preamble(&dev->dev) &&
            !g17p_compute_cprog) ||
           (!fs_reads_descriptors && !g17p_compute_cprog))),
   };

   /* The native constant-program lowering applies exactly when G17P or an
    * M5 graphics stage lets this compile form a preamble (fragment and
    * vertex constant programs); carried in the key, never in the global
    * debug word. */
   backend_key.g17p_native_uniforms =
      (agx_chip_native_agx3(dev->dev.chip) || m5_fs_cprog) &&
      !backend_key.no_preamble;

   /* Uniform DMA: the root table, every descriptor set pointer, the dynamic
    * buffers and the buffers of static sets are driver-resolvable
    * (hk_g17p_graphics_uniform_ranges publishes the spans). A hardware vertex
    * program copies into the uniforms its constant program leaves free; a
    * fragment program copies only when it forms none. */
   const bool vs_dma = sw_stage == MESA_SHADER_VERTEX && hw &&
                       nir->info.stage == MESA_SHADER_VERTEX;
   /* An ordinary compute pipeline forms no preamble, so without copies
    * every thread loads its push data, dispatch base and descriptors from
    * memory, one dependent load after another. On native AGX3 its launch
    * copies them like a graphics stage's (hk_g17p_compute_uniform_ranges()),
    * including meta compute pipelines; on M5 one with a native constant
    * program does (hk_m5_compute_uniform_dma_ranges()). Compute-stage
    * programs of graphics keep their own launch ABI; precompiled library
    * helpers do not use this shader path. */
   const bool cs_dma = sw_stage == MESA_SHADER_COMPUTE &&
                       nir->info.stage == MESA_SHADER_COMPUTE;
   const bool fs_dma = backend_key.no_preamble &&
                       sw_stage == MESA_SHADER_FRAGMENT &&
                       nir->info.stage == MESA_SHADER_FRAGMENT;
   const bool ms_dma = backend_key.no_preamble &&
                       sw_stage == MESA_SHADER_MESH && hw &&
                       nir->info.stage == MESA_SHADER_MESH;
   if ((agx_chip_native_agx3(dev->dev.chip) &&
        (fs_dma || vs_dma || cs_dma || ms_dma)) ||
       (agx_chip_g17_m5(dev->dev.chip) &&
        (fs_dma || vs_dma || ms_dma || (cs_dma && m5_compute_cprog)))) {
      backend_key.g17p_uniform_dma = true;
      backend_key.g17p_dma_root = root;
      if (vs_dma)
         backend_key.preamble_root_size_B = shader->root_descriptor_size
            ? shader->root_descriptor_size : sizeof(struct hk_root_descriptor_table);
      backend_key.g17p_dma_set_mask =
         (uint8_t)BITFIELD_MASK(MIN2(set_count, 8));
      backend_key.g17p_dma_static_set_mask =
         static_set_mask & backend_key.g17p_dma_set_mask;
      backend_key.g17p_dma_buffers_B =
         hk_root_descriptor_offset(dynamic_buffers);
      backend_key.g17p_dma_buffer_count = HK_MAX_DYNAMIC_BUFFERS;
   }

   /* For now, sample shading is always dynamic. Indicate that. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.fs.uses_sample_shading)
      backend_key.fs.inside_sample_loop = true;

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key)
      backend_key.fs.nr_samples = agx_chip_hal300_path(dev->dev.chip)
                                    ? key->fs.m5_position_samples
                                    : key->fs.g17p_samples;

   /* Serialize compiles only while they print, so debug output
    * stays readable. Behaviour flags (native_uniforms, nopreamble, ...)
    * change no shared state; locking on them serialized every pipeline
    * compile across the application's threads (4 threads: 268 -> 973 ms
    * for the 193 captured Minecraft pipelines). */
   simple_mtx_t *lock = NULL;
   if (agx_get_compiler_debug() &
       (AGX_DBG_SHADERS | AGX_DBG_SHADERDB | AGX_DBG_VERBOSE |
        AGX_DBG_INTERNAL))
      lock = &hk_device_physical(dev)->debug_compile_lock;

   if (lock)
      simple_mtx_lock(lock);

   assert(nir->info.io_lowered);

   /* Preserve NIR for optional native inline blending, uniform-colour
    * blending and mandatory M5 sample shading whose split exports exceed the
    * register file. Native AGX3 inline blending captures the shader's
    * pre-preamble NIR during the standalone compile below so fast-link does
    * not repeat the pre-preamble optimization pipeline. */
   const bool preserve_raw_mono =
      (sw_stage == MESA_SHADER_FRAGMENT &&
       (agx_chip_native_or_m5(dev->dev.chip) ||
        agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2) &&
       hk_uniform_colour(nir)) ||
      (sw_stage == MESA_SHADER_FRAGMENT &&
       shader->info.fs.m5_inline_sample_shading);
   const bool g17p_early_z_mono_candidate =
      agx_chip_native_agx3(dev->dev.chip) &&
      shader->info.fs.epilog_key.write_z &&
      !shader->info.fs.epilog_key.write_s &&
      !nir->info.fs.uses_discard &&
      !nir->info.fs.early_fragment_tests &&
      !nir->info.fs.uses_sample_shading &&
      !(nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK));
   const bool capture_g17p_preopt_mono =
      keep_mono && !preserve_raw_mono && agx_chip_native_or_m5(dev->dev.chip) &&
      (agx_get_fs_structure_flags() & AGX_FS_STRUCTURE_INLINE_BLEND) &&
      sw_stage == MESA_SHADER_FRAGMENT &&
      nir->info.stage == MESA_SHADER_FRAGMENT &&
      !nir->info.fs.uses_sample_shading &&
      (!(key && key->fs.output_interface_later) || g17p_early_z_mono_candidate);

   if (preserve_raw_mono) {
      if (hk_serialize_nested_nir(nir, &shader->g17p_mono_nir,
                                  &shader->g17p_mono_nir_size)) {
         shader->g17p_mono_key = backend_key;
         shader->g17p_mono_preoptimized = false;
      }
      if (shader->info.fs.m5_inline_sample_shading) {
         if (!shader->g17p_mono_nir) {
            ralloc_free(nir);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         /* This compile supplies resource metadata only. Command recording
          * requires the complete inline program before any draw can run. */
         NIR_PASS(_, nir, agx_nir_lower_g17p_1x_sample_shading);
         backend_key.fs.inside_sample_loop = false;
      }
   }

   /* A native AGX3 or M5 API compute shader that shares nothing across its
    * workgroup may launch its big workgroups as smaller hardware workgroups
    * (agx_nir_lower_workgroup_split, hk dispatch_grid). */
   uint16_t launch_size[3] = {0};
   if (agx_chip_native_or_m5(dev->dev.chip) && sw_stage == MESA_SHADER_COMPUTE &&
       nir->info.stage == MESA_SHADER_COMPUTE && !nir->info.internal &&
       agx_workgroup_split_size(nir, launch_size))
      NIR_PASS(_, nir, agx_nir_lower_workgroup_split, launch_size);

   struct blob mono_blob;
   if (capture_g17p_preopt_mono)
      blob_init(&mono_blob);

   /* G17P hardware vertex programs (API VS, GS raster and native TES
    * variants) run per-draw uniform work once in a native vertex constant
    * program (e.g. ProjMat * ModelViewMat). On M5 kernels that advertise
    * render stage prefixes, omit the vertex constant program so non-spilling
    * vertex shaders stay free of TPS and can overlap earlier fragment work
    * through stage prefixes (hk_allow_vs_cprog()). A vertex shader whose
    * main body uses TPS anyway takes it after all
    * (hk_m5_vs_cprog_beside_main_tps()). */
   bool vs_cprog = hk_allow_vs_cprog(
      dev->dev.chip, agx_dev_native_graphics_preamble(&dev->dev),
      dev->dev.params.features, hw, nir->info.stage,
      shader->info.agx3_gen1_fragment_rq);
   bool compiled = vs_cprog &&
      hk_g17p_compile_vs_cprog(dev, &nir, &backend_key, shader);
   if (!compiled &&
       hk_m5_vs_cprog_beside_main_tps(dev->dev.chip, dev->dev.params.features,
                                      hw, nir->info.stage,
                                      shader->info.agx3_gen1_fragment_rq))
      compiled = hk_m5_compile_vs_cprog_beside_main_tps(dev, &nir, &backend_key,
                                                        shader, &vs_cprog);
   if (!compiled &&
       agx_chip_native_or_m5(dev->dev.chip) &&
       nir->info.stage == MESA_SHADER_FRAGMENT && !backend_key.no_preamble)
      compiled = hk_g17p_compile_fs_cprog(
         &nir, &backend_key, shader,
         capture_g17p_preopt_mono ? &mono_blob : NULL);
   /* An M5 compute constant program can need a form the AGX3 packer does not
    * encode, such as a 16-bit uniform write beside a used uniform half.
    * Compile such a kernel without its constant program, as M5 runs the
    * compute variants of graphics stages, rather than refusing the pipeline.
    * Kernels that compile with one are unchanged. */
   if (!compiled && compute_cprog && !backend_key.no_preamble) {
      nir_shader *attempt = nir_shader_clone(NULL, nir);
      compiled = attempt &&
                 agx_compile_shader_nir(attempt, &backend_key, &shader->b);
      const unsigned max_cprog_spill_B =
         g17p_compute_cprog ? AGX3_G17P_MAX_COMPUTE_SPILL_B : (1u << 16);
      const bool cprog_ok = hk_agx3_compute_cprog_supported(
         dev->dev.chip, agx_dev_native_compute_preamble(&dev->dev), sw_stage, &shader->info, &shader->b.info,
         max_cprog_spill_B);
      if (compiled && cprog_ok) {
         ralloc_free(nir);
         nir = attempt;
      } else {
         if (compiled) {
            const struct agx_shader_info *cinfo = &shader->b.info;

            mesa_logw("%s compute constant program not launchable "
                      "(preamble=%uB tps=%uB inputs=%uB gprs=%u "
                      "staging_known=%u/%u scratch=%uB local=%uB "
                      "textures=%u samplers=%u sampler_heap=%u "
                      "ray_traversal=%u res_info=%u); compiling without it",
                      agx_chip_name(dev->dev.chip), cinfo->preamble_size,
                      cinfo->preamble_scratch_size,
                      cinfo->agx3_preamble_inputs.storage_bytes,
                      cinfo->nr_preamble_gprs, cinfo->agx3_staging_known,
                      cinfo->agx3_preamble_staging_known,
                      cinfo->scratch_size, cinfo->local_size,
                      cinfo->texture_state_count,
                      cinfo->sampler_state_count, cinfo->uses_sampler_heap,
                      cinfo->uses_ray_traversal,
                      cinfo->uses_resource_info_query);
            free(shader->b.binary);
            compiled = false;
         } else {
            mesa_logw("%s compute constant program failed to compile (%s); "
                      "compiling without it",
                      agx_chip_name(dev->dev.chip),
                      agx_last_compile_refusal());
         }
         ralloc_free(attempt);
         memset(&shader->b, 0, sizeof(shader->b));
         backend_key.agx3_native_cprog = false;
         backend_key.no_preamble = true;
         /* On G17P, g17p_native_uniforms is set only when a preamble is
          * enabled while g17p_uniform_dma remains active for non-preamble
          * compute (hk_g17p_compute_uniform_ranges()). On M5, compute never
          * sets g17p_native_uniforms and enables g17p_uniform_dma only for
          * native constant programs (hk_m5_compute_uniform_dma_ranges()). */
         if (g17p_compute_cprog)
            backend_key.g17p_native_uniforms = false;
         else
            backend_key.g17p_uniform_dma = false;
      }
   }
   nir_shader *post_opt_mono = NULL;
   if (!compiled)
      compiled = agx_compile_shader_nir_capture_ex(
         nir, &backend_key, &shader->b,
         capture_g17p_preopt_mono ? &mono_blob : NULL,
         (capture_g17p_preopt_mono && backend_key.no_preamble)
            ? &post_opt_mono
            : NULL);

   if (capture_g17p_preopt_mono) {
      if (compiled && mono_blob.size && !mono_blob.out_of_memory) {
         if (hk_pack_nested_nir_bytes(mono_blob.data, mono_blob.size,
                                      MESA_SHADER_FRAGMENT,
                                      &shader->g17p_mono_nir,
                                      &shader->g17p_mono_nir_size)) {
            shader->g17p_mono_postopt_nir = post_opt_mono;
            post_opt_mono = NULL;
            shader->g17p_mono_key = backend_key;
            shader->g17p_mono_preoptimized = true;
         }
      }
      ralloc_free(post_opt_mono);
      blob_finish(&mono_blob);
   }

   if (lock)
      simple_mtx_unlock(lock);

   if (!compiled) {
      /* On G17P a refusal here is a missing AGX3 *instruction encoding*, and
       * it fails the whole shader closed.
       *
       * `AGX_MESA_DEBUG=shaders` makes the packer name the instruction it
       * refused, which is the only practical way to attribute one of these:
       *
       *    agx3_pack_binary.c:6740: no grounded AGX3 encoding for imad
       *      [d16:reg1 s0=16:reg1 s1=16:imm7 s2=16:imm3]
       *
       * The reproduction needs no hardware -- it runs under the G17P
       * drm-shim. */
      /* vk_errorf alone is invisible unless the application enabled debug
       * logging, so a refused shader reaches the application as a bare
       * VkResult and it typically crashes binding the pipeline that was never
       * created. Name the stage unconditionally: this is a driver gap, and
       * whoever hits it needs to know which shader hit it. */
      mesa_loge("AGX backend cannot encode %s shader for %s: %s",
                _mesa_shader_stage_to_string(sw_stage),
                agx_chip_name(dev->dev.chip),
                agx_last_compile_refusal()[0] ? agx_last_compile_refusal()
                                              : "no reason recorded");
      ralloc_free(nir);
      /* This path is reached from vkCreateGraphicsPipelines,
       * vkCreateComputePipelines and vkCreateShadersEXT.  None of the three
       * lists VK_ERROR_FEATURE_NOT_PRESENT among its return codes, so the old
       * value was outside the API contract for every caller.  The three legal
       * sets intersect in OUT_OF_HOST_MEMORY, OUT_OF_DEVICE_MEMORY, UNKNOWN
       * and VALIDATION_FAILED; UNKNOWN is the only one that describes a
       * backend that cannot encode an otherwise valid shader. */
      return vk_errorf(dev, VK_ERROR_UNKNOWN,
                       "AGX backend cannot encode shader for %s",
                       agx_chip_name(dev->dev.chip));
   }

   /* hk_lower_nir() already cleared info.ray_queries; the ray context of a
    * traversal shader is built for the API workgroup size, so keep it. The
    * rewritten builtins are exact for that size too. */
   if (launch_size[0] && !shader->b.info.uses_ray_traversal)
      memcpy(shader->b.info.launch_size, launch_size, sizeof(launch_size));

   /* Record the workgroup-coalescing proof only after backend compilation
    * confirms no ray traversal, split launch, shared/scratch memory, or
    * matrix16 usage was introduced. Compatible with native AGX3 compute
    * constant programs: agx_nir_opt_preamble sets load_workgroup_size_allowed
    * = false and never observes hardware workgroup dimensions. */
   if (wg_coalesce_cand && !shader->b.info.launch_size[0] &&
       !shader->b.info.uses_ray_traversal && !shader->b.info.local_size &&
       !shader->b.info.scratch_size &&
       !shader->b.info.agx3_spectpr_scratch_size &&
       !shader->b.info.uses_matrix16)
      shader->info.agx3_root_reads |= HK_ROOT_PROVEN_WG_COALESCE_SAFE;

   shader->code_ptr = shader->b.binary;
   shader->code_size = shader->b.info.binary_size;

   if (unlikely(dev->frame_anatomy))
      hk_frame_anatomy_dump_nir(dev, shader, nir, sw_stage);

   if (sw_stage == MESA_SHADER_FRAGMENT)
      shader->info.fs.g17p_samples = MAX2(backend_key.fs.nr_samples, 1);

   shader->info.stage = sw_stage;
   shader->info.writes_external_memory = writes_external_memory;
   shader->info.reads_images = reads_images;
   shader->info.writes_images = writes_images;
   shader->info.clip_distance_array_size = nir->info.clip_distance_array_size;
   shader->info.cull_distance_array_size = nir->info.cull_distance_array_size;
   shader->b.info.outputs = outputs;

   /* A geometry raster variant is a hardware vertex program too: software
    * geometry only changes how its input vertices were produced.  Build the
    * same byte-grounded VertexProgramVariant payload from the final UVS
    * layout, while leaving compute-only GS variants untouched. */
   if (agx_chip_agx3_path(dev->dev.chip) &&
       hw && shader->b.info.stage == MESA_SHADER_VERTEX) {
      struct hk_agx3_g17p_vertex_compile_info compiler_info;
      hk_g17p_vertex_compile_info_init(shader, vs_cprog, &compiler_info);
      /* On failure the program info is cleared, so the draw paths see no
       * vertex program variant and refuse the shader there. */
      if (dev->dev.chip == AGX_CHIP_G18G)
         hk_agx3_g17g_vertex_program_info(dev->dev.chip, &compiler_info,
                                          &shader->agx3_vdm_state_update);
      else
         hk_agx3_g17p_vertex_program_info(dev->dev.chip, &compiler_info,
                                          &shader->agx3_vdm_state_update);

      const bool hoist_in_ok =
         shader->b.info.agx3_preamble_in_size_halfs == 0 ||
         (shader->info.agx3_uses_root &&
          shader->b.info.agx3_preamble_in_base_half >=
             shader->info.agx3_root_uniform &&
          shader->b.info.agx3_preamble_in_base_half +
             shader->b.info.agx3_preamble_in_size_halfs <=
             shader->info.agx3_root_uniform + 4u);
      if (vs_cprog && dev->dev.chip != AGX_CHIP_G18G &&
          shader->b.info.has_preamble &&
          shader->b.info.agx3_preamble_hoistable && hoist_in_ok &&
          shader->agx3_vdm_state_update.source_layout ==
             AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT) {
         hk_shader_init_vdm_no_cprog(dev->dev.chip, shader);
         if (shader->agx3_vdm_state_update_no_cprog.source_layout ==
             AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT)
            hk_shader_save_preamble_nir(shader, nir);
      }
   }

   if (nir->constant_data_size > 0) {
      uint32_t data_size = align(nir->constant_data_size, HK_MIN_UBO_ALIGNMENT);

      void *data = malloc(data_size);
      if (data == NULL) {
         ralloc_free(nir);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      memcpy(data, nir->constant_data, nir->constant_data_size);

      assert(nir->constant_data_size <= data_size);
      memset(data + nir->constant_data_size, 0,
             data_size - nir->constant_data_size);

      shader->data_ptr = data;
      shader->data_size = data_size;
   }

   ralloc_free(nir);

   VkResult result = hk_init_link_ht(shader, sw_stage);
   if (result != VK_SUCCESS)
      return vk_error(dev, result);

   result = hk_upload_shader(dev, shader);
   if (result != VK_SUCCESS)
      return vk_error(dev, result);
   shader->compiled = true;
   return VK_SUCCESS;
}

static bool
hk_static_tests_variant_matches(const struct hk_shader *main,
                               const struct hk_shader *variant)
{
   return main->compiled && variant->compiled &&
          main->info.stage == MESA_SHADER_FRAGMENT &&
          variant->info.stage == MESA_SHADER_FRAGMENT &&
          main->info.fs.g17p_samples == 1 && variant->info.fs.g17p_samples == 1 &&
          !main->info.fs.static_tests && variant->info.fs.static_tests &&
          main->b.info.writes_sample_mask && variant->b.info.writes_sample_mask &&
          !variant->info.fs.epilog_key.write_z &&
          !variant->info.fs.epilog_key.write_s &&
          variant->b.info.depth_layout == FRAG_DEPTH_LAYOUT_UNCHANGED &&
          !variant->info.fs.epilog_key.loc_written &&
          !main->info.fs.has_input_attachments &&
          hk_shader_root_size(variant) <= hk_shader_root_size(main);
}

static void hk_shader_destroy(struct hk_device *dev, struct hk_shader *s,
                               bool owns_payload);

static VkResult
hk_compile_nir(struct hk_device *dev, const VkAllocationCallbacks *pAllocator,
               nir_shader *nir, VkShaderCreateFlagsEXT shader_flags,
               const struct vk_pipeline_robustness_state *rs,
               const union hk_key *key, enum hk_feature_key features,
               struct hk_shader *shader, mesa_shader_stage sw_stage, bool hw,
               nir_xfb_info *xfb_info, unsigned set_count,
               uint8_t static_set_mask)
{
   nir_shader *alternate = NULL;
   if (sw_stage == MESA_SHADER_FRAGMENT && key && key->fs.dynamic_tests &&
       key->fs.g17p_samples == 1 && !key->fs.force_sample_shading &&
       !key->fs.zs_self_dep &&
       nir->info.fs.uses_discard && !nir->info.fs.early_fragment_tests &&
       !nir->info.fs.uses_sample_shading && !nir->info.writes_memory &&
       !nir->info.outputs_written)
      alternate = nir_shader_clone(NULL, nir);

   VkResult result = hk_compile_nir_impl(dev, pAllocator, nir, shader_flags,
                                        rs, key, features, shader, sw_stage,
                                        hw, xfb_info, set_count, static_set_mask,
                                        true);
   if (!alternate)
      return result;
   if (result != VK_SUCCESS || !shader->b.info.writes_sample_mask) {
      ralloc_free(alternate);
      return result;
   }

   struct hk_shader *variant = calloc(1, sizeof(*variant));
   if (!variant) {
      ralloc_free(alternate);
      return result;
   }

   union hk_key static_key = *key;
   static_key.fs.static_tests = true;
   VkResult variant_result =
      hk_compile_nir_impl(dev, pAllocator, alternate, shader_flags, rs,
                          &static_key, features, variant, sw_stage, hw,
                          xfb_info, set_count, static_set_mask, false);
   if (variant_result == VK_SUCCESS &&
       hk_static_tests_variant_matches(shader, variant)) {
      shader->static_tests_variant = variant;
   } else {
      hk_shader_destroy(dev, variant, true);
      free(variant);
   }
   return result;
}

static const struct vk_shader_ops hk_shader_ops;

struct hk_shader *
hk_g17p_layout_shader_create(struct hk_device *dev, const struct hk_shader *api,
                             struct agx_shader_part *part)
{
   struct hk_shader *s = malloc(sizeof(*s));
   if (!s)
      return NULL;

   /* Everything but the program and its uniform layout is the API shader's:
    * the draw still builds link keys, varyings and constant data from it.
    * The copy shares the API shader's constant data, owns its code and
    * links nothing itself. */
   *s = *api;
   s->b = *part;
   part->binary = NULL;
   s->code_ptr = s->b.binary;
   s->code_size = s->b.info.binary_size;
   s->code_is_bo_mapped = false;
   s->bo = NULL;
   s->bo_offset = 0;
   s->preamble_addr = 0;
   memset(&s->linked, 0, sizeof(s->linked));
   s->only_linked = NULL;
   s->uvs_linked = NULL;
   s->g17p_mono_nir = NULL;
   s->g17p_mono_nir_size = 0;
   s->g17p_mono_postopt_nir = NULL;
   s->g17p_mono_preoptimized = false;
   s->local_read_nir = NULL;
   s->local_read_nir_size = 0;
   s->preamble_nir = NULL;
   s->preamble_nir_size = 0;
   s->preamble_cs = NULL;
   s->preamble_cs_attempted = false;

   if (s->b.info.has_preamble || s->b.info.rodata.size_16) {
      const size_t size = s->b.info.binary_size;
      s->bo = size ? hk_code_alloc(dev, size, &s->bo_offset) : NULL;
      if (!s->bo) {
         free(s->b.binary);
         free(s);
         return NULL;
      }
      memcpy((uint8_t *)agx_bo_map(s->bo) + s->bo_offset, s->b.binary, size);
      agx_bo_assert_range(s->bo, s->bo_offset, size);
      s->preamble_addr = hk_shader_code_va(s) + s->b.info.preamble_offset;
      hk_shader_alias_bo_code(s);
   }
   return s;
}

struct hk_shader *
hk_g17p_layout_shader_create_local_read(struct hk_device *dev,
                                        const struct hk_shader *api,
                                        struct agx_shader_part *part)
{
   struct hk_shader *s = hk_g17p_layout_shader_create(dev, api, part);
   if (!s)
      return NULL;

   const struct hk_local_read_shader_meta *meta = &api->local_read_meta;
   s->info.fs.epilog_key = meta->epilog_key;
   s->info.fs.colour_unit_range = meta->g17p_colour_unit_range;
   s->info.fs.static_tests = meta->static_tests;
   s->info.fs.may_kill = meta->may_kill;
   s->info.fs.a2c_in_main = meta->a2c_in_main;
   s->info.fs.early_fragment_tests = meta->early_fragment_tests;
   s->info.fs.writes_memory = meta->writes_memory;
   s->info.writes_external_memory = meta->writes_external_memory;
   s->info.reads_images = meta->reads_images;
   s->info.writes_images = meta->writes_images;
   s->info.set_count = meta->set_count;
   s->info.agx3_uses_root = meta->agx3_uses_root;
   s->info.agx3_root_reads = meta->agx3_root_reads;
   s->info.agx3_dynbuf_reads = meta->agx3_dynbuf_reads;
   s->info.agx3_push_read_dwords = meta->agx3_push_read_dwords;
   s->info.agx3_root_uniform = meta->agx3_root_uniform;
   s->info.agx3_gen1_fragment_rq = false;
   s->info.agx3_combined_sampler_valid = meta->agx3_combined_sampler_valid;
   s->info.agx3_combined_sampler = meta->agx3_combined_sampler;
   s->info.agx3_txf_texture_valid = meta->agx3_txf_texture_valid;
   s->info.agx3_txf_texture = meta->agx3_txf_texture;
   s->info.agx3_storage_image_valid = meta->agx3_storage_image_valid;
   s->info.agx3_storage_image = meta->agx3_storage_image;
   s->info.agx3_sampled_storage_valid = meta->agx3_sampled_storage_valid;
   s->info.agx3_sampled_storage = meta->agx3_sampled_storage;
   s->info.agx3_indexed_sampler_valid = meta->agx3_indexed_sampler_valid;
   s->info.agx3_indexed_storage_valid = meta->agx3_indexed_storage_valid;
   s->info.agx3_indexed_storage = meta->agx3_indexed_storage;
   return s;
}

void
hk_g17p_layout_shader_destroy(struct hk_device *dev, struct hk_shader *layout)
{
   if (!layout)
      return;

   if (!layout->code_is_bo_mapped)
      free(layout->b.binary);
   agx_bo_unreference(&dev->dev, layout->bo);
   free(layout);
}

static void
hk_destroy_linked_shader(struct hk_device *dev, struct hk_linked_shader *linked)
{
   hk_g17p_linked_compute_cache_finish(linked);
   hk_g17p_linked_graphics_cache_finish(dev, linked);
   agx_bo_unreference(&dev->dev, linked->b.bo);
   hk_g17p_layout_shader_destroy(dev, linked->g17p_layout);
   if (linked->variant_source) {
      if (!linked->variant_source->code_is_bo_mapped)
         free(linked->variant_source->b.binary);
      agx_bo_unreference(&dev->dev, linked->variant_source->bo);
   }
   ralloc_free(linked);
}

static void
hk_shader_destroy(struct hk_device *dev, struct hk_shader *s,
                  bool owns_payload)
{
   if (owns_payload) {
      if (!s->code_is_bo_mapped)
         free((void *)s->code_ptr);
      free((void *)s->data_ptr);
      agx_bo_unreference(&dev->dev, s->bo);
   }

   simple_mtx_destroy(&s->linked.lock);
   free(s->g17p_mono_nir);
   s->g17p_mono_nir = NULL;
   ralloc_free(s->g17p_mono_postopt_nir);
   s->g17p_mono_postopt_nir = NULL;
   s->g17p_mono_preoptimized = false;
   free(s->local_read_nir);
   s->local_read_nir = NULL;
   s->local_read_nir_size = 0;
   free(s->preamble_nir);
   s->preamble_nir = NULL;
   s->preamble_nir_size = 0;
   if (s->preamble_cs) {
      hk_shader_destroy(dev, s->preamble_cs, true);
      free(s->preamble_cs);
      s->preamble_cs = NULL;
   }
   s->preamble_cs_attempted = false;

   if (s->only_linked)
      hk_destroy_linked_shader(dev, s->only_linked);

   if (s->uvs_linked) {
      hash_table_foreach(s->uvs_linked, entry) {
         hk_destroy_linked_shader(dev, entry->data);
      }
      _mesa_hash_table_destroy(s->uvs_linked, NULL);
   }

   memset(s->linked.fast, 0, sizeof(s->linked.fast));
   memset(s->linked.fast_hash, 0, sizeof(s->linked.fast_hash));
   s->linked.fast_count = 0;

   if (s->linked.ht) {
      hash_table_foreach(s->linked.ht, entry) {
         hk_destroy_linked_shader(dev, entry->data);
      }
      _mesa_hash_table_destroy(s->linked.ht, NULL);
   }
   if (s->static_tests_variant) {
      hk_shader_destroy(dev, s->static_tests_variant, true);
      free(s->static_tests_variant);
   }
}

static void
hk_shader_binary_cache_entry_destroy(
   struct hk_device *dev, struct hk_shader_binary_cache_entry *entry)
{
   hk_api_shader_destroy(&dev->vk, &entry->shader->vk, NULL);
   free(entry->binary);
   free(entry);
}

static void
hk_shader_binary_cache_entry_unref(
   struct hk_device *dev, struct hk_shader_binary_cache_entry *entry)
{
   if (p_atomic_dec_zero(&entry->refcount))
      hk_shader_binary_cache_entry_destroy(dev, entry);
}
static void hk_fs_sample_source_destroy(struct hk_fs_sample_source *src);

static void
hk_border_source_destroy(struct hk_device *dev, struct hk_border_source *src)
{
   if (!src)
      return;
   if (src->twin)
      hk_api_shader_destroy(&dev->vk, &src->twin->vk, NULL);
   simple_mtx_destroy(&src->lock);
   free(src->nir);
   free(src);
}

void
hk_api_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                      const VkAllocationCallbacks *pAllocator)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   const bool owns_payload = obj->binary_cache_entry == NULL;
   const uint32_t owned_mask =
      obj->sample_source ? obj->sample_source->owned_mask : 0;

   hk_foreach_variant(obj, shader) {
      const unsigned i = shader - obj->variants;
      hk_shader_destroy(dev, shader,
                        owns_payload || (owned_mask & BITFIELD_BIT(i)));
   }

   hk_fs_sample_source_destroy(obj->sample_source);
   hk_border_source_destroy(dev, obj->border_source);
   hk_border_source_destroy(dev, obj->min_lod_source);
   hk_border_source_destroy(dev, obj->sparse_bda_source);
   for (struct hk_mesh_fs_twin *twin = obj->mesh_twins, *next; twin;
        twin = next) {
      next = twin->next;
      hk_api_shader_destroy(&dev->vk, &twin->shader->vk, NULL);
      free(twin);
   }
   hk_border_source_destroy(dev, obj->mesh_source);
   hk_border_source_destroy(dev, obj->fbl_source);

   if (obj->byte_stencil) {
      hk_shader_destroy(dev, &obj->byte_stencil->shader, owns_payload);
      free(obj->byte_stencil);
   }
   if (obj->stencil_2d) {
      hk_shader_destroy(dev, &obj->stencil_2d->shader, owns_payload);
      hk_compute_pair_producer_unref(obj->stencil_2d->sobel_nms);
      free(obj->stencil_2d);
   }
   if (obj->compute_opt) {
      hk_shader_destroy(dev, &obj->compute_opt->shader, owns_payload);
      free(obj->compute_opt);
   }

   ralloc_free(obj->compute_pair);
   hk_compute_pair_producer_unref(obj->compute_pair_producer);
   if (obj->identity_copy4) {
      hk_shader_destroy(dev, obj->identity_copy4, true);
      free(obj->identity_copy4);
   }
   if (obj->im2col_vec4) {
      hk_shader_destroy(dev, obj->im2col_vec4, true);
      free(obj->im2col_vec4);
   }
   if (obj->depthwise_vec4) {
      hk_shader_destroy(dev, obj->depthwise_vec4, true);
      free(obj->depthwise_vec4);
   }
   if (obj->gemm_cmat16) {
      hk_shader_destroy(dev, obj->gemm_cmat16, true);
      free(obj->gemm_cmat16);
   }
   if (obj->gemm_cmat32) {
      hk_shader_destroy(dev, obj->gemm_cmat32, true);
      free(obj->gemm_cmat32);
   }
   if (obj->gemm_cmat64) {
      hk_shader_destroy(dev, obj->gemm_cmat64, true);
      free(obj->gemm_cmat64);
   }
   if (obj->tensor_op_primary) {
      hk_shader_destroy(dev, obj->tensor_op_primary, true);
      free(obj->tensor_op_primary);
   }
   if (obj->tensor_op_secondary) {
      hk_shader_destroy(dev, obj->tensor_op_secondary, true);
      free(obj->tensor_op_secondary);
   }

   if (obj->binary_cache_entry)
      hk_shader_binary_cache_entry_unref(dev, obj->binary_cache_entry);

   vk_shader_free(&dev->vk, pAllocator, &obj->vk);
}

void
hk_shader_binary_cache_finish(struct hk_device *dev)
{
   const uint32_t count = dev->shader_binary_cache.count;
   dev->shader_binary_cache.count = 0;
   for (unsigned i = 0; i < count; ++i) {
      struct hk_shader_binary_cache_entry *entry =
         dev->shader_binary_cache.entries[i];
      dev->shader_binary_cache.entries[i] = NULL;
      if (entry)
         hk_shader_binary_cache_entry_unref(dev, entry);
   }

   u_rwlock_destroy(&dev->shader_binary_cache.lock);
}

/*
 * A draw that runs geometry or tessellation allocates the 128 MB geometry heap,
 * and until now that allocation was reached only from inside vkCmdDraw().  It
 * costs 15.5 ms on G17P, so the first such draw in a process paid a 15.5 ms
 * stall mid-render-pass while every later draw with the same shaders cost
 * ~110 us.  The heap depends on nothing but the device, so pull it forward to
 * the creation of the stage that will need it -- a creation-time allocation is
 * where a client expects to pay for one.  hk_heap() keeps its own
 * util_call_once(), so this is a warm-up, not a new requirement.
 */
static VkResult
hk_shader_prepare_device_for_stage(struct hk_device *dev,
                                   mesa_shader_stage stage)
{
   if (stage == MESA_SHADER_GEOMETRY || stage == MESA_SHADER_TESS_EVAL)
      return hk_device_ensure_geometry_heap(dev);

   return VK_SUCCESS;
}

static bool hk_widen_integer_io(nir_builder *b, nir_intrinsic_instr *intr,
                                void *data);

static bool
hk_nir_src_is_sample_id(nir_src src)
{
   nir_scalar s = nir_scalar_resolved(src.ssa, 0);
   for (unsigned depth = 0; depth < 8; ++depth) {
      nir_instr *instr = nir_def_instr(s.def);
      if (instr->type == nir_instr_type_intrinsic) {
         return nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_sample_id;
      }
      if (instr->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_u2u16:
      case nir_op_u2u32:
      case nir_op_i2i16:
      case nir_op_i2i32:
         s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         continue;
      default:
         return false;
      }
   }
   return false;
}

static bool
hk_nir_subpass_deref_info(nir_deref_instr *deref, nir_variable **var_out,
                          unsigned *elem_out)
{
   unsigned elem = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false;
      elem = nir_src_as_uint(deref->arr.index);
      deref = nir_deref_instr_parent(deref);
   }
   if (!deref || deref->deref_type != nir_deref_type_var)
      return false;
   if (elem > UINT16_MAX)
      return false;

   *var_out = deref->var;
   *elem_out = elem;
   return true;
}

static bool
hk_nir_scan_input_attachments(const nir_shader *nir,
                              struct hk_local_read_info *out, bool *has_any)
{
   memset(out, 0, sizeof(*out));
   *has_any = false;

   nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image) {
      const struct glsl_type *type = glsl_without_array(var->type);
      if (glsl_type_is_image(type)) {
         const enum glsl_sampler_dim dim = glsl_get_sampler_dim(type);
         if (dim == GLSL_SAMPLER_DIM_SUBPASS ||
             dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
            *has_any = true;
      }
   }

   bool eligible = true;
   unsigned other_samples = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_image_deref_load:
         case nir_intrinsic_image_deref_sparse_load:
         case nir_intrinsic_image_deref_store:
         case nir_intrinsic_image_deref_size:
         case nir_intrinsic_image_deref_samples:
         case nir_intrinsic_image_deref_samples_identical:
         case nir_intrinsic_image_deref_descriptor_amd:
         case nir_intrinsic_image_deref_load_param_intel:
            break;
         default:
            continue;
         }

         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!deref)
            continue;
         nir_variable *var = nir_deref_instr_get_variable(deref);
         if (!var)
            continue;
         const struct glsl_type *type = glsl_without_array(var->type);
         if (!glsl_type_is_image(type))
            continue;
         const enum glsl_sampler_dim dim = glsl_get_sampler_dim(type);
         if (dim != GLSL_SAMPLER_DIM_SUBPASS &&
             dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
            continue;

         *has_any = true;
         if (!eligible)
            continue;

         if (intr->intrinsic != nir_intrinsic_image_deref_load) {
            eligible = false;
            continue;
         }

         nir_variable *base_var = NULL;
         unsigned elem = 0;
         if (!hk_nir_subpass_deref_info(deref, &base_var, &elem)) {
            eligible = false;
            continue;
         }

         const unsigned ia_idx = base_var->data.index + elem;
         if (ia_idx >= HK_MAX_RTS || base_var->data.descriptor_set >= HK_MAX_SETS ||
             base_var->data.binding > UINT16_MAX) {
            eligible = false;
            continue;
         }

         /* Only zero input-attachment offset can read the current pixel tile. */
         for (unsigned c = 0; c < 2; ++c) {
            nir_scalar off = nir_scalar_resolved(intr->src[1].ssa, c);
            if (!nir_scalar_is_const(off) || nir_scalar_as_int(off) != 0) {
               eligible = false;
               break;
            }
         }
         if (!eligible)
            continue;

         if (intr->def.bit_size != 16 && intr->def.bit_size != 32) {
            eligible = false;
            continue;
         }

         const enum glsl_base_type base_type =
            glsl_get_sampler_result_type(type);
         if (base_type != GLSL_TYPE_FLOAT && base_type != GLSL_TYPE_FLOAT16 &&
             base_type != GLSL_TYPE_INT && base_type != GLSL_TYPE_INT16 &&
             base_type != GLSL_TYPE_UINT && base_type != GLSL_TYPE_UINT16) {
            eligible = false;
            continue;
         }

         const bool is_ms = dim == GLSL_SAMPLER_DIM_SUBPASS_MS;
         bool ms_by_sample_id = false;
         if (is_ms) {
            nir_scalar sample = nir_scalar_resolved(intr->src[2].ssa, 0);
            if (hk_nir_src_is_sample_id(intr->src[2])) {
               ms_by_sample_id = true;
            } else if (nir_scalar_is_const(sample) &&
                       nir_scalar_as_uint(sample) == 0) {
               /* Constant sample 0 is valid only for 1x attachments; leave
                * ms_by_sample_id false so >1x draws fall back to DRAM. */
               ms_by_sample_id = false;
            } else {
               eligible = false;
               continue;
            }
         }

         bool found = false;
         for (unsigned i = 0; i < out->binding_count; ++i) {
            const struct hk_local_read_binding *b = &out->bindings[i];
            if (b->ia_idx == ia_idx && b->set == base_var->data.descriptor_set &&
                b->binding == base_var->data.binding && b->elem == elem) {
               found = true;
               break;
            }
         }
         if (!found) {
            if (out->binding_count >= HK_MAX_LOCAL_READ_BINDINGS) {
               eligible = false;
               continue;
            }
            out->bindings[out->binding_count++] = (struct hk_local_read_binding){
               .ia_idx = ia_idx,
               .set = base_var->data.descriptor_set,
               .is_ms = is_ms,
               .binding = base_var->data.binding,
               .elem = elem,
            };
         }

         out->ia_mask |= BITFIELD_BIT(ia_idx);
         if (!ms_by_sample_id)
            other_samples |= BITFIELD_BIT(ia_idx);
      }
   }

   /* Every access to a multisample input must refer to the current sample. */
   out->ms_mask = out->ia_mask & ~other_samples;
   if (!eligible || !out->ia_mask) {
      memset(out, 0, sizeof(*out));
      return false;
   }
   return true;
}

static void
hk_nir_lower_input_attachments_to_outputs(nir_shader *nir)
{
   bool uses_ms_sample_id = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_image_deref_load)
            continue;

         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!deref)
            continue;
         nir_variable *var = NULL;
         unsigned elem = 0;
         if (!hk_nir_subpass_deref_info(deref, &var, &elem))
            continue;

         const struct glsl_type *type = glsl_without_array(var->type);
         if (!glsl_type_is_image(type))
            continue;
         const enum glsl_sampler_dim dim = glsl_get_sampler_dim(type);
         if (dim != GLSL_SAMPLER_DIM_SUBPASS &&
             dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
            continue;

         if (dim == GLSL_SAMPLER_DIM_SUBPASS_MS &&
             hk_nir_src_is_sample_id(intr->src[2]))
            uses_ms_sample_id = true;

         nir_alu_type base_type;
         switch (glsl_get_sampler_result_type(type)) {
         case GLSL_TYPE_INT:
         case GLSL_TYPE_INT16:
            base_type = nir_type_int;
            break;
         case GLSL_TYPE_UINT:
         case GLSL_TYPE_UINT16:
            base_type = nir_type_uint;
            break;
         default:
            base_type = nir_type_float;
            break;
         }

         const unsigned ia_idx = var->data.index + elem;
         nir_io_semantics sem = {
            .location = FRAG_RESULT_DATA0 + ia_idx,
            .num_slots = 1,
            .fb_fetch_output = true,
         };

         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def *load = nir_load_output(
            &b, intr->def.num_components, intr->def.bit_size, nir_imm_int(&b, 0),
            .base = 0, .component = 0, .io_semantics = sem,
            .dest_type = base_type | intr->def.bit_size);
         nir_def_replace(&intr->def, load);

         nir->info.outputs_read |= BITFIELD64_BIT(sem.location);
         nir->info.fs.uses_fbfetch_output = true;
      }
   }

   if (uses_ms_sample_id)
      nir->info.fs.uses_sample_shading = true;

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_uniform | nir_var_image,
            NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* Prepare the optional monolithic tile-memory local_read NIR for a fragment
 * shader variant. Consumes `nir`. On any rejection, frees `nir` and leaves
 * shader->local_read_nir NULL so draws fall back cleanly to DRAM texture loads. */
static void
hk_prepare_local_read_nir(struct hk_device *dev, nir_shader *nir,
                          const struct hk_local_read_info *lr_info,
                          const struct vk_pipeline_robustness_state *rs,
                          const union hk_key *key, enum hk_feature_key features,
                          unsigned set_count, uint8_t static_set_mask,
                          struct hk_shader *shader)
{
   if (!nir)
      return;

   if (!hk_local_read_tilebuffer(dev->dev.chip) || nir->info.internal ||
       (key && key->fs.zs_self_dep) || hk_nir_has_ray_query(nir) ||
       (nir->info.outputs_written &
        (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
         BITFIELD64_BIT(FRAG_RESULT_STENCIL) |
         BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)))) {
      ralloc_free(nir);
      return;
   }

   const bool agx2 = agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2;
   const bool force_samples = key && key->fs.force_sample_shading;
   const bool sample_rate = nir->info.fs.uses_sample_shading || (agx2 && force_samples);
   const unsigned native_samples =
      key ? hk_native_fs_samples(dev->dev.chip, &key->fs) : 0;
   /* An AGX2 sample-rate program gets its loop bound from the draw's epilog
    * key after its tile loads and stores have been combined into one shader. */
   const bool dynamic_samples = agx2 && sample_rate;
   const unsigned lr_samples = native_samples ? native_samples : (sample_rate ? 0 : 1);
   if (!lr_samples && !dynamic_samples) {
      ralloc_free(nir);
      return;
   }

   if (nir->constant_data_size > shader->data_size ||
       (nir->constant_data_size &&
        (!shader->data_ptr ||
         memcmp(nir->constant_data, shader->data_ptr,
                nir->constant_data_size) != 0))) {
      ralloc_free(nir);
      return;
   }

   nir->info.fs.uses_sample_shading |= force_samples;
   if (lr_samples == 1)
      NIR_PASS(_, nir, agx_nir_lower_g17p_1x_sample_shading);
   if (agx_chip_g17_m5(dev->dev.chip) && lr_samples > 4)
      NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics_wide, false);
   else
      NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics, false);

   if (lr_samples != 1 && nir->info.fs.uses_sample_shading &&
       nir->info.fs.uses_discard) {
      ralloc_free(nir);
      return;
   }

   struct hk_local_read_shader_meta meta = {0};
   meta.writes_external_memory = hk_shader_writes_external_memory(nir);
   meta.reads_images = hk_shader_reads_images(nir);
   meta.writes_images = hk_shader_writes_images(nir);
   meta.may_kill = hk_fs_may_kill(nir);

   if (agx_chip_native_or_g18g(dev->dev.chip)) {
      nir_shader *candidate =
         !dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind &&
               !(features & HK_FEAT_DESCRIPTOR_BUFFER) &&
               agx_nir_g17p_combined_sampler_candidate(nir, false)
            ? nir_shader_clone(NULL, nir)
            : NULL;
      struct agx_g17p_combined_sampler_binding binding;
      if (candidate &&
          agx_nir_lower_g17p_combined_sampler(candidate, &binding, false)) {
         ralloc_free(nir);
         nir = candidate;
         meta.agx3_combined_sampler_valid = true;
         meta.agx3_combined_sampler = binding;
         set_count = 0;
      } else {
         ralloc_free(candidate);
         if (agx_nir_lower_g17p_indexed_samplers(nir, false))
            meta.agx3_indexed_sampler_valid = true;
      }
   } else if (agx_chip_g17_m5(dev->dev.chip) &&
              agx_nir_lower_g17g_indexed_reads(nir)) {
      meta.agx3_indexed_sampler_valid = true;
   }

   meta.writes_memory = nir->info.writes_memory;
   meta.early_fragment_tests = nir->info.fs.early_fragment_tests;

   NIR_PASS(_, nir, agx_nir_lower_discard_zs_emit);
   if (agx_chip_native_agx3(dev->dev.chip))
      meta.g17p_colour_unit_range = agx_nir_fs_colour_outputs_unit_range(nir);

   NIR_PASS(_, nir, agx_nir_lower_fs_output_to_epilog_for_device, dev->dev.chip,
            &meta.epilog_key);
   if (agx_chip_g17_m5(dev->dev.chip)) {
      NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_m5, true);
   } else if (agx_chip_native_agx3(dev->dev.chip)) {
      NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_g17p, NULL);
   } else {
      NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred);
   }

   const bool fold_tests = key && key->fs.static_tests &&
                           !meta.epilog_key.write_z && !meta.epilog_key.write_s;
   if (fold_tests) {
      bool folded = false;
      NIR_PASS(folded, nir, nir_shader_intrinsics_pass, hk_fold_tests_zs,
               nir_metadata_control_flow, NULL);
      meta.static_tests = folded;
   }

   NIR_PASS(_, nir, agx_nir_apply_api_mask_to_force_early, dev->dev.chip);
   if (lr_samples)
      NIR_PASS(_, nir, agx_nir_specialize_sample_count, lr_samples);

   if (!nir->info.fs.uses_sample_shading)
      NIR_PASS(_, nir, agx_nir_lower_fs_active_samples_to_register);

   NIR_PASS(_, nir, agx_nir_lower_interpolation, true);
   if (agx_chip_native_agx3(dev->dev.chip)) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_g17p_lower_is_first_fan,
               nir_metadata_control_flow,
               (void *)(uintptr_t)(key && key->fs.static_non_first_fan));
   }

   unsigned root = AGX_ABI_FUNI_ROOT;
   meta.set_count = set_count;
   meta.agx3_root_uniform = root;

   NIR_PASS(_, nir, hk_lower_uvs_index, MESA_SHADER_FRAGMENT, 0, 0);
   meta.agx3_uses_root = hk_nir_uses_root(nir);
   meta.agx3_root_reads =
      hk_nir_root_reads(nir, &meta.agx3_dynbuf_reads,
                        &meta.agx3_push_read_dwords, NULL);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_uniforms,
            nir_metadata_control_flow, &root);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_g17p_lower_storage_records,
            nir_metadata_control_flow, NULL);

   const bool fs_reads_descriptors =
      nir->info.num_ubos || nir->info.num_ssbos || nir->info.num_textures ||
      nir->info.num_images || hk_nir_has_tex(nir);
   const bool m5_fs_cprog =
      agx_chip_g17_m5(dev->dev.chip) && fs_reads_descriptors &&
      !nir->info.fs.uses_sample_shading;

   struct agx_shader_key backend_key = {
      .reserved_preamble = root + (4 * (1 + set_count)),
      .dev = agx_gather_device_key(&dev->dev),
      .no_stop = false,
      .has_scratch = true,
      .promote_constants = true,
      .promote_textures = true,
      .checked_offsets =
         rs && (rs->storage_buffers !=
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
                rs->uniform_buffers !=
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT),
      .no_preamble =
         (agx_chip_g17_m5(dev->dev.chip) && !m5_fs_cprog) ||
         (agx_chip_native_agx3(dev->dev.chip) &&
          (!agx_dev_native_graphics_preamble(&dev->dev) ||
           !fs_reads_descriptors)),
   };
   backend_key.g17p_native_uniforms =
      (agx_chip_native_agx3(dev->dev.chip) || m5_fs_cprog) &&
      !backend_key.no_preamble;
   if (backend_key.no_preamble) {
      backend_key.g17p_uniform_dma = true;
      backend_key.g17p_dma_root = root;
      backend_key.g17p_dma_set_mask =
         (uint8_t)BITFIELD_MASK(MIN2(set_count, 8));
      backend_key.g17p_dma_static_set_mask =
         static_set_mask & backend_key.g17p_dma_set_mask;
      backend_key.g17p_dma_buffers_B =
         hk_root_descriptor_offset(dynamic_buffers);
      backend_key.g17p_dma_buffer_count = HK_MAX_DYNAMIC_BUFFERS;
   }
   backend_key.fs.nr_samples = lr_samples;

   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, false);
   if (!blob.out_of_memory) {
      shader->local_read_nir = malloc(blob.size);
      if (shader->local_read_nir) {
         memcpy(shader->local_read_nir, blob.data, blob.size);
         shader->local_read_nir_size = blob.size;
         shader->local_read_key = backend_key;
         shader->local_read = *lr_info;
         shader->local_read.uses_sample_shading =
            nir->info.fs.uses_sample_shading;
         shader->local_read_meta = meta;
      }
   }
   blob_finish(&blob);
   ralloc_free(nir);
}

static VkResult
hk_fs_sample_source_init(struct hk_api_shader *obj, const nir_shader *nir,
                         const nir_shader *lr_nir,
                         const struct hk_local_read_info *lr_info,
                         bool has_input_attachments, const union hk_key *key,
                         const struct vk_shader_compile_info *info,
                         enum hk_feature_key features,
                         uint8_t static_set_mask)
{
   struct hk_fs_sample_source *src = calloc(1, sizeof(*src));
   if (!src)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (!hk_serialize_nested_nir(nir, &src->nir, &src->nir_size)) {
      free(src);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   if (lr_nir && lr_info && lr_info->ia_mask) {
      if (hk_serialize_nested_nir(lr_nir, &src->lr_nir, &src->lr_nir_size))
         src->lr_info = *lr_info;
   }
   src->has_input_attachments = has_input_attachments;

   simple_mtx_init(&src->lock, mtx_plain);
   src->key = *key;
   src->flags = info->flags;
   src->robustness = *info->robustness;
   src->features = features;
   src->set_layout_count = info->set_layout_count;
   src->static_set_mask = static_set_mask;
   obj->sample_source = src;
   return VK_SUCCESS;
}

static void
hk_fs_sample_source_destroy(struct hk_fs_sample_source *src)
{
   if (!src)
      return;
   simple_mtx_destroy(&src->lock);
   free(src->nir);
   free(src->lr_nir);
   free(src);
}

nir_shader *
hk_deserialize_nested_nir(void *mem_ctx, const void *data, size_t size,
                          mesa_shader_stage stage)
{
   void *uncompressed = NULL;
   const void *nir_data = data;
   size_t nir_size = size;

#ifdef HAVE_COMPRESSION
   if (size >= sizeof(struct hk_nested_nir_header)) {
      struct hk_nested_nir_header hdr;
      memcpy(&hdr, data, sizeof(hdr));
      if (hdr.magic == HK_NESTED_NIR_COMPRESSED_MAGIC) {
         const size_t comp_size = size - sizeof(hdr);
         const uint8_t *comp = (const uint8_t *)data + sizeof(hdr);
         if (!comp_size || !hdr.raw_size ||
             hdr.raw_size > HK_NESTED_NIR_MAX_RAW_BYTES ||
             hdr.stage != (uint32_t)stage ||
             util_hash_crc32(comp, comp_size) != hdr.crc32)
            return NULL;

         uncompressed = malloc(hdr.raw_size);
         if (!uncompressed)
            return NULL;
         if (!util_compress_inflate(comp, comp_size, uncompressed,
                                    hdr.raw_size)) {
            free(uncompressed);
            return NULL;
         }
         nir_data = uncompressed;
         nir_size = hdr.raw_size;
      }
   }
#endif

   struct blob_reader reader;
   blob_reader_init(&reader, nir_data, nir_size);
   nir_shader *nir = nir_deserialize(mem_ctx, &agx_nir_options, &reader);
   free(uncompressed);
   if (nir && (reader.overrun || reader.current != reader.end ||
               nir->info.stage != stage || !nir_shader_get_entrypoint(nir))) {
      ralloc_free(nir);
      return NULL;
   }
   return nir;
}

/* A source a shader cannot draw without (a sample-variant or twin source) is
 * checked when the shader is imported: a binary that holds a bad one is
 * refused, and a cache entry that does is compiled again. Optional programs
 * are checked when first built, since they fall back when missing.
 */
static bool
hk_nested_nir_valid(const void *data, size_t size, mesa_shader_stage stage)
{
#ifdef HAVE_COMPRESSION
   if (size >= sizeof(struct hk_nested_nir_header)) {
      struct hk_nested_nir_header hdr;
      memcpy(&hdr, data, sizeof(hdr));
      if (hdr.magic == HK_NESTED_NIR_COMPRESSED_MAGIC) {
         const size_t comp_size = size - sizeof(hdr);
         const uint8_t *comp = (const uint8_t *)data + sizeof(hdr);
         return comp_size > 0 && hdr.raw_size > 0 &&
                hdr.raw_size <= HK_NESTED_NIR_MAX_RAW_BYTES &&
                hdr.stage == (uint32_t)stage &&
                util_hash_crc32(comp, comp_size) == hdr.crc32;
      }
   }
#endif
   nir_shader *nir = hk_deserialize_nested_nir(NULL, data, size, stage);
   ralloc_free(nir);
   return nir != NULL;
}

/* Compile the `samples` variant of obj from nir, which it consumes. */
static VkResult
hk_compile_fs_sample_variant(struct hk_device *dev,
                             const VkAllocationCallbacks *pAllocator,
                             nir_shader *nir, struct hk_api_shader *obj,
                             unsigned samples)
{
   struct hk_fs_sample_source *src = obj->sample_source;
   const unsigned i = util_logbase2(samples);
   union hk_key key = src->key;
   key.fs.g17p_samples = samples;
   if (agx_chip_hal300_path(dev->dev.chip))
      key.fs.m5_position_samples = samples;

   if (samples > 1 && nir->info.fs.uses_sample_shading &&
       !hk_native_sample_shading_supported(nir, &key.fs, dev->dev.chip)) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_UNKNOWN);
   }

   if (samples == 1)
      NIR_PASS(_, nir, agx_nir_lower_g17p_1x_sample_shading);
   if (agx_chip_g17_m5(dev->dev.chip) && samples > 4)
      NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics_wide, false);
   else
      NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics, false);

   VkResult result = hk_compile_nir(dev, pAllocator, nir, src->flags,
                                    &src->robustness, &key, src->features,
                                    &obj->variants[i], MESA_SHADER_FRAGMENT,
                                    true, NULL, src->set_layout_count,
                                    src->static_set_mask);
   if (result == VK_SUCCESS) {
      obj->variants[i].info.fs.has_input_attachments |=
         src->has_input_attachments;
      if (src->lr_nir) {
         nir_shader *lr_nir =
            hk_deserialize_nested_nir(NULL, src->lr_nir, src->lr_nir_size,
                                      MESA_SHADER_FRAGMENT);
         if (lr_nir) {
            hk_prepare_local_read_nir(dev, lr_nir, &src->lr_info,
                                      &src->robustness, &key, src->features,
                                      src->set_layout_count,
                                      src->static_set_mask, &obj->variants[i]);
         }
      }
      if (obj->variants[i].info.agx3_combined_sampler_valid)
         p_atomic_set(&obj->any_variant_combined_sampler, true);
      p_atomic_set(&src->ready_mask, src->ready_mask | BITFIELD_BIT(i));
   }
   return result;
}


/* A multisample variant is built at its first draw, after its shader object
 * went into the pipeline cache, so the cached object never holds it and every
 * process compiled it again on the draw that needs it. Keep each built variant
 * in the disk cache under its own key: the saved source and compile inputs,
 * which name its NIR and key, and the sample count. */
static bool
hk_fs_sample_variant_cache_key(struct hk_device *dev,
                               const struct hk_fs_sample_source *src,
                               unsigned samples, cache_key out)
{
   struct disk_cache *cache = hk_device_physical(dev)->vk.disk_cache;
   if (!cache)
      return false;
   struct mesa_blake3 ctx;
   blake3_hash hash;
   _mesa_blake3_init(&ctx);
   static const char tag[] = "hk fs sample variant v2";
   _mesa_blake3_update(&ctx, tag, sizeof(tag));
   _mesa_blake3_update(&ctx, &samples, sizeof(samples));
   _mesa_blake3_update(&ctx, &src->key, sizeof(src->key));
   _mesa_blake3_update(&ctx, &src->flags, sizeof(src->flags));
   _mesa_blake3_update(&ctx, &src->robustness, sizeof(src->robustness));
   _mesa_blake3_update(&ctx, &src->features, sizeof(src->features));
   _mesa_blake3_update(&ctx, &src->set_layout_count,
                       sizeof(src->set_layout_count));
   _mesa_blake3_update(&ctx, &src->static_set_mask,
                       sizeof(src->static_set_mask));
   _mesa_blake3_update(&ctx, &src->has_input_attachments,
                       sizeof(src->has_input_attachments));
   _mesa_blake3_update(&ctx, src->nir, src->nir_size);
   if (src->lr_nir) {
      _mesa_blake3_update(&ctx, &src->lr_info, sizeof(src->lr_info));
      _mesa_blake3_update(&ctx, src->lr_nir, src->lr_nir_size);
   }
   _mesa_blake3_final(&ctx, hash);
   disk_cache_compute_key(cache, hash, sizeof(hash), out);
   return true;
}

/* The variant and the NIR its inline blending is rebuilt from at fast-link,
 * as hk_api_shader_serialize() writes them for one variant. */
static bool
hk_fs_sample_variant_load(struct hk_device *dev, struct hk_shader *shader,
                          const cache_key key)
{
   size_t size;
   void *data = disk_cache_get(hk_device_physical(dev)->vk.disk_cache, key,
                               &size);
   if (!data)
      return false;
   struct blob_reader blob;
   blob_reader_init(&blob, data, size);
   bool ok = hk_deserialize_shader(dev, &blob, shader, false, false) ==
             VK_SUCCESS;
   const uint32_t mono_size = ok ? blob_read_uint32(&blob) : 0;
   if (ok && mono_size) {
      const void *mono_nir = blob_read_bytes(&blob, mono_size);
      const void *mono_key =
         blob_read_bytes(&blob, sizeof(shader->g17p_mono_key));
      const uint8_t mono_preopt = blob_read_uint8(&blob);
      shader->g17p_mono_nir =
         (blob.overrun || mono_preopt > 1) ? NULL : malloc(mono_size);
      ok = shader->g17p_mono_nir != NULL;
      if (ok) {
         memcpy(shader->g17p_mono_nir, mono_nir, mono_size);
         shader->g17p_mono_nir_size = mono_size;
         memcpy(&shader->g17p_mono_key, mono_key,
                sizeof(shader->g17p_mono_key));
         shader->g17p_mono_preoptimized = mono_preopt != 0;
      }
   }
   const uint32_t lr_size = ok ? blob_read_uint32(&blob) : 0;
   if (ok && lr_size) {
      const void *lr_nir = blob_read_bytes(&blob, lr_size);
      const void *lr_key = blob_read_bytes(&blob, sizeof(shader->local_read_key));
      const void *lr_info = blob_read_bytes(&blob, sizeof(shader->local_read));
      const void *lr_meta =
         blob_read_bytes(&blob, sizeof(shader->local_read_meta));
      shader->local_read_nir = blob.overrun ? NULL : malloc(lr_size);
      ok = shader->local_read_nir != NULL;
      if (ok) {
         memcpy(shader->local_read_nir, lr_nir, lr_size);
         shader->local_read_nir_size = lr_size;
         memcpy(&shader->local_read_key, lr_key,
                sizeof(shader->local_read_key));
         memcpy(&shader->local_read, lr_info, sizeof(shader->local_read));
         memcpy(&shader->local_read_meta, lr_meta,
                sizeof(shader->local_read_meta));
      }
   }
   ok &= !blob.overrun && blob.current == blob.end;
   free(data);
   if (!ok) {
      /* A stale or damaged entry: compile instead, from a clean variant. */
      hk_shader_destroy(dev, shader, true);
      memset(shader, 0, sizeof(*shader));
   }
   return ok;
}

static void
hk_fs_sample_variant_store(struct hk_device *dev,
                           const struct hk_shader *shader,
                           const cache_key key)
{
   struct blob blob;
   blob_init(&blob);
   hk_shader_serialize(&dev->vk, shader, &blob);
   const uint32_t mono_size = shader->g17p_mono_nir ?
      shader->g17p_mono_nir_size : 0;
   blob_write_uint32(&blob, mono_size);
   if (mono_size) {
      blob_write_bytes(&blob, shader->g17p_mono_nir, mono_size);
      blob_write_bytes(&blob, &shader->g17p_mono_key,
                       sizeof(shader->g17p_mono_key));
      blob_write_uint8(&blob, shader->g17p_mono_preoptimized ? 1 : 0);
   }
   const uint32_t lr_size = shader->local_read_nir ?
      shader->local_read_nir_size : 0;
   blob_write_uint32(&blob, lr_size);
   if (lr_size) {
      blob_write_bytes(&blob, shader->local_read_nir, lr_size);
      blob_write_bytes(&blob, &shader->local_read_key,
                       sizeof(shader->local_read_key));
      blob_write_bytes(&blob, &shader->local_read, sizeof(shader->local_read));
      blob_write_bytes(&blob, &shader->local_read_meta,
                       sizeof(shader->local_read_meta));
   }
   if (!blob.out_of_memory)
      disk_cache_put(hk_device_physical(dev)->vk.disk_cache, key, blob.data,
                     blob.size, NULL);
   blob_finish(&blob);
}

bool
hk_fs_sample_variant_ready(const struct hk_api_shader *obj, unsigned idx)
{
   if (!obj || idx >= hk_api_num_variants(obj))
      return false;

   const struct hk_fs_sample_source *src = obj->sample_source;
   if (src) {
      if (!(p_atomic_read(&src->ready_mask) & BITFIELD_BIT(idx)))
         return false;
   }

   return obj->variants[idx].compiled;
}

VkResult
hk_fs_build_sample_variant(struct hk_device *dev, struct hk_api_shader *obj,
                           unsigned samples)
{
   if (!obj || !obj->sample_source || samples <= 1)
      return VK_SUCCESS;

   struct hk_fs_sample_source *src = obj->sample_source;
   const unsigned i = util_logbase2(samples);
   if (p_atomic_read(&src->ready_mask) & BITFIELD_BIT(i))
      return VK_SUCCESS;

   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&src->lock);
   if (!(src->ready_mask & BITFIELD_BIT(i))) {
      cache_key key;
      const bool cacheable =
         hk_fs_sample_variant_cache_key(dev, src, samples, key);
      if (cacheable && hk_fs_sample_variant_load(dev, &obj->variants[i], key)) {
         src->owned_mask |= BITFIELD_BIT(i);
         if (obj->variants[i].info.agx3_combined_sampler_valid)
            p_atomic_set(&obj->any_variant_combined_sampler, true);
         p_atomic_set(&src->ready_mask, src->ready_mask | BITFIELD_BIT(i));
      } else {
         nir_shader *nir = hk_deserialize_nested_nir(
            NULL, src->nir, src->nir_size, MESA_SHADER_FRAGMENT);
         if (nir) {
            src->owned_mask |= BITFIELD_BIT(i);
            result = hk_compile_fs_sample_variant(dev, NULL, nir, obj, samples);
            if (result == VK_SUCCESS && cacheable)
               hk_fs_sample_variant_store(dev, &obj->variants[i], key);
         } else {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
   }
   simple_mtx_unlock(&src->lock);
   return result;
}

/* Launch `launch` of a mesh draw of `rows` rows of x workgroups: count rows
 * from row first, published as y rows by z slices (hk_mesh_launch_rows()). */
struct hk_mesh_launch {
   nir_def *first, *count, *y, *z;
};

static struct hk_mesh_launch
hk_mesh_launch_shape(nir_builder *b, nir_def *x, nir_def *rows, nir_def *launch)
{
   struct hk_mesh_launch l;
   nir_def *zero = nir_imm_int(b, 0), *one = nir_imm_int(b, 1);
   nir_def *per = nir_umax(b, nir_udiv(b, nir_imm_int(b, HK_MESH_LAUNCH_WGS),
                                       nir_umax(b, x, one)), one);
   nir_def *slices = nir_udiv_imm(b, nir_iadd_imm(b, per, HK_MESH_LAUNCH_MAX_Y - 1),
                                  HK_MESH_LAUNCH_MAX_Y);
   nir_def *slice_rows = nir_udiv(b, per, slices);
   nir_def *launch_rows = nir_imul(b, slice_rows, slices);
   l.first = nir_imul(b, launch, launch_rows);
   nir_def *left = nir_bcsel(b, nir_ult(b, l.first, rows), nir_isub(b, rows, l.first), zero);
   l.count = nir_bcsel(b, nir_ieq_imm(b, x, 0), zero, nir_umin(b, left, launch_rows));
   l.y = nir_umin(b, l.count, slice_rows);
   l.z = nir_bcsel(b, nir_ieq_imm(b, l.count, 0), zero,
                   nir_udiv(b, nir_iadd(b, l.count, nir_iadd_imm(b, l.y, -1)),
                            nir_umax(b, l.y, one)));
   return l;
}

/* A mesh workgroup's row within its launch (hk_mesh_launch_shape()). */
static nir_def *
hk_mesh_launch_row(nir_builder *b, nir_def *wg, const struct hk_mesh_launch *l)
{
   return nir_iadd(b, nir_channel(b, wg, 1), nir_imul(b, nir_channel(b, wg, 2), l->y));
}

/* Whether an x by y by z grid of mesh workgroups fits one launch as it is.
 * The object then publishes the grid itself at launch 0 (none at later
 * launches) and the mesh workgroup IDs need no decode; otherwise the draw
 * goes out in rows (hk_mesh_launch_shape()). */
static nir_def *
hk_mesh_launch_whole(nir_builder *b, nir_def *x, nir_def *y, nir_def *z)
{
   /* y and z are at most 65535 here, so only x * (y * z) can overflow. */
   nir_def *rows = nir_imul(b, y, z);
   nir_def *fits = nir_iand(b, nir_ieq_imm(b, nir_umul_high(b, x, rows), 0),
                            nir_ule_imm(b, nir_imul(b, x, rows), HK_MESH_LAUNCH_WGS));
   return nir_iand(b, fits, nir_ule_imm(b, y, HK_MESH_LAUNCH_MAX_Y));
}

/* Parameter block addressed by the predicated object's uniform0 pointer.
 * The ordinary mesh-only object keeps its smaller native passthrough ABI. */
nir_shader *
hk_build_predicated_mesh_object(enum agx_chip chip)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "native predicated mesh object");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 3;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *params = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *grid = nir_load_global_constant(&b, 1, 64, params, .align_mul = 8);
   nir_def *count = nir_load_global_constant(&b, 1, 64,
      nir_iadd_imm(&b, params, 8), .align_mul = 8);
   nir_def *predicate = nir_load_global_constant(&b, 1, 64,
      nir_iadd_imm(&b, params, 16), .align_mul = 8);
   nir_variable *enabled = nir_local_variable_create(nir_shader_get_entrypoint(b.shader),
                                                    glsl_bool_type(), "enabled");
   nir_store_var(&b, enabled, nir_imm_true(&b), 1);
   nir_push_if(&b, nir_ine_imm(&b, count, 0));
   {
      nir_def *limit = nir_load_global_constant(&b, 1, 32, count, .align_mul = 4);
      nir_def *draw_id = nir_load_global_constant(&b, 1, 32,
         nir_iadd_imm(&b, params, 24), .align_mul = 4);
      nir_store_var(&b, enabled, nir_ult(&b, draw_id, limit), 1);
   }
   nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_ine_imm(&b, predicate, 0));
   {
      nir_def *value = nir_load_global_constant(&b, 1, 32, predicate, .align_mul = 4);
      nir_def *invert = nir_load_global_constant(&b, 1, 32,
         nir_iadd_imm(&b, params, 28), .align_mul = 4);
      nir_def *pass = nir_ixor(&b, nir_ine_imm(&b, value, 0), nir_ine_imm(&b, invert, 0));
      nir_store_var(&b, enabled, nir_iand(&b, pass, nir_load_var(&b, enabled)), 1);
   }
   nir_pop_if(&b, NULL);
   nir_def *lane = nir_load_local_invocation_index(&b);
   if (agx_chip_gen1_mesh(chip)) {
      nir_variable *out_val = nir_local_variable_create(
         nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "value");
      nir_store_var(&b, out_val, nir_imm_int(&b, 0), 1);
      /* Skip loading the grid and computing launch rows when the draw is
       * already disabled by indirect count or conditional rendering. */
      nir_push_if(&b, nir_load_var(&b, enabled))->control =
         nir_selection_control_dont_flatten;
      {
         nir_def *g = nir_load_global_constant(&b, 3, 32, grid, .align_mul = 4);
         nir_def *launch = nir_load_global_constant(&b, 1, 32,
            nir_iadd_imm(&b, params, 32), .align_mul = 4);
         nir_def *x = nir_channel(&b, g, 0);
         nir_def *gy = nir_channel(&b, g, 1), *gz = nir_channel(&b, g, 2);
         nir_def *rows = nir_imul(&b, gy, gz);
         /* A grid that fits one launch needs no divisions: publish it directly
          * on launch 0 and zero on later launches. Only oversized grids take
          * hk_mesh_launch_shape(). */
         nir_push_if(&b, hk_mesh_launch_whole(&b, x, gy, gz))->control =
            nir_selection_control_dont_flatten;
         {
            nir_def *any = nir_iand(&b, nir_ieq_imm(&b, launch, 0),
                                    nir_ine_imm(&b, nir_imul(&b, x, rows), 0));
            nir_def *wval = nir_bcsel(&b, nir_ieq_imm(&b, lane, 0), x,
                                      nir_bcsel(&b, nir_ieq_imm(&b, lane, 1),
                                                gy, gz));
            nir_store_var(&b, out_val,
                          nir_bcsel(&b, any, wval, nir_imm_int(&b, 0)), 1);
         }
         nir_push_else(&b, NULL);
         {
            /* This launch's rows of the grid (hk_mesh_launch_shape()). */
            struct hk_mesh_launch l =
               hk_mesh_launch_shape(&b, x, rows, launch);
            nir_def *any = nir_ine_imm(&b, l.count, 0);
            nir_def *sval = nir_bcsel(&b, nir_ieq_imm(&b, lane, 0), x,
                                      nir_bcsel(&b, nir_ieq_imm(&b, lane, 1),
                                                l.y, l.z));
            nir_store_var(&b, out_val,
                          nir_bcsel(&b, any, sval, nir_imm_int(&b, 0)), 1);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
      nir_store_object_childcount_agx(&b, nir_load_var(&b, out_val));
   } else {
      nir_def *value = nir_load_global_constant(&b, 1, 32,
         nir_iadd(&b, grid, nir_u2u64(&b, nir_imul_imm(&b, lane, 4))), .align_mul = 4);
      nir_store_object_childcount_agx(&b, nir_bcsel(&b, nir_load_var(&b, enabled),
                                                  value, nir_imm_int(&b, 0)));
   }
   if (agx_chip_g17_m5(chip))
      agx_preprocess_nir_m5_chip(b.shader, chip);
   else
      agx_preprocess_nir_native(b.shader, chip);
   return b.shader;
}

/* The mesh object of a software task draw: launch the children of every task
 * entry (hk_g17p_mesh_task_record() decodes the grid). uniform0 points at the
 * task record. */

/* twin_of: compile the custom-border-emulating twin of the shader that
 * saved these inputs; info then names its NIR and saved create inputs. */





static nir_def *
hk_mesh_query_root(nir_builder *b, unsigned bit_size, unsigned offset)
{
   nir_def *addr = nir_iadd_imm(b, nir_load_root_agx(b), offset);
   return nir_load_global_constant(b, 1, bit_size, addr,
                                   .align_mul = bit_size / 8,
                                   .access = ACCESS_CAN_SPECULATE);
}

/* invocations: count mesh invocations here. A mesh shader launched by the
 * software task stage leaves that to the task kernel, which knows how many of
 * its padded workgroups are real. */
static bool
hk_lower_mesh_queries(nir_shader *nir, bool invocations)
{
   if (nir->info.stage != MESA_SHADER_MESH)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   const unsigned threads = nir->info.workgroup_size[0] *
                            nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];
   if (invocations) {
      nir_def *flags = hk_mesh_query_root(
         &b, 32, hk_root_descriptor_offset(draw.pipeline_stats_flags));
      nir_def *first = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);
      nir_push_if(&b, nir_iand(&b, first, nir_ine_imm(&b, nir_iand_imm(&b, flags,
         VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT), 0)));
      {
         nir_def *addr = nir_load_stat_query_address_poly(
            &b, .base = PIPE_STAT_QUERY_MS_INVOCATIONS);
         nir_global_atomic(&b, 32, addr, nir_imm_int(&b, threads),
                           .atomic_op = nir_atomic_op_iadd);
      }
      nir_pop_if(&b, NULL);
   }

   /* Collect first: the query code below splits blocks. */
   struct util_dynarray sites;
   util_dynarray_init(&sites, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_set_vertex_and_primitive_count)
            continue;
         nir_intrinsic_instr *counts = nir_instr_as_intrinsic(instr);
         if (!nir_src_is_const(counts->src[1]) ||
             nir_src_as_uint(counts->src[1]) != 0)
            util_dynarray_append(&sites, counts);
      }
   }
   util_dynarray_foreach(&sites, nir_intrinsic_instr *, site) {
      {
         nir_intrinsic_instr *counts = *site;
         b.cursor = nir_after_instr(&counts->instr);
         nir_def *query = hk_mesh_query_root(
            &b, 64, hk_root_descriptor_offset(mesh_prims_query));
         nir_def *lane0 = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);
         nir_push_if(&b, nir_iand(&b, lane0, nir_ine_imm(&b, query, 0)));
         nir_global_atomic(&b, 32, query, nir_u2u32(&b, counts->src[1].ssa),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      }
   }
   util_dynarray_fini(&sites);

   return nir_progress(true, impl, nir_metadata_none);
}

/* A mesh shader used with a task stage reads its child grid
 * (gl_NumWorkGroups) from the native object->mesh record, not the API grid in
 * the draw root. Run before hk_lower_nir, which would lower it to the root.
 * Without the record (no kernel mesh rendering buffer) there is no source for
 * it: returns false. */
/* M5 task draws whose grid, draw count or predicate live in GPU memory
 * (hk_draw_mesh_native) record one object workgroup and let
 * libagx_m5_task_dispatch publish whether the draw executes. A task shader
 * checks that word on entry: a disabled draw launches no mesh children. The
 * root word is zero for every other draw, so only those loads the flag. */
static void
hk_m5_task_predicate(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *flag = nir_load_global_constant(&b, 1, 64,
      nir_iadd_imm(&b, nir_load_root_agx(&b),
                   hk_root_descriptor_offset(mesh_task_flag)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
   nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   {
      nir_def *execute = nir_load_global(&b, 1, 32, flag, .align_mul = 4);
      nir_push_if(&b, nir_ieq_imm(&b, execute, 0));
      {
         nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 0, 0, 0));
         nir_jump(&b, nir_jump_halt);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);
}

static bool
hk_m5_mesh_task_grid(struct hk_device *dev, nir_shader *nir,
                     VkShaderCreateFlagsEXT flags)
{
   if (nir->info.stage != MESA_SHADER_MESH ||
       (flags & VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT) ||
       !hk_nir_reads_intrinsic(nir, nir_intrinsic_load_num_workgroups))
      return true;
   if (!hk_m5_task_record(dev->dev.params.features))
      return false;
   NIR_PASS(_, nir, agx_nir_lower_m5_mesh_task_record);
   return true;
}

/* Software task stage (G17P). The task kernel leaves one entry per task
 * workgroup (libagx_task_record). The mesh objects launch every task's
 * children in rows: x indexes the child within a row (32768 per row) and y
 * the row, task after task, split into launches (hk_task_rows()). Tasks with
 * fewer children than the largest leave empty workgroups, which output
 * nothing.
 */
#define HK_TASK_CHILD_ROW 32768

static nir_def *
hk_task_record_addr(nir_builder *b)
{
   return nir_load_global_constant(b, 1, 64,
      nir_iadd_imm(b, nir_load_root_agx(b),
                   hk_root_descriptor_offset(mesh_task_flag)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
}

/* The software task draw's mesh launch: each task gets rows of x children
 * (x = the largest child count, at most HK_TASK_CHILD_ROW). */
struct hk_task_rows {
   nir_def *x, *task_rows, *tasks;
   struct hk_mesh_launch l;
};

static struct hk_task_rows
hk_task_rows(nir_builder *b, nir_def *max_children, nir_def *tasks,
             nir_def *launch)
{
   struct hk_task_rows r = {.tasks = tasks};
   r.x = nir_umin(b, max_children, nir_imm_int(b, HK_TASK_CHILD_ROW));
   r.task_rows = nir_bcsel(b, nir_ugt_imm(b, max_children, HK_TASK_CHILD_ROW),
                           nir_ushr_imm(b, nir_iadd_imm(b, max_children,
                                                        HK_TASK_CHILD_ROW - 1), 15),
                           nir_imm_int(b, 1));
   r.l = hk_mesh_launch_shape(b, r.x, nir_imul(b, r.task_rows, tasks), launch);
   return r;
}

/* Whether a software task draw's children fit one launch as one row per
 * task: the object publishes (children, tasks, 1) and a mesh workgroup's task
 * and child are its workgroup ID's y and x (hk_mesh_launch_whole()). */
static nir_def *
hk_task_whole(nir_builder *b, nir_def *max_children, nir_def *tasks)
{
   return nir_iand(b, nir_ule_imm(b, max_children, HK_TASK_CHILD_ROW),
                   hk_mesh_launch_whole(b, max_children, tasks, nir_imm_int(b, 1)));
}

static nir_def *
hk_mesh_launch_index(nir_builder *b)
{
   return nir_load_preamble(b, 1, 32, .base = HK_MESH_LAUNCH_PREAMBLE_SENTINEL);
}

static bool
hk_mesh_task_rewrite(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def **decoded = data;
   nir_def *id = decoded[0], *grid = decoded[1], *payload = decoded[2];
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
      if (&intr->def == decoded[3])
         return false;
      nir_def_replace(&intr->def, nir_u2uN(b, id, intr->def.bit_size));
      return true;
   case nir_intrinsic_load_num_workgroups:
      if (!grid || &intr->def == decoded[4])
         return false;
      nir_def_replace(&intr->def, nir_u2uN(b, grid, intr->def.bit_size));
      return true;
   case nir_intrinsic_load_global_invocation_id: {
      const uint16_t *size = b->shader->info.workgroup_size;
      nir_def *global = nir_iadd(b,
         nir_imul(b, id, nir_imm_ivec3(b, size[0], size[1], size[2])),
         nir_load_local_invocation_id(b));
      nir_def_replace(&intr->def, nir_u2uN(b, global, intr->def.bit_size));
      return true;
   }
   case nir_intrinsic_load_task_payload: {
      if (!payload)
         return false;
      nir_def *addr = nir_iadd(b, payload, nir_u2u64(b,
         nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr))));
      nir_def_replace(&intr->def, nir_load_global(b,
         intr->def.num_components, intr->def.bit_size, addr,
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr),
         .access = ACCESS_NON_WRITEABLE));
      return true;
   }
   default:
      return false;
   }
}

/* A mesh shader that never calls SetMeshOutputsEXT outputs nothing. */
static bool
hk_g17p_mesh_default_counts(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_set_vertex_and_primitive_count)
            return false;
      }
   }
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                      nir_undef(&b, 1, 32));
   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* A G17P mesh shader used with a task stage: find the launching task's entry
 * from the hardware workgroup ID, read the child grid and payload from it, and
 * run the body only for a real child. Runs before hk_lower_nir, which would
 * turn gl_NumWorkGroups into the API grid of the draw. */
static void
hk_g17p_mesh_task_record(nir_shader *nir)
{
   NIR_PASS(_, nir, hk_g17p_mesh_default_counts);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_task_payload,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload,
            nir_address_format_32bit_offset);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *rec = hk_task_record_addr(&b);
   nir_def *hdr = nir_load_global(&b, 3, 32, rec, .align_mul = 16,
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def *entries = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, rec,
      offsetof(struct libagx_task_record, entries)), .align_mul = 8,
      .access = ACCESS_NON_WRITEABLE);
   nir_def *max_children = nir_channel(&b, hdr, 0);
   nir_def *tasks = nir_channel(&b, hdr, 1);
   nir_def *stride = nir_channel(&b, hdr, 2);

   nir_def *wg = nir_load_workgroup_id(&b);
   /* One row per task in one launch: the task and child are the workgroup
    * ID's y and x (hk_task_whole()); otherwise decode the launch's rows. */
   nir_def *true_ = nir_imm_true(&b);
   nir_def *wg_x = nir_channel(&b, wg, 0), *wg_y = nir_channel(&b, wg, 1);
   nir_push_if(&b, hk_task_whole(&b, max_children, tasks))->control =
      nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   struct hk_task_rows r = hk_task_rows(&b, max_children, tasks,
                                        hk_mesh_launch_index(&b));
   nir_def *launch_row = hk_mesh_launch_row(&b, wg, &r.l);
   nir_def *global_row = nir_iadd(&b, r.l.first, launch_row);
   nir_def *task_rows = nir_udiv(&b, global_row, r.task_rows);
   nir_def *row = nir_isub(&b, global_row, nir_imul(&b, task_rows, r.task_rows));
   nir_def *child_rows = nir_iadd(&b, nir_channel(&b, wg, 0), nir_imul(&b, row, r.x));
   nir_def *row_ok = nir_ult(&b, launch_row, r.l.count);
   nir_pop_if(&b, NULL);
   nir_def *task = nir_if_phi(&b, wg_y, task_rows);
   nir_def *child = nir_if_phi(&b, wg_x, child_rows);
   nir_def *in_launch = nir_if_phi(&b, true_, row_ok);
   nir_def *task_ok = nir_ult(&b, task, tasks);
   nir_def *entry = nir_iadd(&b, entries,
      nir_umul_2x32_64(&b, nir_bcsel(&b, task_ok, task, nir_imm_int(&b, 0)), stride));
   nir_def *grid = nir_load_global(&b, 3, 32, entry, .align_mul = 16,
                                   .access = ACCESS_NON_WRITEABLE);
   grid = nir_bcsel(&b, task_ok, grid, nir_imm_ivec3(&b, 0, 0, 0));
   nir_def *gx = nir_channel(&b, grid, 0), *gy = nir_channel(&b, grid, 1);
   nir_def *count = nir_imul(&b, nir_imul(&b, gx, gy), nir_channel(&b, grid, 2));
   nir_def *valid = nir_iand(&b, nir_ult(&b, child, count), in_launch);
   /* A one-row child grid (n, 1, 1) needs no division. */
   nir_def *id_row = nir_vec3(&b, child, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_push_if(&b, nir_iand(&b, nir_ule_imm(&b, gy, 1),
                            nir_ule_imm(&b, nir_channel(&b, grid, 2), 1)))->control =
      nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   gx = nir_umax(&b, gx, nir_imm_int(&b, 1));
   gy = nir_umax(&b, gy, nir_imm_int(&b, 1));
   nir_def *rest = nir_udiv(&b, child, gx);
   nir_def *id_grid = nir_vec3(&b, nir_isub(&b, child, nir_imul(&b, rest, gx)),
                               nir_umod(&b, rest, gy), nir_udiv(&b, rest, gy));
   nir_pop_if(&b, NULL);
   nir_def *id = nir_if_phi(&b, id_row, id_grid);
   nir_def *payload = nir_iadd_imm(&b, entry, LIBAGX_TASK_ENTRY_PAYLOAD_B);

   nir_push_if(&b, valid);
   b.cursor = nir_cf_reinsert(&body, b.cursor);
   nir_push_else(&b, NULL);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                      nir_undef(&b, 1, 32));
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_def *decoded[5] = {id, grid, payload, wg, NULL};
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_mesh_task_rewrite,
            nir_metadata_control_flow, decoded);
}

struct hk_task_kernel {
   nir_def *rec, *entry, *mesh_threads;
};

static bool
hk_task_kernel_rewrite(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct hk_task_kernel *k = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier: {
      const nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_mem_task_payload))
         return false;
      nir_intrinsic_set_memory_modes(intr,
         (modes & ~nir_var_mem_task_payload) | nir_var_mem_global);
      return true;
   }
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_store_task_payload: {
      const bool store = intr->intrinsic == nir_intrinsic_store_task_payload;
      nir_def *offset = intr->src[store ? 1 : 0].ssa;
      nir_def *addr = nir_iadd(b, k->entry, nir_u2u64(b,
         nir_iadd_imm(b, offset, LIBAGX_TASK_ENTRY_PAYLOAD_B +
                                 nir_intrinsic_base(intr))));
      if (store) {
         nir_store_global(b, intr->src[0].ssa, addr,
                          .write_mask = nir_intrinsic_write_mask(intr),
                          .align_mul = nir_intrinsic_align_mul(intr),
                          .align_offset = nir_intrinsic_align_offset(intr));
         nir_instr_remove(&intr->instr);
      } else {
         nir_def_replace(&intr->def, nir_load_global(b,
            intr->def.num_components, intr->def.bit_size, addr,
            .align_mul = nir_intrinsic_align_mul(intr),
            .align_offset = nir_intrinsic_align_offset(intr)));
      }
      return true;
   }
   case nir_intrinsic_launch_mesh_workgroups: {
      /* The arguments of the first invocation launch the children. */
      nir_def *grid = intr->src[0].ssa;
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      {
         nir_store_global(b, nir_pad_vector_imm_int(b, grid, 0, 4), k->entry,
                          .write_mask = 0xf, .align_mul = 16);
         nir_def *count = nir_imul(b, nir_imul(b, nir_channel(b, grid, 0),
                                               nir_channel(b, grid, 1)),
                                   nir_channel(b, grid, 2));
         nir_global_atomic(b, 32, k->rec, count, .atomic_op = nir_atomic_op_umax);
         nir_def *flags = hk_mesh_query_root(
            b, 32, hk_root_descriptor_offset(draw.pipeline_stats_flags));
         nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, flags,
            VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT), 0));
         {
            nir_def *addr = nir_load_stat_query_address_poly(
               b, .base = PIPE_STAT_QUERY_MS_INVOCATIONS);
            nir_global_atomic(b, 32, addr, nir_imul(b, count, k->mesh_threads),
                              .atomic_op = nir_atomic_op_iadd);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }
}

/* nir_lower_task_shader() addresses the payload it keeps in shared memory
 * with large constant bases; the AGX3 threadgroup forms take at most 255 in
 * their byte-offset field, so move every base into the offset. */
static bool
hk_shared_base_to_offset(nir_builder *b, nir_intrinsic_instr *intr,
                         UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;
   default:
      return false;
   }
   const unsigned base = nir_intrinsic_base(intr);
   if (!base)
      return false;
   nir_src *offset = nir_get_io_offset_src(intr);
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(offset, nir_iadd_imm(b, offset->ssa, base));
   nir_intrinsic_set_base(intr, 0);
   return true;
}

/* Lower a G17P API task shader to the compute kernel of the software task
 * stage: the draw runs it ahead of the render (hk_draw_mesh_native), and each
 * workgroup writes its child grid and payload to its entry of the task
 * record. Payload accesses go to the entry; payload atomics and sub-dword
 * payload accesses use shared memory, copied out before the launch. */
void
hk_g17p_lower_task_kernel(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_task_shader,
            (nir_lower_task_shader_options){
               .payload_to_shared_for_atomics = true,
               .payload_to_shared_for_small_types = true,
            });
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_shared_base_to_offset,
            nir_metadata_control_flow, NULL);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct hk_task_kernel k = {.rec = hk_task_record_addr(&b)};
   nir_def *hdr = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, k.rec,
      offsetof(struct libagx_task_record, stride_B)), .align_mul = 8,
      .access = ACCESS_NON_WRITEABLE);
   nir_def *entries = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, k.rec,
      offsetof(struct libagx_task_record, entries)), .align_mul = 8,
      .access = ACCESS_NON_WRITEABLE);
   k.mesh_threads = nir_channel(&b, hdr, 1);
   nir_def *grid_ptr = nir_load_global_constant(&b, 1, 64,
      nir_iadd_imm(&b, nir_load_root_agx(&b),
                   hk_root_descriptor_offset(mesh_grid_addr)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
   nir_def *groups = nir_load_global_constant(&b, 3, 32, grid_ptr,
      .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *task = nir_iadd(&b, nir_channel(&b, wg, 0),
      nir_imul(&b, nir_channel(&b, groups, 0),
               nir_iadd(&b, nir_channel(&b, wg, 1),
                        nir_imul(&b, nir_channel(&b, groups, 1),
                                 nir_channel(&b, wg, 2)))));
   k.entry = nir_iadd(&b, entries, nir_imul(&b, nir_u2u64(&b, task),
                      nir_u2u64(&b, nir_channel(&b, hdr, 0))));

   /* An entry starts with no children, for a workgroup that never launches. */
   nir_def *lane0 = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);
   nir_push_if(&b, lane0);
   {
      nir_store_global(&b, nir_imm_ivec4(&b, 0, 0, 0, 0), k.entry,
                       .write_mask = 0xf, .align_mul = 16);
      nir_def *flags = hk_mesh_query_root(
         &b, 32, hk_root_descriptor_offset(draw.pipeline_stats_flags));
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags,
         VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT), 0));
      {
         const unsigned threads = nir->info.workgroup_size[0] *
                                  nir->info.workgroup_size[1] *
                                  nir->info.workgroup_size[2];
         nir_def *addr = nir_load_stat_query_address_poly(
            &b, .base = PIPE_STAT_QUERY_TS_INVOCATIONS);
         nir_global_atomic(&b, 32, addr, nir_imm_int(&b, threads),
                           .atomic_op = nir_atomic_op_iadd);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_task_kernel_rewrite,
            nir_metadata_none, &k);

   /* The payload now lives in the entry and shared memory. Drop its
    * variables: a compute shader cannot declare task payload. */
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_task_payload,
            NULL);

   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
}

nir_shader *
hk_build_task_mesh_object(enum agx_chip chip)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "software task mesh object");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 3;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   /* uniform0: {task record, launch} */
   nir_def *params = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *rec = nir_load_global_constant(&b, 1, 64, params, .align_mul = 8);
   nir_def *launch = nir_load_global_constant(&b, 1, 32,
      nir_iadd_imm(&b, params, 8), .align_mul = 4);
   nir_def *hdr = nir_load_global(&b, 2, 32, rec, .align_mul = 8);
   nir_def *max_children = nir_channel(&b, hdr, 0);
   nir_def *tasks = nir_channel(&b, hdr, 1);
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_variable *out_val = nir_local_variable_create(
      nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "value");
   /* Keep hk_task_rows()'s software divisions off the single-launch whole path
    * (hk_task_whole()), matching hk_g17p_mesh_task_record(). */
   nir_push_if(&b, hk_task_whole(&b, max_children, tasks))->control =
      nir_selection_control_dont_flatten;
   {
      nir_def *any = nir_iand(&b, nir_ieq_imm(&b, launch, 0),
                              nir_ine_imm(&b, nir_imul(&b, max_children, tasks), 0));
      nir_def *wval = nir_bcsel(&b, nir_ieq_imm(&b, lane, 0), max_children,
                                nir_bcsel(&b, nir_ieq_imm(&b, lane, 1), tasks,
                                          nir_imm_int(&b, 1)));
      nir_store_var(&b, out_val,
                    nir_bcsel(&b, any, wval, nir_imm_int(&b, 0)), 1);
   }
   nir_push_else(&b, NULL);
   {
      struct hk_task_rows r = hk_task_rows(&b, max_children, tasks, launch);
      nir_def *any = nir_ine_imm(&b, r.l.count, 0);
      nir_def *sval = nir_bcsel(&b, nir_ieq_imm(&b, lane, 0), r.x,
                                nir_bcsel(&b, nir_ieq_imm(&b, lane, 1),
                                          r.l.y, r.l.z));
      nir_store_var(&b, out_val,
                    nir_bcsel(&b, any, sval, nir_imm_int(&b, 0)), 1);
   }
   nir_pop_if(&b, NULL);
   nir_store_object_childcount_agx(&b, nir_load_var(&b, out_val));
   agx_preprocess_nir_native(b.shader, chip);
   return b.shader;
}

/* A G17P mesh shader without a task stage: its workgroups arrive in rows of
 * the API grid, launch by launch, as y rows by z slices
 * (hk_build_predicated_mesh_object()), so rebuild the workgroup ID from the
 * row, and run the body only for a row of the launch (the last slice can be
 * partial). Runs before hk_lower_nir, which lowers gl_NumWorkGroups to the
 * API grid. */
static void
hk_g17p_mesh_rows(nir_shader *nir)
{
   NIR_PASS(_, nir, hk_g17p_mesh_default_counts);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *valid_whole = nir_imm_true(&b);
   /* A grid that fits one launch arrives as it is (hk_mesh_launch_whole()):
    * the recording says so for a grid it knows, otherwise test the grid. */
   nir_def *recorded_whole = nir_load_global_constant(&b, 1, 32,
      nir_iadd_imm(&b, nir_load_root_agx(&b), hk_root_descriptor_offset(mesh_whole)),
      .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
   nir_push_if(&b, nir_ine_imm(&b, recorded_whole, 0))->control =
      nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   nir_def *grid = nir_load_num_workgroups(&b);
   nir_push_if(&b, hk_mesh_launch_whole(&b, nir_channel(&b, grid, 0),
                                        nir_channel(&b, grid, 1),
                                        nir_channel(&b, grid, 2)))->control =
      nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   nir_def *gy = nir_umax(&b, nir_channel(&b, grid, 1), nir_imm_int(&b, 1));
   struct hk_mesh_launch l = hk_mesh_launch_shape(&b, nir_channel(&b, grid, 0),
      nir_imul(&b, nir_channel(&b, grid, 1), nir_channel(&b, grid, 2)),
      hk_mesh_launch_index(&b));
   nir_def *launch_row = hk_mesh_launch_row(&b, wg, &l);
   nir_def *row = nir_iadd(&b, l.first, launch_row);
   nir_def *z = nir_udiv(&b, row, gy);
   nir_def *id_rows = nir_vec3(&b, nir_channel(&b, wg, 0),
                               nir_isub(&b, row, nir_imul(&b, z, gy)), z);
   nir_def *valid_rows = nir_ult(&b, launch_row, l.count);
   nir_pop_if(&b, NULL);
   nir_def *id_tested = nir_if_phi(&b, wg, id_rows);
   nir_def *valid_tested = nir_if_phi(&b, valid_whole, valid_rows);
   nir_pop_if(&b, NULL);
   nir_def *id = nir_if_phi(&b, wg, id_tested);
   nir_def *valid = nir_if_phi(&b, valid_whole, valid_tested);

   nir_push_if(&b, valid);
   b.cursor = nir_cf_reinsert(&body, b.cursor);
   nir_push_else(&b, NULL);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                      nir_undef(&b, 1, 32));
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   /* The mesh-only rewrite leaves gl_NumWorkGroups and payload alone. */
   nir_def *decoded[5] = {id, NULL, NULL, wg, grid};
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_mesh_task_rewrite,
            nir_metadata_control_flow, decoded);
}

/* gl_NumWorkGroups and the payload of a mesh shader used with a task stage
 * come from the task: run before hk_lower_nir. M5 reads them from the native
 * object->mesh record and returns false without one; G17P reads the software
 * task record. */
static bool
hk_mesh_task_grid(struct hk_device *dev, nir_shader *nir,
                  VkShaderCreateFlagsEXT flags)
{
   if (agx_chip_gen1_mesh(dev->dev.chip)) {
      if (nir->info.stage == MESA_SHADER_MESH) {
         if (flags & VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT)
            hk_g17p_mesh_rows(nir);
         else
            hk_g17p_mesh_task_record(nir);
      }
      return true;
   }
   return hk_m5_mesh_task_grid(dev, nir, flags);
}

/* The native three-thread passthrough object program of an M5 mesh-only
 * draw is composed directly (agx3_mesh_passthrough_object), so the compiler
 * reports no staging size for it; its program declares compiler word d = 1.
 * Applied when the program is built and when it is deserialized. */
static void
hk_m5_mesh_passthrough_linked(struct hk_shader *object)
{
   object->only_linked->b.g17p_compiler_d_valid = true;
   object->only_linked->b.g17p_compiler_d = 1;
}

static bool
hk_fs_mesh_builtin_per_primitive(nir_builder *b, nir_intrinsic_instr *intr,
                                 void *data);

static bool
hk_fs_reads_primitive_input(nir_builder *b, nir_intrinsic_instr *intr,
                            void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_per_primitive_input ||
       (intr->intrinsic == nir_intrinsic_load_input &&
        (nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PRIMITIVE_ID ||
         nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_LAYER ||
         nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_VIEWPORT)))
      *(bool *)data = true;
   return false;
}

static struct hk_border_source *
hk_compile_source_create(void *nir, size_t nir_size, const union hk_key *key,
                         bool has_key, const struct vk_shader_compile_info *info,
                         enum hk_feature_key features, uint8_t static_set_mask)
{
   struct hk_border_source *src = calloc(1, sizeof(*src));
   if (!src)
      return NULL;

   simple_mtx_init(&src->lock, mtx_plain);
   src->nir = nir;
   src->nir_size = nir_size;
   src->key = *key;
   src->has_key = has_key;
   src->flags = info->flags;
   src->next_stage_mask = info->next_stage_mask;
   src->robustness = *info->robustness;
   src->features = features;
   src->set_layout_count = info->set_layout_count;
   src->static_set_mask = static_set_mask;
   return src;
}

struct hk_byte_stencil_candidate {
   struct hk_byte_stencil_plan plan;
   nir_shader *tiled_nir;
};

struct hk_2d_stencil_candidate {
   struct hk_2d_stencil_plan plan;
   nir_shader *tiled_nir;
   /* hk_nir_build_sobel_nms() of a Sobel plan, or NULL. A ralloc child of
    * tiled_nir, so it goes with it. */
   nir_shader *sobel_nms_nir;
};

static bool
hk_maybe_build_byte_stencil(struct hk_device *dev, const nir_shader *nir,
                            const struct vk_shader_compile_info *info,
                            struct hk_byte_stencil_candidate *out)
{
   if (!nir || nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal ||
       !info || !info->robustness || nir->info.num_ssbos < 2)
      return false;

   if (!hk_nir_match_byte_stencil(nir, info->set_layout_count, info->set_layouts,
                                  &out->plan))
      return false;

   const nir_address_format ssbo_addr_format = hk_buffer_addr_format(
      info->robustness->storage_buffers,
      info->robustness->null_storage_buffer_descriptor,
      hk_ssbo_addr_has_map(dev->dev.chip));
   out->tiled_nir = hk_nir_build_tiled_byte_stencil(NULL, nir, &out->plan,
                                                    ssbo_addr_format);
   return out->tiled_nir != NULL;
}

static bool
hk_maybe_build_2d_stencil(struct hk_device *dev, const nir_shader *nir,
                          const struct vk_shader_compile_info *info,
                          struct hk_2d_stencil_candidate *out)
{
   if (!nir || nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal ||
       !info || !info->robustness || nir->info.num_ssbos < 2)
      return false;

   if (!hk_nir_match_2d_stencil(nir, info->set_layout_count, info->set_layouts,
                                &out->plan))
      return false;

   const nir_address_format ssbo_addr_format = hk_buffer_addr_format(
      info->robustness->storage_buffers,
      info->robustness->null_storage_buffer_descriptor,
      hk_ssbo_addr_has_map(dev->dev.chip));
   out->tiled_nir = hk_nir_build_tiled_2d_stencil(NULL, nir, &out->plan,
                                                  ssbo_addr_format);
   if (out->tiled_nir && hk_2d_stencil_sobel_nms_supported(&out->plan))
      out->sobel_nms_nir = hk_nir_build_sobel_nms(out->tiled_nir, nir, &out->plan,
                                                  ssbo_addr_format);
   return out->tiled_nir != NULL;
}

struct hk_compute_opt_candidate {
   struct hk_compute_opt_plan plan;
   nir_shader *opt_nir;
};

static bool
hk_maybe_build_compute_opt(struct hk_device *dev, const nir_shader *nir,
                           const struct vk_shader_compile_info *info,
                           struct hk_compute_opt_candidate *out)
{
   if (!nir || nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal ||
       !info || !info->robustness || nir->info.num_ssbos < 2)
      return false;

   if (!hk_nir_match_compute_opt(nir, info->set_layout_count, info->set_layouts,
                                 &out->plan))
      return false;

   const nir_address_format ssbo_addr_format = hk_buffer_addr_format(
      info->robustness->storage_buffers,
      info->robustness->null_storage_buffer_descriptor,
      hk_ssbo_addr_has_map(dev->dev.chip));
   out->opt_nir = hk_nir_build_compute_opt(NULL, nir, &out->plan,
                                           ssbo_addr_format);
   return out->opt_nir != NULL;
}

/* twin_of: compile a twin of the shader that saved these inputs, with
 * custom-border emulation; mesh_fs: the twin is the fragment shader for a
 * G17P mesh shader with these per-primitive records (hk_mesh_fs_twin());
 * mesh_default_layer: an M5 mesh shader compiled without a fragment shader
 * (hk_m5_mesh_default_layer());
 * m5_no_grid_record: an M5 task or mesh shader compiled with its partner
 * stage, leaving the grid record out (hk_m5_no_grid_record()). */
enum hk_twin_kind {
   HK_TWIN_BORDER,
   HK_TWIN_MIN_LOD,
   HK_TWIN_SPARSE_BDA,
};

static VkResult
hk_compile_shader_impl(struct hk_device *dev, struct vk_shader_compile_info *info,
                  const struct vk_graphics_pipeline_state *state,
                  const struct vk_features *vk_features,
                  const VkAllocationCallbacks *pAllocator,
                  const struct hk_border_source *twin_of,
                  const struct agx_m5_mesh_varyings *mesh_fs,
                  bool no_default_layer, bool mesh_default_layer,
                  int vs_covers, bool m5_no_grid_record,
                  bool twin_has_vertex_robustness,
                  struct hk_byte_stencil_candidate *bs_cand,
                  struct hk_2d_stencil_candidate *s2d_cand,
                  struct hk_compute_opt_candidate *co_cand,
                  nir_shader *lr_nir,
                  const struct hk_local_read_info *lr_info_in,
                  bool has_ia_in,
                  bool deferred_min_lod_in,
                  bool min_lod_lowered_in,
                  bool deferred_sparse_bda_in,
                  bool sparse_bda_lowered_in,
                  enum hk_twin_kind twin_kind,
                  bool twin_keep_border,
                  const struct hk_pack_loop_bound *pack_loop_bound,
                  struct hk_api_shader **shader_out)
{
   VkResult result;
   struct hk_local_read_info lr_info = {0};
   bool has_ia = has_ia_in;
   if (lr_info_in)
      lr_info = *lr_info_in;
   /* We consume the NIR, regardless of success or failure */
   nir_shader *nir = info->nir;

   if (!twin_of && !nir->info.io_lowered &&
       !hk_nir_layout_has_descriptors(nir, info->set_layout_count,
                                      info->set_layouts)) {
      const mesa_shader_stage stage = nir->info.stage;
      ralloc_free(lr_nir);
      ralloc_free(nir);
      return vk_errorf(dev, VK_ERROR_UNKNOWN,
                       "%s shader uses a descriptor missing from its pipeline "
                       "layout", mesa_shader_stage_name(stage));
   }

   /* hk_vs_covers_clip_square() needs the system values hk_lower_nir()
    * lowers: vs_covers is its result when the caller lowered the shader
    * already, else -1; a shader this function does not lower itself below
    * never qualifies then. */
   const bool vs_covers_clip_square =
      vs_covers >= 0 ? vs_covers > 0
                     : agx_chip_native_or_m5(dev->dev.chip) &&
                          info->stage == MESA_SHADER_VERTEX &&
                          !info->nir->info.io_lowered &&
                          hk_vs_covers_clip_square(info->nir);
   enum hk_feature_key features =
      twin_of ? twin_of->features : hk_make_feature_key(vk_features);
   if (!twin_of &&
       hk_set_layouts_use_buffers(info->set_layout_count, info->set_layouts))
      features |= HK_FEAT_DESCRIPTOR_BUFFER;
   const uint8_t static_set_mask =
      twin_of ? twin_of->static_set_mask
              : hk_static_set_mask(info->set_layout_count, info->set_layouts);

   /* Retain the draw-time guard for a fixed-count shader whose exports cannot
    * be unrolled. Dynamic sample-rate shaders use native variants below.
    */
   bool g17p_collapsed_sample_shading = false;

   /* hk_lower_nir turns these into draw-root loads. Scan for them first
    * (after compute system-value lowering, which can introduce
    * num_workgroups); NIR that arrives already lowered keeps the
    * conservative answer. */
   const bool mesh_reads_draw_id =
      (nir->info.stage == MESA_SHADER_MESH ||
       nir->info.stage == MESA_SHADER_TASK) &&
      (nir->info.io_lowered ||
       hk_nir_reads_intrinsic(nir, nir_intrinsic_load_draw_id));
   const bool mesh_reads_num_workgroups =
      (nir->info.stage == MESA_SHADER_MESH ||
       nir->info.stage == MESA_SHADER_TASK) &&
      (nir->info.io_lowered ||
       hk_nir_reads_intrinsic(nir, nir_intrinsic_load_num_workgroups));

   if (!nir->info.io_lowered &&
       !hk_mesh_task_grid(dev, nir, info->flags)) {
      ralloc_free(lr_nir);
      ralloc_free(nir);
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "mesh gl_NumWorkGroups under a task stage needs the task record");
   }
   struct hk_pack_loop_bound local_pack_lb = {0};
   if (pack_loop_bound && pack_loop_bound->valid)
      local_pack_lb = *pack_loop_bound;
   bool deferred_min_lod = deferred_min_lod_in;
   bool min_lod_emulating = min_lod_lowered_in;
   bool deferred_sparse_bda = deferred_sparse_bda_in;
   bool sparse_bda_guarded = sparse_bda_lowered_in;
   if (!twin_of && !nir->info.io_lowered &&
       !deferred_min_lod_in && !deferred_sparse_bda_in) {
      const bool want_lazy_min_lod =
         !twin_of &&
         hk_lazy_min_lod_enabled(dev, nir, features, info->set_layout_count,
                                 info->set_layouts) &&
         hk_nir_needs_image_view_min_lod(nir);
      if (want_lazy_min_lod) {
         if (p_atomic_read(&hk_device_physical(dev)->min_lod_emulation))
            min_lod_emulating = true;
         else
            deferred_min_lod = true;
      }
      const bool want_lazy_sparse_bda =
         !twin_of && hk_lazy_sparse_bda_enabled(dev, nir) &&
         hk_nir_has_sparse_buffer_ops(dev, nir);
      if (want_lazy_sparse_bda) {
         if (hk_sparse_bda_guarded(dev))
            sparse_bda_guarded = true;
         else
            deferred_sparse_bda = true;
      }
      if (nir->info.stage == MESA_SHADER_FRAGMENT && !lr_nir) {
         bool scanned_ia = false;
         const bool lr_ok =
            hk_nir_scan_input_attachments(nir, &lr_info, &scanned_ia);
         has_ia |= scanned_ia;
         if (lr_ok && hk_local_read_tilebuffer(dev->dev.chip) &&
             !mesh_fs && !nir->info.internal) {
            lr_nir = nir_shader_clone(NULL, nir);
            if (lr_nir) {
               hk_nir_lower_input_attachments_to_outputs(lr_nir);
               hk_lower_nir_ex(dev, lr_nir, info->robustness, false,
                               info->next_stage_mask, info->set_layout_count,
                               info->set_layouts, features, deferred_min_lod,
                               deferred_sparse_bda, NULL);
               if (deferred_sparse_bda)
                  hk_lower_nir_post_sparse(dev, lr_nir, info->robustness, false);
               if (deferred_min_lod || deferred_sparse_bda)
                  hk_lower_nir_post_tex(dev, lr_nir, info->robustness, false,
                                        !deferred_sparse_bda, false);
               NIR_PASS(_, lr_nir, hk_nir_widen_16bit_varyings,
                        HK_NIR_WIDEN_16BIT_INPUTS);
               NIR_PASS(_, lr_nir, nir_shader_intrinsics_pass,
                        hk_widen_integer_io, nir_metadata_control_flow, NULL);
            }
         }
      }
      hk_lower_nir_ex(dev, nir, info->robustness, false, info->next_stage_mask,
                      info->set_layout_count, info->set_layouts, features,
                      deferred_min_lod, deferred_sparse_bda, &local_pack_lb);
   }

   /* On M5, defer physical sparse-BDA, sparse SSBO store/atomic, and sparse
    * texel-buffer guards until the GPU creates its first sparse-residency
    * buffer (hk_CreateBuffer). Until then, serialize the post-descriptor /
    * pre-sparse NIR to compile the guarded twin from, and lower directly
    * without sparse checks. Once deferral is decided it holds for the whole
    * compile, local-read variant included, even if a sparse buffer appears
    * meanwhile: binding switches to the guarded twin then. */
   void *sparse_bda_nir = NULL;
   size_t sparse_bda_nir_size = 0;
   bool need_post_tex = false;
   bool lower_sparse_texel = true;
   if (twin_of && twin_kind == HK_TWIN_SPARSE_BDA) {
      hk_lower_nir_post_sparse(dev, nir, info->robustness, true);
      sparse_bda_guarded = true;
      need_post_tex = true;
      lower_sparse_texel = true;
   } else if (deferred_sparse_bda) {
      if (!hk_serialize_nested_nir(nir, &sparse_bda_nir,
                                   &sparse_bda_nir_size)) {
         ralloc_free(lr_nir);
         ralloc_free(nir);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      hk_lower_nir_post_sparse(dev, nir, info->robustness, false);
      lower_sparse_texel = false;
      need_post_tex = true;
   }

   /* Defer image-view minLod emulation until the physical device creates an
    * image view with minLod > baseMipLevel (hk_image_view_init). Until then,
    * serialize the post-descriptor / pre-texture-lowering NIR to compile the
    * minLod-emulating twin from, and finish texture lowering without minLod. */
   void *min_lod_nir = NULL;
   size_t min_lod_nir_size = 0;
   if (twin_of && twin_kind == HK_TWIN_MIN_LOD) {
      const bool min_lod_sparse_texel =
         !agx_chip_g17p_or_m5(dev->dev.chip) || sparse_bda_guarded ||
         hk_sparse_bda_guarded(dev);
      hk_lower_nir_post_tex(dev, nir, info->robustness, true,
                            min_lod_sparse_texel, false);
      min_lod_emulating = true;
   } else if (deferred_min_lod) {
      struct hk_physical_device *pdev = hk_device_physical(dev);
      if (!sparse_bda_nir && p_atomic_read(&pdev->min_lod_emulation)) {
         hk_lower_nir_post_tex(dev, nir, info->robustness, true,
                               lower_sparse_texel, false);
         min_lod_emulating = true;
      } else {
         if (!hk_serialize_nested_nir(nir, &min_lod_nir, &min_lod_nir_size)) {
            free(sparse_bda_nir);
            ralloc_free(lr_nir);
            ralloc_free(nir);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         hk_lower_nir_post_tex(dev, nir, info->robustness, false,
                               lower_sparse_texel, false);
      }
   } else if (need_post_tex) {
      hk_lower_nir_post_tex(dev, nir, info->robustness, false,
                            lower_sparse_texel, false);
   }

   /* A G17P fragment shader compiled without its mesh shader cannot know
    * where that shader's per-primitive records keep each input. Keep the NIR,
    * before custom-border emulation may be dropped below, to compile the
    * twin a mesh draw needs (hk_mesh_fs_twin()). */
   void *mesh_nir = NULL;
   size_t mesh_nir_size = 0;
   bool reads_primitive_input = false;
   if (agx_chip_gen1_mesh(dev->dev.chip) && !mesh_fs &&
       nir->info.stage == MESA_SHADER_FRAGMENT &&
       dev->vk.enabled_features.meshShader)
      nir_shader_intrinsics_pass(nir, hk_fs_reads_primitive_input,
                                 nir_metadata_all, &reads_primitive_input);
   if (reads_primitive_input) {
      if (!hk_serialize_nested_nir(nir, &mesh_nir, &mesh_nir_size)) {
         free(sparse_bda_nir);
         free(min_lod_nir);
         ralloc_free(lr_nir);
         ralloc_free(nir);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   /* M5 mesh shaders export per-primitive words on private vertices. */
   if (agx_chip_g17_m5(dev->dev.chip) &&
       nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, agx_nir_lower_m5_mesh_fragment);
      if (lr_nir)
         NIR_PASS(_, lr_nir, agx_nir_lower_m5_mesh_fragment);
   }


   /* Compile the custom-border emulation in only once the physical device has
    * a sampler that needs it (hk_CreateSampler). Until then, drop its branches
    * and keep this NIR to compile the emulating twin from. A shader whose
    * emulation lost the shape it was built with keeps it. On AGX2, shaders
    * whose layout permits late sampled/sampler descriptor updates keep the
    * emulation in so already-recorded command buffers remain valid. When
    * min_lod_nir was already saved right before texture lowering,
    * hk_border_twin() derives its NIR from min_lod_source instead of keeping
    * a second copy here. */
   void *border_nir = NULL;
   size_t border_nir_size = 0;
   bool need_border_source = false;
   bool border_emulating = false;
   const bool allow_lazy_border =
      agx_chip_native_or_m5(dev->dev.chip) ||
      (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2 &&
       (twin_of ||
        !hk_layouts_have_late_sampled_descriptors(info->set_layout_count,
                                                  info->set_layouts)));
   if (allow_lazy_border) {
      struct hk_physical_device *pdev = hk_device_physical(dev);
      struct util_dynarray ifs;
      util_dynarray_init(&ifs, NULL);
      const bool unbiased = agx_chip_sampler_has_lod_bias(dev->dev.chip);
      const unsigned desc_gen = agx_chip_descriptor_generation(dev->dev.chip);
      if (hk_find_border_emulation(nir, &ifs, unbiased, desc_gen) &&
          ifs.size) {
         const bool keep_border =
            twin_of ? twin_keep_border
                    : p_atomic_read(&pdev->border_emulation) != 0;
         if (keep_border) {
            border_emulating = true;
         } else {
            need_border_source = true;
            if (!min_lod_nir &&
                !hk_serialize_nested_nir(nir, &border_nir, &border_nir_size)) {
               util_dynarray_fini(&ifs);
               free(sparse_bda_nir);
               free(min_lod_nir);
               free(mesh_nir);
               ralloc_free(lr_nir);
               ralloc_free(nir);
               return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            }
            hk_drop_border_emulation(&ifs);
         }
      }
      util_dynarray_fini(&ifs);
      if (lr_nir && !border_emulating) {
         struct util_dynarray lr_ifs;
         util_dynarray_init(&lr_ifs, NULL);
         if (hk_find_border_emulation(lr_nir, &lr_ifs, unbiased, desc_gen) &&
             lr_ifs.size)
            hk_drop_border_emulation(&lr_ifs);
         util_dynarray_fini(&lr_ifs);
      }
   }

   union hk_key key_tmp = {0}, *key = NULL;
   bool has_key = false;
   if (twin_of) {
      key_tmp = twin_of->key;
      has_key = twin_of->has_key;
   } else if (info->stage == MESA_SHADER_FRAGMENT) {
      hk_populate_fs_key(&key_tmp.fs, state, dev->dev.chip);
      key_tmp.fs.dynamic_zs_self_dep =
         !key_tmp.fs.zs_self_dep &&
         hk_fs_zs_self_dep_dynamic(dev->vk.physical, state, vk_features);
      has_key = true;
   } else if (info->stage == MESA_SHADER_VERTEX) {
      hk_populate_vs_key(&key_tmp.vs, state);
      key_tmp.vs.no_default_layer = no_default_layer;
      has_key = true;
   } else if (info->stage == MESA_SHADER_MESH) {
      /* Only the twins this shader keeps the NIR for read it back. */
      key_tmp.mesh.default_layer = mesh_default_layer;
   }

   /* A fragment shader whose depth/stencil feedback loop is only known at
    * draw time keeps this NIR to compile its zs_self_dep twin from. Where the
    * input-attachment map can reach the depth/stencil attachments, so is every
    * shader that reads input attachments (hk_select_fbl_fs()). */
   void *fbl_nir = NULL;
   size_t fbl_nir_size = 0;
   const bool zs_loop_at_draw =
      key_tmp.fs.dynamic_zs_self_dep ||
      (has_ia && agx_chip_has_local_read_depth_stencil(dev->dev.chip));
   if (info->stage == MESA_SHADER_FRAGMENT && !mesh_fs && zs_loop_at_draw &&
       !key_tmp.fs.zs_self_dep) {
      if (!hk_serialize_nested_nir(nir, &fbl_nir, &fbl_nir_size)) {
         free(border_nir);
         free(sparse_bda_nir);
         free(min_lod_nir);
         free(mesh_nir);
         ralloc_free(lr_nir);
         ralloc_free(nir);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   /* Per-primitive inputs read zero without a mesh shader's records: a mesh
    * draw uses the twin instead. */
   if (agx_chip_gen1_mesh(dev->dev.chip) &&
       nir->info.stage == MESA_SHADER_FRAGMENT) {
      static const struct agx_m5_mesh_varyings no_mesh;
      if (mesh_fs)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  hk_fs_mesh_builtin_per_primitive, nir_metadata_control_flow,
                  NULL);
      if (!agx_nir_lower_gen1_mesh_fragment_layout(nir,
                                                   mesh_fs ? mesh_fs : &no_mesh)) {
         free(border_nir);
         free(sparse_bda_nir);
         free(min_lod_nir);
         free(mesh_nir);
         free(fbl_nir);
         ralloc_free(lr_nir);
         ralloc_free(nir);
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      }
      if (lr_nir) {
         if (mesh_fs ||
             !agx_nir_lower_gen1_mesh_fragment_layout(lr_nir, &no_mesh)) {
            ralloc_free(lr_nir);
            lr_nir = NULL;
         }
      }
   }

   if (info->stage == MESA_SHADER_FRAGMENT) {
      hk_prune_unused_fragment_colors(nir, &key_tmp.fs);
      if (lr_nir)
         hk_prune_unused_fragment_colors(lr_nir, &key_tmp.fs);
   }

   bool sample_variants = false;
   if (info->stage == MESA_SHADER_FRAGMENT) {
      /* Coverage updates also embed the raster sample count, even when the
       * application shades once per pixel. These include SampleMask writes,
       * discards, and early tests or late tests guarding memory writes. */
      const bool coverage_updates = nir->info.fs.uses_discard ||
         nir->info.writes_memory ||
         (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) ||
         (nir->info.fs.early_fragment_tests &&
          (nir->info.outputs_written &
           (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
            BITFIELD64_BIT(FRAG_RESULT_STENCIL))));
      sample_variants = agx_chip_agx3_path(dev->dev.chip) &&
         hk_native_fs_samples(dev->dev.chip, &key_tmp.fs) == 0 &&
         (nir->info.fs.uses_sample_shading || key_tmp.fs.force_sample_shading ||
          coverage_updates || agx_nir_needs_sample_count(nir));
   }

   const unsigned sample_variant_count = sample_variants
      ? (agx_chip_g17_m5(dev->dev.chip) ? 4 : 3) : 0;
   size_t size = hk_api_shader_size(info->stage, sample_variant_count);
   struct hk_api_shader *obj =
      vk_shader_zalloc(&dev->vk, &hk_shader_ops, info->stage, pAllocator, size);

   if (obj == NULL) {
      free(border_nir);
      free(sparse_bda_nir);
      free(min_lod_nir);
      free(mesh_nir);
      free(fbl_nir);
      ralloc_free(lr_nir);
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   obj->g17p_sample_variants = sample_variant_count;
   obj->border_emulating = border_emulating;
   obj->min_lod_emulating = min_lod_emulating;
   obj->sparse_bda_guarded = sparse_bda_guarded;
   /* Mesh shaders decide with the pipeline state (hk_mesh_clip_m1_1()). */
   obj->clip_m1_1 = info->stage == MESA_SHADER_MESH
                       ? dev->vk.enabled_features.depthClipControl
                       : hk_clip_m1_1(dev, features);

   if (need_border_source) {
      obj->border_source = hk_compile_source_create(
         border_nir, border_nir_size, &key_tmp, has_key, info, features,
         static_set_mask);
      if (!obj->border_source)
         free(border_nir);
   }
   if (min_lod_nir) {
      obj->min_lod_source = hk_compile_source_create(
         min_lod_nir, min_lod_nir_size, &key_tmp, has_key, info, features,
         static_set_mask);
      if (!obj->min_lod_source)
         free(min_lod_nir);
   }
   if (sparse_bda_nir) {
      obj->sparse_bda_source = hk_compile_source_create(
         sparse_bda_nir, sparse_bda_nir_size, &key_tmp, has_key, info, features,
         static_set_mask);
      if (!obj->sparse_bda_source)
         free(sparse_bda_nir);
   }
   if (mesh_nir) {
      obj->mesh_source = hk_compile_source_create(
         mesh_nir, mesh_nir_size, &key_tmp, has_key, info, features,
         static_set_mask);
      if (!obj->mesh_source)
         free(mesh_nir);
   }
   if (fbl_nir) {
      union hk_key fbl_key = key_tmp;
      fbl_key.fs.zs_self_dep = true;
      obj->fbl_source = hk_compile_source_create(
         fbl_nir, fbl_nir_size, &fbl_key, has_key, info, features,
         static_set_mask);
      if (!obj->fbl_source)
         free(fbl_nir);
   }
   if ((need_border_source && !obj->border_source) ||
       (min_lod_nir && !obj->min_lod_source) ||
       (sparse_bda_nir && !obj->sparse_bda_source) ||
       (mesh_nir && !obj->mesh_source) ||
       (fbl_nir && !obj->fbl_source)) {
      ralloc_free(lr_nir);
      ralloc_free(nir);
      hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   mesa_shader_stage sw_stage = nir->info.stage;
   const bool api_writes_external_memory =
      hk_shader_writes_external_memory(nir);

   if (sw_stage == MESA_SHADER_FRAGMENT) {
      key = &key_tmp;

      nir->info.fs.uses_sample_shading |= key->fs.force_sample_shading;

      /* Fixed-count fragments unroll in hk_compile_nir. Dynamic sample-rate
       * shaders retain their sample inputs until each variant is compiled.
       * Canonicalization is exact only at one sample; keep the draw-time
       * refusal for unsupported fixed-count export footprints.
       */
      if (agx_chip_agx3_path(dev->dev.chip) &&
          nir->info.fs.uses_sample_shading &&
          !sample_variants &&
          !hk_native_sample_shading_supported(nir, &key->fs, dev->dev.chip)) {
         g17p_collapsed_sample_shading = true;
         NIR_PASS(_, nir, agx_nir_lower_g17p_1x_sample_shading);
      }

      /* Force late-Z for Z/S self-deps. TODO: There's probably a less silly way
       * to do this.
       */
      if (key->fs.zs_self_dep) {
         nir_builder b =
            nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
         nir_discard_if(&b, nir_imm_false(&b));
         nir->info.fs.uses_discard = true;

         /* Late-Z alone only moves the depth test. Move the depth write too. */
         hk_fs_force_shader_depth_write(nir);
      }

      if (!sample_variants) {
         if (agx_chip_g17_m5(dev->dev.chip) &&
             (key_tmp.fs.m5_position_samples == 0 ||
              key_tmp.fs.m5_position_samples > 4))
            NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics_wide, false);
         else
            NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics, false);
      }
   } else if (sw_stage == MESA_SHADER_VERTEX) {
      key = &key_tmp;
   } else if (sw_stage == MESA_SHADER_TESS_CTRL) {
      /* A patch fits in a subgroup, so the AGX2 encoding can drop barriers
       * that only order TCS outputs, as the GL driver does. Its backend only
       * emits a threadgroup barrier in compute stages. The AGX3 encodings
       * keep them as device barriers on the lowered output buffer.
       */
      bool agx2 =
         agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2;

      /* Tessellation levels are compact scalar arrays on every chip; see
       * tcs_out_addr() in poly_nir_lower_tess.c. */
      NIR_PASS(_, nir, poly_nir_lower_tcs_with_options, agx2, true);
   }

   



   if (sw_stage == MESA_SHADER_MESH) {
      struct hk_shader *shader = hk_main_mesh_variant(obj);
      if (!(agx_chip_gen1_mesh(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip))) {
         ralloc_free(nir);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_UNKNOWN);
      }
      if (agx_chip_g17_m5(dev->dev.chip))
         NIR_PASS(_, nir, agx_nir_m5_canonicalize_empty_mesh);
      else
         NIR_PASS(_, nir, hk_g17p_mesh_default_counts);
      if ((agx_chip_gen1_mesh(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip)) &&
          nir->info.mesh.primitive_type == MESA_PRIM_POINTS &&
          !(nir->info.outputs_written & VARYING_BIT_PSIZ))
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  hk_mesh_default_point_size, nir_metadata_control_flow, NULL);
      if ((agx_chip_gen1_mesh(dev->dev.chip) ||
           (state && agx_chip_g17_m5(dev->dev.chip))) &&
          nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES &&
          !(nir->info.outputs_read & VARYING_BIT_PSIZ))
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  kill_mesh_triangle_psiz_write,
                  nir_metadata_control_flow, NULL);

      shader->info.mesh.max_vertices = nir->info.mesh.max_vertices_out;
      shader->info.mesh.max_primitives = nir->info.mesh.max_primitives_out;
      shader->info.mesh.prim = nir->info.mesh.primitive_type;
      shader->info.mesh.reads_draw_id = mesh_reads_draw_id;
      shader->info.mesh.reads_num_workgroups = mesh_reads_num_workgroups;
      shader->info.mesh.m5_no_grid_record = m5_no_grid_record;
      for (unsigned i = 0; i < 3; ++i)
         shader->info.mesh.local_size[i] = nir->info.workgroup_size[i];
      


      shader->info.mesh.vertex_outputs =
         nir->info.outputs_written & ~nir->info.per_primitive_outputs;
      shader->info.mesh.primitive_outputs =
         nir->info.per_primitive_outputs &
         (agx_chip_g17_m5(dev->dev.chip) ? nir->info.outputs_written : ~UINT64_C(0)) &
         ~VARYING_BIT_PRIMITIVE_INDICES;
      /* As for a hardware vertex shader (hk_lower_hw_vs()). Taken before the
       * M5 default-layer stores below, which write layer 0. */
      shader->info.default_layer_zero =
         !nir->info.layer_viewport_relative &&
         !(nir->info.outputs_written & VARYING_BIT_LAYER);





      NIR_PASS(_, nir, nir_opt_constant_folding);
      const bool sw_task = agx_chip_gen1_mesh(dev->dev.chip) &&
         !(info->flags & VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT);
      if (agx_chip_gen1_mesh(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip))
         NIR_PASS(_, nir, hk_lower_mesh_queries, !sw_task);
      const bool clip_m1_1 =
         hk_mesh_clip_m1_1(dev->vk.enabled_features.depthClipControl, state);
      /* G17P and M5 remap the exported z instead (agx_nir_lower_gen1_mesh /
       * agx_nir_lower_m5_mesh). */
      if (clip_m1_1 && !(agx_chip_gen1_mesh(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip))) {
         /* Mesh outputs cannot go through output temporaries. Refuse what
          * the lowering cannot convert rather than render the wrong depth. */
         if (!agx_nir_clip_m1_1_complete(nir)) {
            ralloc_free(nir);
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_errorf(dev, VK_ERROR_UNKNOWN,
                             "depthClipControl needs whole z+w mesh position stores");
         }
         NIR_PASS(_, nir, agx_nir_lower_clip_m1_1);
      }
      struct agx_m5_mesh_varyings varyings;
      if (agx_chip_g17_m5(dev->dev.chip)) {
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
         NIR_PASS(_, nir, agx_nir_lower_cull_distance_vs);
      }
      const bool m5_mesh = agx_chip_g17_m5(dev->dev.chip);
      /* The layer word must fit the native output limits
       * (agx_nir_lower_m5_mesh()). Keep the shader as it was to compile
       * instead where it does not. */
      nir_shader *m5_without_layer = NULL;
      if (m5_mesh && key_tmp.mesh.default_layer) {
         m5_without_layer = nir_shader_clone(NULL, nir);
         if (m5_without_layer && !hk_m5_mesh_default_layer(nir)) {
            ralloc_free(m5_without_layer);
            m5_without_layer = NULL;
         }
      }
   m5_mesh_layout:;
      bool layout_ok = m5_mesh ? agx_m5_mesh_gather_varyings(nir, &varyings)
                              : agx_gen1_mesh_gather_varyings(nir, &varyings);
      varyings.clip_m1_1 = clip_m1_1 && (agx_chip_gen1_mesh(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip));
      if ((agx_chip_gen1_mesh(dev->dev.chip) || m5_mesh) &&
          nir->info.mesh.primitive_type == MESA_PRIM_LINES)
         varyings.line_bias_root_B = hk_root_descriptor_offset(line_y_bias);
      /* Without the kernel's bound the pool cannot be sized: such shaders
       * keep failing to compile, as before it reported one. */
      if (dev->dev.params.max_mesh_workgroups)
         varyings.spill_root_B = hk_root_descriptor_offset(mesh_spill);

      nir_builder layout = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "native mesh raster interface");
      layout.shader->info.io_lowered = true;
      if (m5_mesh) {
         layout.shader->info.clip_distance_array_size = nir->info.clip_distance_array_size;
         layout.shader->info.cull_distance_array_size = nir->info.cull_distance_array_size;
      }
      layout.shader->info.outputs_written = VARYING_BIT_POS;
      nir_store_output(&layout, nir_undef(&layout, 4, 32),
         nir_imm_int(&layout, 0), .write_mask = 15,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      if (layout_ok && !m5_mesh && varyings.lv) {
         layout.shader->info.outputs_written |= VARYING_BIT_LAYER;
         nir_store_output(&layout, nir_undef(&layout, 1, 32),
            nir_imm_int(&layout, 0), .write_mask = 1,
            .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_LAYER, .num_slots = 1});
      }
      /* The CLIP_DIST slots also carry cull distances (user words only). */
      if (layout_ok && !m5_mesh) {
         layout.shader->info.clip_distance_array_size = varyings.clip_count;
         for (unsigned slot = VARYING_SLOT_CLIP_DIST0;
              slot <= VARYING_SLOT_CLIP_DIST1; ++slot) {
            const unsigned n = varyings.components[slot];
            if (!n)
               continue;
            layout.shader->info.outputs_written |= BITFIELD64_BIT(slot);
            nir_store_output(&layout, nir_undef(&layout, n, 32),
               nir_imm_int(&layout, 0), .write_mask = BITFIELD_MASK(n),
               .src_type = nir_type_float32,
               .io_semantics = {.location = slot, .num_slots = 1});
         }
      }
      if (layout_ok && !m5_mesh && varyings.components[VARYING_SLOT_PSIZ]) {
         layout.shader->info.outputs_written |= VARYING_BIT_PSIZ;
         nir_store_output(&layout, nir_undef(&layout, 1, 32),
            nir_imm_int(&layout, 0), .write_mask = 1,
            .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
      }
      for (unsigned slot = m5_mesh ? 0 : VARYING_SLOT_VAR0; layout_ok && slot < 64; ++slot) {
         const unsigned n = varyings.components[slot];
         if (!n)
            continue;
         layout.shader->info.outputs_written |= BITFIELD64_BIT(slot);
         nir_store_output(&layout, nir_undef(&layout, n, 32),
            nir_imm_int(&layout, 0), .write_mask = BITFIELD_MASK(n),
            .src_type = nir_type_float32,
            .io_semantics = {.location = slot, .num_slots = 1});
      }
      if (layout_ok && varyings.primitive_stride_B) {
         const unsigned page_words = varyings.components[AGX_MESH_PRIMITIVE_PAGE_SLOT];
         layout.shader->info.outputs_written |= BITFIELD64_BIT(AGX_MESH_PRIMITIVE_PAGE_SLOT);
         nir_store_output(&layout, nir_undef(&layout, page_words, 32), nir_imm_int(&layout, 0),
            .write_mask = BITFIELD_MASK(page_words), .src_type = nir_type_uint32,
            .io_semantics = {.location = AGX_MESH_PRIMITIVE_PAGE_SLOT, .num_slots = 1});
      }
      /* An M5 mesh layer/viewport is also a user word (see
       * agx_m5_mesh_gather_varyings), as for the M5 vertex stage. */
      agx_nir_lower_uvs(layout.shader, &shader->info.uvs,
                        m5_mesh && layout_ok && varyings.lv, false, -1);
      shader->info.uvs.mesh_primitive_page = varyings.primitive_stride_B != 0;
      shader->info.mesh.primitive_stride_B = varyings.primitive_stride_B;
      if (!m5_mesh)
         memcpy(shader->g17p_mesh_primitive_comps, varyings.primitive_comps,
                sizeof(shader->g17p_mesh_primitive_comps));
      ralloc_free(layout.shader);
      if (layout_ok && varyings.dynamic &&
          nir->info.known_interpolation_qualifiers) {
         


         struct agx_varyings_vs linked;
         agx_assign_uvs(&linked, &shader->info.uvs,
                        ~(nir->info.linear_varyings |
                          nir->info.perspective_varyings),
                        nir->info.linear_varyings);
         for (unsigned slot = 0; slot < 64; ++slot) {
            if (varyings.components[slot] && slot != VARYING_SLOT_PSIZ)
               varyings.first[slot] = linked.slots[slot];
         }
         if (varyings.components[VARYING_SLOT_PSIZ])
            varyings.first[VARYING_SLOT_PSIZ] = shader->info.uvs.group_offs[UVS_PSIZ];
         if (varyings.lv)
            varyings.lv_first = shader->info.uvs.group_offs[UVS_LAYER_VIEWPORT];
         varyings.dynamic = false;
      }
      layout_ok &= varyings.size == shader->info.uvs.size;
      layout_ok &= !varyings.clip_distance_count ||
         varyings.clip_distance_first == shader->info.uvs.group_offs[UVS_CLIP_DIST];
      layout_ok &= !m5_mesh || !varyings.lv ||
         varyings.lv_first == shader->info.uvs.group_offs[UVS_LAYER_VIEWPORT];
      /* Nor may the layer word take the user words past what a draw links
       * (hk_g17p_smooth_varyings_supported_uncached()). */
      layout_ok &= !m5_without_layer ||
         shader->info.uvs.user_size <= HK_AGX3_G17P_MAX_USER_WORDS;
      if (!layout_ok ||
          !(m5_mesh ? agx_nir_lower_m5_task_payload(nir,
                         hk_m5_task_payload_limit(dev->dev.params.features),
                         hk_m5_task_record(dev->dev.params.features) &&
                            !m5_no_grid_record ? AGX_M5_TASK_RECORD_PAYLOAD_BYTES : 0)
                    : agx_nir_lower_gen1_task_payload_probe(nir)) ||
          !(m5_mesh ? agx_nir_lower_m5_mesh(nir, &varyings)
                    : agx_nir_lower_gen1_mesh(nir, &varyings))) {
         if (m5_without_layer) {
            /* Drop this attempt, which the payload lowering may already
             * have changed, and lay out the shader as it was before the
             * layer stores, as without them. */
            ralloc_free(nir);
            nir = m5_without_layer;
            m5_without_layer = NULL;
            memset(&shader->info.uvs, 0, sizeof(shader->info.uvs));
            goto m5_mesh_layout;
         }
         ralloc_free(nir);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_errorf(dev, VK_ERROR_UNKNOWN,
                          "native mesh layout outside captured triangle contract");
      }
      if (key_tmp.mesh.default_layer) {
         const bool m5_default_layer = m5_without_layer != NULL;
         ralloc_free(m5_without_layer);
         if (m5_default_layer)
            shader->info.mesh.vertex_outputs |= VARYING_BIT_LAYER;
         /* A twin compiles with what this shader compiled with. */
         if (obj->border_source)
            obj->border_source->key.mesh.default_layer = m5_default_layer;
         if (obj->min_lod_source)
            obj->min_lod_source->key.mesh.default_layer = m5_default_layer;
         if (obj->sparse_bda_source)
            obj->sparse_bda_source->key.mesh.default_layer = m5_default_layer;
      }
      /* Per-primitive outputs can raise the exported vertex count. */
      shader->info.mesh.max_vertices = nir->info.mesh.max_vertices_out;
      shader->info.mesh.spill_B = varyings.spill_B;
      NIR_PASS(_, nir, agx_nir_lower_shared_atomic64_ex,
               hk_root_descriptor_offset(shared_atomic64_locks));
      if (agx_chip_g17_m5(dev->dev.chip))
         agx_preprocess_nir_m5_chip(nir, dev->dev.chip);
      else
         agx_preprocess_nir_native(nir, dev->dev.chip);
      result = hk_compile_nir(dev, pAllocator, nir, info->flags,
                             info->robustness, NULL, features, shader,
                             sw_stage, true, NULL, info->set_layout_count,
                             static_set_mask);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
      /* Native mesh lowering introduces private transport stores after the
       * API write class was gathered. They do not change this declaration. */
      shader->info.writes_external_memory = api_writes_external_memory;
      /* Gen1 native mesh (G17P) always launches through
       * HK_MESH_VARIANT_PREDICATED_OBJECT (hk_draw_mesh_g17p() and
       * hk_draw_mesh_sw_task() always supply object_params), so skip compiling
       * a duplicate HK_MESH_VARIANT_RAST object on G17P. */
      if (!agx_chip_gen1_mesh(dev->dev.chip)) {
      struct hk_shader *object = &obj->variants[HK_MESH_VARIANT_RAST];
      /* Mesh-only Vulkan pipelines use Apple's native three-thread
       * passthrough object stage, whose operand-bearing code is composed,
       * not copied from a fixed shader blob. */
      uint8_t body[64], size;
      if (!agx3_mesh_passthrough_object(0, body, &size)) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_UNKNOWN);
      }
      object->b.binary = malloc(size);
      if (!object->b.binary) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      memcpy(object->b.binary, body, size);
      object->code_ptr = object->b.binary;
      object->code_size = size;
      object->info.stage = MESA_SHADER_TASK;
      object->b.info.stage = MESA_SHADER_TASK;
      object->b.info.binary_size = size;
      object->b.info.main_size = size;
      object->b.info.nr_gprs = 8;
      object->b.info.workgroup_size[0] = 3;
      object->b.info.workgroup_size[1] = object->b.info.workgroup_size[2] = 1;
      result = hk_init_link_ht(object, MESA_SHADER_TASK);
      if (result == VK_SUCCESS)
         result = hk_upload_shader(dev, object);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
      hk_m5_mesh_passthrough_linked(object);
      object->compiled = true;
      }
      struct hk_shader *predicated =
         &obj->variants[HK_MESH_VARIANT_PREDICATED_OBJECT];
      nir_shader *object_nir = sw_task
         ? hk_build_task_mesh_object(dev->dev.chip)
         : hk_build_predicated_mesh_object(dev->dev.chip);
      if (!object_nir) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_UNKNOWN);
      }
      result = hk_compile_nir(dev, pAllocator, object_nir,
                             info->flags, info->robustness, NULL, features,
                             predicated, MESA_SHADER_TASK, true, NULL, 0, 0);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
      /* This compiler-generated object only transports the mesh launch. */
      predicated->info.writes_external_memory = false;
   } else if (sw_stage == MESA_SHADER_TASK &&
              agx_chip_gen1_mesh(dev->dev.chip)) {
      /* The software task stage: a compute kernel run ahead of the render. */
      const unsigned stride_B = LIBAGX_TASK_ENTRY_PAYLOAD_B +
                                ALIGN_POT(nir->info.task_payload_size, 16);
      hk_g17p_lower_task_kernel(nir);
      NIR_PASS(_, nir, agx_nir_lower_shared_atomic64_ex,
               hk_root_descriptor_offset(shared_atomic64_locks));
      agx_preprocess_nir_native(nir, dev->dev.chip);
      result = hk_compile_nir(dev, pAllocator, nir, info->flags,
                             info->robustness, NULL, features, &obj->variants[0],
                             sw_stage, false, NULL, info->set_layout_count,
                             static_set_mask);
      if (result == VK_SUCCESS) {
         obj->variants[0].info.writes_external_memory = api_writes_external_memory;
         obj->variants[0].info.mesh.payload_size_B = stride_B;
      }
   } else if (sw_stage == MESA_SHADER_TASK) {
      /* Compile the actual API object shader through captured native payload
       * addressing and child-grid UVSW, never as a CDM mesh producer.
       * taskShader is advertised only with the kernel's task mesh storage
       * (hk_m5_task_record). */
      /* The native object workgroup may be padded; the draw counts the
       * original API invocations for pipeline statistics. */
      for (unsigned i = 0; i < 3; ++i)
         obj->variants[0].info.mesh.local_size[i] = nir->info.workgroup_size[i];
      hk_m5_task_predicate(nir);
      const bool grid_record =
         hk_m5_task_record(dev->dev.params.features) && !m5_no_grid_record;
      /* agx_nir_lower_m5_task() moves the payload to device memory, where
       * payload atomics become device atomics, and AGX3 has no 64-bit ones.
       * The payload is private to the workgroup like shared memory, so lower
       * its 64-bit atomics to the shared memory locks first, together with
       * the shader's 64-bit shared atomics. */
      NIR_PASS(_, nir, agx_nir_lower_shared_atomic64_ex,
               hk_root_descriptor_offset(shared_atomic64_locks));
      if (!agx_chip_g17_m5(dev->dev.chip) ||
          !agx_nir_lower_m5_task(nir,
              hk_m5_task_payload_limit(dev->dev.params.features),
              grid_record)) {
         ralloc_free(nir);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_errorf(dev, VK_ERROR_UNKNOWN,
                          "native task layout outside captured object contract");
      }
      const uint32_t payload_size_B =
         (grid_record ? AGX_M5_TASK_RECORD_PAYLOAD_BYTES : 0u) +
         nir->info.task_payload_size;
      if (agx_chip_g17_m5(dev->dev.chip))
         agx_preprocess_nir_m5_chip(nir, dev->dev.chip);
      else
         agx_preprocess_nir_native(nir, dev->dev.chip);
      result = hk_compile_nir(dev, pAllocator, nir, info->flags,
                             info->robustness, NULL, features, &obj->variants[0],
                             sw_stage, true, NULL, info->set_layout_count,
                             static_set_mask);
      /* A refused task shader fails the shader creation, as every other
       * stage does. Kept, it would leave the object without a linked program
       * and fail only the draw (hk_draw_mesh_native). */
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
      obj->variants[0].info.writes_external_memory = api_writes_external_memory;
      /* hk_draw_mesh_native publishes the API grid and draw index to the
       * object stage's draw root only when it reads them. */
      obj->variants[0].info.mesh.reads_draw_id = mesh_reads_draw_id;
      obj->variants[0].info.mesh.reads_num_workgroups =
         mesh_reads_num_workgroups;
      obj->variants[0].info.mesh.m5_no_grid_record = m5_no_grid_record;
      obj->variants[0].info.mesh.payload_size_B = payload_size_B;
   } else if (sw_stage == MESA_SHADER_GEOMETRY) {
      struct hk_shader *main_variant = hk_main_gs_variant(obj);
      struct hk_shader *count_variant = hk_count_gs_variant(obj);

      nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;

      struct agx_gen1_ray_query_layout rq_layout =
         hk_gen1_ray_query_layout(dev, nir, 0);
      /* The raster replay is always a hardware vertex shader. */
      rq_layout.graphics_stage = dev->gen1_native_graphics_rq;
      const enum poly_gs_side_effects side_effects =
         hk_gs_side_effects_mode(dev->dev.chip);
      /* M5 software queries are lowered per variant by the split (see
       * hk_lower_nir_ex()). */
      const bool m5_gs_queries = !dev->gen1_native_rq && dev->m5_native_as &&
                                 nir->info.ray_queries > 0;
      if (!hk_nir_lower_gs(nir, &count, &rast, &pre_gs,
                           &count_variant->info.gs,
                           hk_native_rq_profile(dev) ? &rq_layout : NULL,
                           m5_gs_queries, side_effects, NULL)) {
         ralloc_free(nir);
         ralloc_free(count);
         ralloc_free(rast);
         ralloc_free(pre_gs);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_errorf(dev, VK_ERROR_UNKNOWN,
                          "Gen1 native GS ray query lowering failed");
      }

      const enum agx_isa_encoding gs_encoding =
         agx_chip_isa_encoding(dev->dev.chip);
      agx_preprocess_nir_for_encoding(count, gs_encoding);
      agx_preprocess_nir_for_encoding(rast, gs_encoding);
      agx_preprocess_nir_for_encoding(pre_gs, gs_encoding);
      /* A query the main kernel still needs left its traversal stack and ALU
       * there after the frontend preprocessing; give it the same pass as
       * the variants cloned from it. */
      if (m5_gs_queries)
         agx_preprocess_nir_for_encoding(nir, gs_encoding);

      /* The raster variant is a hardware vertex shader. On M5, match the
       * ordinary VS/TES default when the geometry producer has no point-size
       * output, including a producer that emits no vertices. Other chips keep
       * agx3b's raster variant, which writes no default point size.
       */
      if (agx_chip_hal300_path(dev->dev.chip))
         NIR_PASS(_, rast, nir_lower_default_point_size);

      struct hk_shader *shader = &obj->variants[HK_GS_VARIANT_RAST];
      if (agx_chip_native_agx3(dev->dev.chip)) {
         NIR_PASS(_, rast, nir_shader_intrinsics_pass,
                  hk_g17p_saturate_layer_viewport, nir_metadata_control_flow,
                  NULL);
      }
      hk_lower_hw_vs(dev, rast, shader, false,
                     agx_chip_agx3_path(dev->dev.chip),
                     true, hk_clip_m1_1(dev, features),
                     hk_root_descriptor_offset(draw.no_attachments));
      shader->info.gs = count_variant->info.gs;
      main_variant->info.gs = count_variant->info.gs;

      struct {
         nir_shader *in;
         struct hk_shader *out;
      } variants[] = {
         {nir, hk_main_gs_variant(obj)},
         {pre_gs, hk_pre_gs_variant(obj)},
         {count, count_variant},
         {rast, &obj->variants[HK_GS_VARIANT_RAST]},
      };

      for (unsigned v = 0; v < ARRAY_SIZE(variants); ++v) {
         if (variants[v].in) {
            /* hk_compile_nir() takes ownership, including on failure. */
            nir_shader *variant_nir = variants[v].in;
            variants[v].in = NULL;
            result =
               hk_compile_nir(dev, pAllocator, variant_nir, info->flags,
                              info->robustness, NULL, features, variants[v].out,
                              sw_stage, true, NULL, info->set_layout_count,
                              static_set_mask);

            if (result != VK_SUCCESS) {
               hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
               for (unsigned remaining = v + 1;
                    remaining < ARRAY_SIZE(variants); ++remaining)
                  ralloc_free(variants[remaining].in);
               return result;
            }
         }
      }
   } else if (sw_stage == MESA_SHADER_VERTEX ||
              sw_stage == MESA_SHADER_TESS_EVAL) {

      VkShaderStageFlags next_stage = info->next_stage_mask;

      /* Transform feedback is layered on top of geometry shaders. If there is
       * not a geometry shader in the pipeline, we will compile a geometry
       * shader for the purpose. Update the next_stage mask accordingly.
       */
      if (nir->xfb_info != NULL) {
         next_stage |= VK_SHADER_STAGE_GEOMETRY_BIT;
      }

      /* Native TES ray queries execute in Poly's compute variant, which
       * needs the software variant (see hk_tes_ray_queries_in_compute()).
       */
      if (sw_stage == MESA_SHADER_TESS_EVAL && nir->info.ray_queries > 0 &&
          hk_tes_ray_queries_in_compute(dev)) {
         next_stage |= VK_SHADER_STAGE_GEOMETRY_BIT;
      }

      if (sw_stage == MESA_SHADER_VERTEX) {
         assert(
            !(nir->info.inputs_read & BITFIELD64_MASK(VERT_ATTRIB_GENERIC0)) &&
            "Fixed-function attributes not used in Vulkan");

         /* Attributes are compacted into slots indexing fixed-size keys,
          * component masks and root tables, and the prolog ABI hands them
          * over in registers. A shader reading more than the advertised
          * maxVertexInputAttributes is invalid API usage; refuse it here
          * instead of indexing past those tables (DXVK's 18-attribute D3D9
          * fixed-function vertex shader did exactly that under the old
          * 16-attribute limit and crashed in the vertex fetch lowering).
          */
         const unsigned nr_attribs_read =
            util_bitcount64(nir->info.inputs_read >> VERT_ATTRIB_GENERIC0);
         const struct agx_device_key device_key =
            agx_gather_device_key(&dev->dev);
         const unsigned max_attribs = agx_max_vertex_attribs(&device_key);
         if (nr_attribs_read > max_attribs) {
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            ralloc_free(nir);
            return vk_errorf(dev, VK_ERROR_UNKNOWN,
                             "vertex shader reads %u attributes, device "
                             "supports %u",
                             nr_attribs_read, max_attribs);
         }

         NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
      }

      /* Fold constant offset srcs for IO. */
      NIR_PASS(_, nir, nir_opt_constant_folding);

      /* Only compile the software variant if we might use this shader with
       * geometry/tessellation. We need to compile the hardware variant
       * unconditionally to handle the VS -> null FS case, which does not
       * require setting the FRAGMENT bit.
       */
      bool sw_variant =
         next_stage & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                       VK_SHADER_STAGE_GEOMETRY_BIT);
      /* Keep the original NIR until the hardware compile tells us whether
       * to run this stage on the compute engine. */
      const bool may_need_compute = hk_queue_lacks_vertex_scratch(&dev->dev);

      for (enum hk_vs_variant v = 0; v < HK_VS_VARIANTS; ++v) {
         if (v == HK_VS_VARIANT_SW && !sw_variant)
            continue;

         struct hk_shader *shader = &obj->variants[v];
         bool hw = v == HK_VS_VARIANT_HW;
         bool last = !hw || (!sw_variant && !may_need_compute);

         /* Each variant gets its own NIR. To save an extra clone, we use the
          * original NIR for the last variant compiled. (Using it only for the
          * software variant leaked the original whenever that variant was not
          * needed, the common vertex -> fragment case.)
          */
         nir_shader *clone = last ? nir : nir_shader_clone(NULL, nir);

         /* Without a declared fragment successor this hardware variant is
          * only used for VS -> null FS. Geometry/tessellation and transform
          * feedback consume the separate software variant's outputs.
          * Remove unconsumed user outputs before assigning a UVS layout;
          * fixed-function outputs and side effects remain intact. */
         if (hw && !(next_stage & VK_SHADER_STAGE_FRAGMENT_BIT)) {
            NIR_PASS(_, clone, nir_remove_outputs, MESA_SHADER_FRAGMENT,
                     BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32), 0);
         }

         NIR_PASS(_, clone, agx_nir_gather_vs_inputs,
                  shader->info.vs.attrib_components_read);

         if (sw_stage == MESA_SHADER_VERTEX) {
            const bool has_vertex_robustness =
               vk_features != NULL || twin_has_vertex_robustness;
            shader->info.vs.use_prolog = !(key && key->vs.skip_prolog);
            shader->info.vs.attribs_read =
               nir->info.inputs_read >> VERT_ATTRIB_GENERIC0;
            shader->info.vs.has_vertex_robustness = has_vertex_robustness;
            shader->info.vs.vertex_robustness =
               has_vertex_robustness
                  ? hk_vertex_robustness_from_vk(info->robustness->vertex_inputs)
                  : AGX_ROBUSTNESS_DISABLED;

            if (shader->info.vs.use_prolog) {
               NIR_PASS(_, clone, agx_nir_lower_vs_input_to_prolog);
            } else {
               struct agx_velem_key attribs[AGX_MAX_ATTRIBS] = {0};
               for (unsigned a = 0; a < AGX_MAX_ATTRIBS; ++a) {
                  if (key->vs.attribs[a].format &&
                      (shader->info.vs.attribs_read & BITFIELD_BIT(a))) {
                     unsigned slot = util_bitcount64(
                        shader->info.vs.attribs_read & BITFIELD_MASK(a));

                     attribs[slot] = key->vs.attribs[a];
                  }
               }

               struct agx_robustness agx_rs = {
                  .soft_fault = agx_has_soft_fault(&dev->dev),
                  .level = hk_vertex_robustness_level(
                     dev, shader,
                     VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT),
               };

               if (agx_chip_native_or_m5(dev->dev.chip))
                  agx_nir_lower_vbo_raw(clone, attribs, agx_rs,
                                        !key->vs.static_strides);
               else
                  agx_nir_lower_vbo(clone, attribs, agx_rs,
                                    !key->vs.static_strides);

               unsigned nr = DIV_ROUND_UP(
                  BITSET_LAST_BIT(shader->info.vs.attrib_components_read), 4);
               /* Native query state owns uniform halves 0..167; the vertex
                * ABI then starts at 168, as the prolog key and the bound
                * uniform ranges already assume. */
               const bool query_prefix =
                  dev->gen1_native_graphics_rq && hk_nir_has_ray_query(clone);
               agx_nir_lower_non_monolithic_uniforms_at(clone, nr,
                                                        query_prefix ? 168 : 0);
            }
         }

         /* hk_compile_nir takes ownership of the clone */
         result =
            hk_compile_nir(dev, pAllocator, clone, info->flags,
                           info->robustness, key, features, shader, sw_stage,
                           hw, nir->xfb_info, info->set_layout_count,
                           static_set_mask);
         if (result != VK_SUCCESS) {
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            if (!last)
               ralloc_free(nir);
            return result;
         }
         shader->info.vs.covers_clip_square = vs_covers_clip_square;
         if (hw && may_need_compute && !sw_variant) {
            sw_variant = hk_vertex_scratch_needs_compute(&dev->dev, shader);
            if (!sw_variant) {
               ralloc_free(nir);
               break;
            }
         }
      }
   } else if (sample_variants) {
      /* The sample count is dynamic API state, but native coverage words and
       * export registers depend on it. Compile the same native specialization
       * as a fixed-count pipeline, without changing GPU batching or inserting
       * an AGX2 machine-code loop into a G17P fragment. The one-sample
       * program compiles now; the multisample ones on first use, so a
       * library that never meets a multisampled draw does not pay for them.
       * Refuse a shape no sample count can export now, as before. */
      if (nir->info.fs.uses_sample_shading) {
         const unsigned max_samples = agx_chip_g17_m5(dev->dev.chip) ? 8 : 4;
         for (unsigned samples = 2; samples <= max_samples; samples *= 2) {
            key->fs.g17p_samples = samples;
            if (agx_chip_hal300_path(dev->dev.chip))
               key->fs.m5_position_samples = samples;
            if (!hk_native_sample_shading_supported(nir, &key->fs, dev->dev.chip)) {
               ralloc_free(lr_nir);
               ralloc_free(nir);
               hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
               /* Same contract as above: not a legal code for any caller of
                * hk_compile_shaders(). */
               return vk_error(dev, VK_ERROR_UNKNOWN);
            }
         }
      }
      key->fs.g17p_samples = 0;
      if (agx_chip_hal300_path(dev->dev.chip))
         key->fs.m5_position_samples = 0;

      result = hk_fs_sample_source_init(obj, nir, lr_nir, &lr_info, has_ia,
                                        key, info, features, static_set_mask);
      ralloc_free(lr_nir);
      lr_nir = NULL;
      if (result == VK_SUCCESS)
         result = hk_compile_fs_sample_variant(dev, pAllocator, nir, obj, 1);
      else
         ralloc_free(nir);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   } else {
      struct hk_shader *shader = hk_only_variant(obj);

      /* hk_compile_nir takes ownership of nir */
      result = hk_compile_nir(dev, pAllocator, nir, info->flags,
                              info->robustness, key, features, shader, sw_stage,
                              true, NULL, info->set_layout_count,
                              static_set_mask);
      if (result != VK_SUCCESS) {
         ralloc_free(lr_nir);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
      if (shader->info.agx3_combined_sampler_valid)
         obj->any_variant_combined_sampler = true;
      if (sw_stage == MESA_SHADER_COMPUTE && local_pack_lb.valid)
         shader->pack_loop_bound = local_pack_lb;
      if (bs_cand && bs_cand->tiled_nir && sw_stage == MESA_SHADER_COMPUTE) {
         nir_shader *tiled_nir = bs_cand->tiled_nir;
         bs_cand->tiled_nir = NULL;
         struct hk_byte_stencil_variant *bs = calloc(1, sizeof(*bs));
         if (bs) {
            bs->plan = bs_cand->plan;
            hk_lower_nir_ex(dev, tiled_nir, info->robustness, false,
                         info->next_stage_mask, info->set_layout_count,
                         info->set_layouts, features, false, false,
                            &bs->shader.pack_loop_bound);
            VkResult bs_res = hk_compile_nir(
               dev, pAllocator, tiled_nir, info->flags, info->robustness, key,
               features, &bs->shader, sw_stage, true, NULL,
               info->set_layout_count, static_set_mask);
            if (bs_res == VK_SUCCESS) {
               obj->byte_stencil = bs;
            } else {
               hk_shader_destroy(dev, &bs->shader, true);
               free(bs);
            }
         } else {
            ralloc_free(tiled_nir);
         }
      }
      if (s2d_cand && s2d_cand->tiled_nir && sw_stage == MESA_SHADER_COMPUTE) {
         nir_shader *tiled_nir = s2d_cand->tiled_nir;
         nir_shader *sobel_nms_nir = s2d_cand->sobel_nms_nir;
         s2d_cand->tiled_nir = NULL;
         s2d_cand->sobel_nms_nir = NULL;
         if (sobel_nms_nir)
            ralloc_steal(NULL, sobel_nms_nir);
         struct hk_2d_stencil_variant *s2d = calloc(1, sizeof(*s2d));
         if (s2d) {
            s2d->plan = s2d_cand->plan;
            hk_lower_nir_ex(dev, tiled_nir, info->robustness, false,
                         info->next_stage_mask, info->set_layout_count,
                         info->set_layouts, features, false, false,
                            &s2d->shader.pack_loop_bound);
            VkResult s2d_res = hk_compile_nir(
               dev, pAllocator, tiled_nir, info->flags, info->robustness, key,
               features, &s2d->shader, sw_stage, true, NULL,
               info->set_layout_count, static_set_mask);
            if (s2d_res == VK_SUCCESS) {
               obj->stencil_2d = s2d;
               /* Optional: without it the queue just never fuses this
                * Sobel. */
               struct hk_compute_pair_producer *producer =
                  sobel_nms_nir ? hk_compute_pair_sobel_producer_create(dev)
                                : NULL;
               if (producer) {
                  hk_lower_nir(dev, sobel_nms_nir, info->robustness, false,
                               info->next_stage_mask, info->set_layout_count,
                               info->set_layouts, features);
                  VkResult fused_res = hk_compile_nir(
                     dev, pAllocator, sobel_nms_nir, info->flags,
                     info->robustness, key, features, producer->variants[0].shader,
                     sw_stage, true, NULL, info->set_layout_count,
                     static_set_mask);
                  sobel_nms_nir = NULL;
                  if (fused_res == VK_SUCCESS)
                     s2d->sobel_nms = producer;
                  else
                     hk_compute_pair_producer_unref(producer);
               }
            } else {
               hk_shader_destroy(dev, &s2d->shader, true);
               free(s2d);
            }
         } else {
            ralloc_free(tiled_nir);
         }
         ralloc_free(sobel_nms_nir);
      }
      if (co_cand && co_cand->opt_nir && sw_stage == MESA_SHADER_COMPUTE) {
         nir_shader *opt_nir = co_cand->opt_nir;
         co_cand->opt_nir = NULL;
         struct hk_compute_opt_variant *co = calloc(1, sizeof(*co));
         if (co) {
            co->plan = co_cand->plan;
            hk_lower_nir_ex(dev, opt_nir, info->robustness, false,
                         info->next_stage_mask, info->set_layout_count,
                         info->set_layouts, features, false, false,
                            &co->shader.pack_loop_bound);
            VkResult co_res = hk_compile_nir(
               dev, pAllocator, opt_nir, info->flags, info->robustness, key,
               features, &co->shader, sw_stage, true, NULL,
               info->set_layout_count, static_set_mask);
            if (co_res == VK_SUCCESS) {
               obj->compute_opt = co;
            } else {
               hk_shader_destroy(dev, &co->shader, true);
               free(co);
            }
         } else {
            ralloc_free(opt_nir);
         }
      }
      if (sw_stage == MESA_SHADER_FRAGMENT) {
         shader->info.fs.has_input_attachments |= has_ia;
         if (lr_nir) {
            hk_prepare_local_read_nir(dev, lr_nir, &lr_info, info->robustness,
                                      key, features, info->set_layout_count,
                                      static_set_mask, shader);
            lr_nir = NULL;
         }
      }
   }
   ralloc_free(lr_nir);

   /* hk_compile_nir() runs after the collapse above, so by the time it fills
    * hk_shader_info the NIR flag is already cleared.  Publish the API-level
    * intent here, where every variant exists and has been compiled.
    */
   if (sw_stage == MESA_SHADER_FRAGMENT && g17p_collapsed_sample_shading)
      hk_only_variant(obj)->info.fs.uses_sample_shading = true;

   result = hk_shader_prepare_device_for_stage(dev, sw_stage);
   if (result != VK_SUCCESS) {
      hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
      return result;
   }

   *shader_out = obj;
   return VK_SUCCESS;
}


VkResult
hk_compile_shader(struct hk_device *dev, struct vk_shader_compile_info *info,
                  const struct vk_graphics_pipeline_state *state,
                  const struct vk_features *features,
                  const VkAllocationCallbacks *allocator,
                  struct hk_api_shader **shader_out)
{
   struct hk_byte_stencil_candidate bs_cand = {0};
   struct hk_byte_stencil_candidate *bs_ptr = NULL;
   struct hk_2d_stencil_candidate s2d_cand = {0};
   struct hk_2d_stencil_candidate *s2d_ptr = NULL;
   struct hk_compute_opt_candidate co_cand = {0};
   struct hk_compute_opt_candidate *co_ptr = NULL;
   if (info && info->nir) {
      if (hk_maybe_build_byte_stencil(dev, info->nir, info, &bs_cand))
         bs_ptr = &bs_cand;
      else if (hk_maybe_build_2d_stencil(dev, info->nir, info, &s2d_cand))
         s2d_ptr = &s2d_cand;
      else if (hk_maybe_build_compute_opt(dev, info->nir, info, &co_cand))
         co_ptr = &co_cand;
   }

   VkResult result = hk_compile_shader_impl(dev, info, state, features,
                                            allocator, NULL, NULL, false, false,
                                            -1, false, false, bs_ptr, s2d_ptr,
                                            co_ptr, NULL, NULL, false, false,
                                            false, false, false, HK_TWIN_BORDER,
                                            false, NULL, shader_out);
   if (bs_cand.tiled_nir)
      ralloc_free(bs_cand.tiled_nir);
   if (s2d_cand.tiled_nir)
      ralloc_free(s2d_cand.tiled_nir);
   if (co_cand.opt_nir)
      ralloc_free(co_cand.opt_nir);
   return result;
}

enum hk_deser_emulation_mode {
   HK_DESER_EMU_PROMOTE,
   HK_DESER_EMU_EXACT,
};

static bool
hk_api_shader_serialize(struct vk_device *vk_dev,
                        const struct vk_shader *vk_shader, struct blob *blob);

static VkResult
hk_deserialize_api_shader_impl(struct vk_device *vk_dev,
                               struct blob_reader *blob,
                               uint32_t binary_version,
                               const VkAllocationCallbacks *pAllocator,
                               bool cache_candidate,
                               enum hk_deser_emulation_mode emu_mode,
                               struct vk_shader **shader_out);

static struct hk_border_source *
hk_border_source_clone(const struct hk_border_source *from);

static VkResult
hk_compile_twin(struct hk_device *dev, const struct hk_api_shader *obj,
                const struct hk_border_source *src,
                const struct agx_m5_mesh_varyings *mesh_fs,
                enum hk_twin_kind twin_kind, bool keep_border_emu,
                const VkAllocationCallbacks *pAllocator,
                struct hk_api_shader **built)
{
   *built = NULL;
   nir_shader *nir = NULL;
   if (src->nir) {
      nir = hk_deserialize_nested_nir(NULL, src->nir, src->nir_size,
                                      obj->vk.stage);
   } else if (src == obj->border_source && obj->min_lod_source &&
              obj->min_lod_source->nir) {
      nir = hk_deserialize_nested_nir(NULL, obj->min_lod_source->nir,
                                      obj->min_lod_source->nir_size,
                                      obj->vk.stage);
      if (nir)
         hk_lower_nir_post_tex(dev, nir, &src->robustness, false,
                               obj->sparse_bda_source == NULL, false);
   }
   if (!nir)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_shader_compile_info info = {
      .stage = obj->vk.stage,
      .flags = src->flags,
      .next_stage_mask = src->next_stage_mask,
      .nir = nir,
      .robustness = &src->robustness,
      .set_layout_count = src->set_layout_count,
   };
   struct hk_api_shader *shader = NULL;
   /* A twin keeps the payload layout of the shader it stands in for: it is
    * drawn with the same partner stage. */
   const bool m5_no_grid_record = obj->variants[0].info.mesh.m5_no_grid_record;
   const bool has_ia =
      obj->vk.stage == MESA_SHADER_FRAGMENT &&
      obj->variants[0].info.fs.has_input_attachments;
   const bool twin_has_vertex_robustness =
      obj->vk.stage == MESA_SHADER_VERTEX &&
      obj->variants[HK_VS_VARIANT_HW].info.vs.has_vertex_robustness;
   const bool twin_deferred_min_lod =
      twin_kind == HK_TWIN_SPARSE_BDA &&
      (obj->min_lod_source != NULL || obj->sparse_bda_deferred_min_lod);
   const bool twin_min_lod_lowered =
      twin_kind != HK_TWIN_MIN_LOD && !twin_deferred_min_lod &&
      obj->min_lod_emulating;
   const bool twin_sparse_bda_lowered =
      twin_kind != HK_TWIN_SPARSE_BDA && obj->sparse_bda_guarded;
   VkResult result = hk_compile_shader_impl(dev, &info, NULL, NULL, pAllocator,
                                            src, mesh_fs, false, false, -1,
                                            m5_no_grid_record,
                                            twin_has_vertex_robustness, NULL,
                                            NULL, NULL, NULL, NULL, has_ia,
                                            twin_deferred_min_lod,
                                            twin_min_lod_lowered, false,
                                            twin_sparse_bda_lowered, twin_kind,
                                            keep_border_emu, NULL, &shader);
   if (result == VK_SUCCESS) {
      for (unsigned v = 0; v < hk_api_num_variants(shader); ++v) {
         if (shader->variants[v].g17p_mono_postopt_nir) {
            ralloc_free(shader->variants[v].g17p_mono_postopt_nir);
            shader->variants[v].g17p_mono_postopt_nir = NULL;
         }
      }
   }
   if (result == VK_SUCCESS && twin_kind != HK_TWIN_MIN_LOD &&
       twin_kind != HK_TWIN_SPARSE_BDA && obj->min_lod_source &&
       !shader->min_lod_source) {
      shader->min_lod_source = hk_border_source_clone(obj->min_lod_source);
      if (!shader->min_lod_source) {
         hk_api_shader_destroy(&dev->vk, &shader->vk, pAllocator);
         shader = NULL;
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   if (result == VK_SUCCESS && twin_kind != HK_TWIN_SPARSE_BDA &&
       obj->sparse_bda_source && !shader->sparse_bda_source) {
      shader->sparse_bda_source = hk_border_source_clone(obj->sparse_bda_source);
      if (!shader->sparse_bda_source) {
         hk_api_shader_destroy(&dev->vk, &shader->vk, pAllocator);
         shader = NULL;
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else if (twin_kind == HK_TWIN_MIN_LOD ||
                 obj->sparse_bda_deferred_min_lod) {
         shader->sparse_bda_deferred_min_lod = true;
      }
   }
   *built = result == VK_SUCCESS ? shader : NULL;
   return result;
}

static void
hk_hash_border_source(struct mesa_blake3 *ctx,
                      const struct hk_border_source *src)
{
   const uint8_t present = src != NULL;
   _mesa_blake3_update(ctx, &present, sizeof(present));
   if (!src)
      return;
   const uint8_t has_key = src->has_key;
   _mesa_blake3_update(ctx, &has_key, sizeof(has_key));
   _mesa_blake3_update(ctx, &src->key, sizeof(src->key));
   _mesa_blake3_update(ctx, &src->flags, sizeof(src->flags));
   _mesa_blake3_update(ctx, &src->next_stage_mask,
                       sizeof(src->next_stage_mask));
   _mesa_blake3_update(ctx, &src->robustness, sizeof(src->robustness));
   _mesa_blake3_update(ctx, &src->features, sizeof(src->features));
   _mesa_blake3_update(ctx, &src->set_layout_count,
                       sizeof(src->set_layout_count));
   _mesa_blake3_update(ctx, &src->static_set_mask,
                       sizeof(src->static_set_mask));
   const uint32_t nir_size = (uint32_t)src->nir_size;
   _mesa_blake3_update(ctx, &nir_size, sizeof(nir_size));
   if (src->nir_size)
      _mesa_blake3_update(ctx, src->nir, src->nir_size);
}

/* Disk-cache key for a custom-border or image-view minLod twin, shared
 * between eager promotion during pipeline-cache deserialization and lazy
 * draw-time twin builds so pre-warmed border=0 / min_lod=0 pipeline caches
 * reuse promoted twins across runs without recompiling. */
static bool
hk_emulation_twin_cache_key(struct hk_device *dev,
                            const struct hk_api_shader *obj,
                            const struct hk_border_source *src,
                            enum hk_twin_kind twin_kind,
                            bool keep_border_emu,
                            cache_key out)
{
   struct disk_cache *cache = hk_device_physical(dev)->vk.disk_cache;
   if (!cache)
      return false;

   const bool effective_border =
      obj->border_source != NULL ? keep_border_emu : obj->border_emulating;
   const bool effective_min_lod =
      twin_kind == HK_TWIN_MIN_LOD ? true : obj->min_lod_emulating;
   const uint32_t binary_version = hk_shader_binary_version(dev->dev.chip);
   const uint8_t stage = (uint8_t)obj->vk.stage;
   const uint8_t flags =
      (effective_border ? (1u << 0) : 0u) |
      (effective_min_lod ? (1u << 1) : 0u) |
      (obj->sparse_bda_guarded ? (1u << 2) : 0u) |
      (hk_sparse_bda_guarded(dev) ? (1u << 3) : 0u) |
      (obj->sparse_bda_deferred_min_lod ? (1u << 4) : 0u) |
      (obj->variants[0].info.mesh.m5_no_grid_record ? (1u << 5) : 0u) |
      ((obj->vk.stage == MESA_SHADER_FRAGMENT &&
        obj->variants[0].info.fs.has_input_attachments) ? (1u << 6) : 0u) |
      ((obj->vk.stage == MESA_SHADER_VERTEX &&
        obj->variants[HK_VS_VARIANT_HW].info.vs.has_vertex_robustness)
          ? (1u << 7) : 0u);
   const uint8_t flags2 =
      (obj->mesh_source != NULL ? (1u << 0) : 0u) |
      (dev->vk.enabled_features.meshShader ? (1u << 2) : 0u) |
      (dev->vk.enabled_features.depthClipControl ? (1u << 3) : 0u) |
      (dev->vk.enabled_features.sparseResidencyBuffer ? (1u << 4) : 0u) |
      (dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind
          ? (1u << 5) : 0u) |
      (obj->border_source != NULL ? (1u << 6) : 0u) |
      (twin_kind == HK_TWIN_MIN_LOD ? (1u << 7) : 0u);

   struct mesa_blake3 ctx;
   blake3_hash hash;
   _mesa_blake3_init(&ctx);
   static const char tag[] = "hk emulation twin v2";
   _mesa_blake3_update(&ctx, tag, sizeof(tag));
   _mesa_blake3_update(&ctx, &binary_version, sizeof(binary_version));
   _mesa_blake3_update(&ctx, &stage, sizeof(stage));
   _mesa_blake3_update(&ctx, &flags, sizeof(flags));
   _mesa_blake3_update(&ctx, &flags2, sizeof(flags2));
   hk_hash_border_source(&ctx, src);
   if (src != obj->min_lod_source)
      hk_hash_border_source(&ctx, obj->min_lod_source);
   hk_hash_border_source(&ctx, obj->sparse_bda_source);
   _mesa_blake3_final(&ctx, hash);
   disk_cache_compute_key(cache, hash, sizeof(hash), out);
   return true;
}

static bool
hk_emulation_twin_load(struct hk_device *dev, const cache_key key,
                       uint32_t binary_version, mesa_shader_stage stage,
                       bool want_border, bool want_min_lod,
                       const VkAllocationCallbacks *pAllocator,
                       struct hk_api_shader **out)
{
   size_t size;
   void *data = disk_cache_get(hk_device_physical(dev)->vk.disk_cache, key,
                               &size);
   if (!data)
      return false;

   struct blob_reader reader;
   blob_reader_init(&reader, data, size);
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_deserialize_api_shader_impl(
      &dev->vk, &reader, binary_version, pAllocator, false,
      HK_DESER_EMU_EXACT, &vk_shader);
   free(data);
   if (res != VK_SUCCESS)
      return false;

   struct hk_api_shader *twin =
      container_of(vk_shader, struct hk_api_shader, vk);
   const bool ok = !reader.overrun && reader.current == reader.end &&
                   twin->vk.stage == stage &&
                   (!want_border || !twin->border_source) &&
                   (want_border || !twin->border_emulating) &&
                   (!want_min_lod || (twin->min_lod_emulating &&
                                      !twin->min_lod_source)) &&
                   (want_min_lod || !twin->min_lod_emulating);
   if (!ok) {
      hk_api_shader_destroy(&dev->vk, &twin->vk, pAllocator);
      return false;
   }

   *out = twin;
   return true;
}

static void
hk_emulation_twin_store(struct hk_device *dev,
                        const struct hk_api_shader *twin,
                        const cache_key key)
{
   struct blob blob;
   blob_init(&blob);
   if (hk_api_shader_serialize(&dev->vk, &twin->vk, &blob) &&
       !blob.out_of_memory) {
      disk_cache_put(hk_device_physical(dev)->vk.disk_cache, key, blob.data,
                     blob.size, NULL);
   }
   blob_finish(&blob);
}

static VkResult
hk_get_or_compile_emulation_twin(struct hk_device *dev,
                                 const struct hk_api_shader *obj,
                                 const struct hk_border_source *src,
                                 enum hk_twin_kind twin_kind,
                                 bool keep_border_emu,
                                 const VkAllocationCallbacks *pAllocator,
                                 struct hk_api_shader **out)
{
   *out = NULL;
   const bool want_border =
      obj->border_source != NULL ? keep_border_emu : obj->border_emulating;
   const bool want_min_lod =
      twin_kind == HK_TWIN_MIN_LOD ? true : obj->min_lod_emulating;
   const uint32_t binary_version = hk_shader_binary_version(dev->dev.chip);

   cache_key key;
   const bool have_key = hk_emulation_twin_cache_key(
      dev, obj, src, twin_kind, keep_border_emu, key);
   if (have_key &&
       hk_emulation_twin_load(dev, key, binary_version, obj->vk.stage,
                              want_border, want_min_lod, pAllocator, out)) {
      p_atomic_set(&(*out)->prelink_pending, 1);
      return VK_SUCCESS;
   }

   VkResult result = hk_compile_twin(dev, obj, src, NULL, twin_kind,
                                     keep_border_emu, pAllocator, out);
   if (result == VK_SUCCESS) {
      if (have_key)
         hk_emulation_twin_store(dev, *out, key);
      p_atomic_set(&(*out)->prelink_pending, 1);
   }
   return result;
}

static struct hk_api_shader *
hk_source_twin(struct hk_device *dev, struct hk_api_shader *obj,
               struct hk_border_source *src, enum hk_twin_kind twin_kind)
{
   struct hk_api_shader *twin = p_atomic_read(&src->twin);
   if (twin)
      return twin;

   simple_mtx_lock(&src->lock);
   if (!src->twin) {
      const bool use_emulation_cache =
         (src == obj->border_source && twin_kind == HK_TWIN_BORDER) ||
         (src == obj->min_lod_source && twin_kind == HK_TWIN_MIN_LOD);
      if (use_emulation_cache)
         hk_get_or_compile_emulation_twin(dev, obj, src, twin_kind, true,
                                          NULL, &twin);
      else
         hk_compile_twin(dev, obj, src, NULL, twin_kind, true, NULL, &twin);
      p_atomic_set(&src->twin, twin);
   }
   twin = src->twin;
   simple_mtx_unlock(&src->lock);
   return twin;
}

struct hk_api_shader *
hk_border_twin(struct hk_device *dev, struct hk_api_shader *obj)
{
   return hk_source_twin(dev, obj, obj->border_source, HK_TWIN_BORDER);
}

struct hk_api_shader *
hk_min_lod_twin(struct hk_device *dev, struct hk_api_shader *obj)
{
   return hk_source_twin(dev, obj, obj->min_lod_source, HK_TWIN_MIN_LOD);
}

struct hk_api_shader *
hk_sparse_bda_twin(struct hk_device *dev, struct hk_api_shader *obj)
{
   return hk_source_twin(dev, obj, obj->sparse_bda_source, HK_TWIN_SPARSE_BDA);
}

struct hk_api_shader *
hk_fbl_twin(struct hk_device *dev, struct hk_api_shader *obj)
{
   return hk_source_twin(dev, obj, obj->fbl_source, HK_TWIN_BORDER);
}

VkResult
hk_mesh_fs_twin(struct hk_device *dev, struct hk_api_shader *obj,
                const struct hk_shader *mesh, struct hk_api_shader **out)
{
   struct hk_border_source *src = obj->mesh_source;
   const uint8_t *comps = mesh->g17p_mesh_primitive_comps;
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&src->lock);
   struct hk_mesh_fs_twin *twin = obj->mesh_twins;
   while (twin && memcmp(twin->comps, comps, sizeof(twin->comps)))
      twin = twin->next;
   if (!twin && !(twin = calloc(1, sizeof(*twin)))) {
      result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   } else if (!twin->shader) {
      /* A listed twin always has a shader, so this one is new. */
      struct agx_m5_mesh_varyings layout = {0};
      memcpy(layout.primitive_comps, comps, sizeof(twin->comps));
      agx_gen1_mesh_record_layout(&layout);
      result = hk_compile_twin(dev, obj, src, &layout, HK_TWIN_BORDER, true,
                               NULL, &twin->shader);
      if (result == VK_SUCCESS) {
         memcpy(twin->comps, comps, sizeof(twin->comps));
         twin->next = obj->mesh_twins;
         obj->mesh_twins = twin;
      } else {
         free(twin);
         twin = NULL;
      }
   }
   simple_mtx_unlock(&src->lock);
   *out = twin ? twin->shader : NULL;
   return result;
}

static void
nir_opts(nir_shader *nir, void *data)
{
   bool single_block = true;
   nir_foreach_function_impl(impl, nir) {
      if (!exec_list_is_singular(&impl->body)) {
         single_block = false;
         break;
      }
   }
   const bool has_loops = !single_block && agx_nir_has_loop(nir);

   const nir_opt_peephole_select_options peephole_select_options = {
      .limit = 8,
      .expensive_alu_ok = true,
      .discard_ok = true,
   };

   enum {
      OPT_LOOP = 0,
      OPT_COPY_PROP = 1,
      OPT_REMOVE_PHIS = 2,
      OPT_DCE = 3,
      OPT_IF = 4,
      OPT_DEAD_CF = 5,
      OPT_CSE = 6,
      OPT_PEEPHOLE_SELECT = 7,
      OPT_PHI_PRECISION = 8,
      OPT_ALGEBRAIC = 9,
      OPT_CONSTANT_FOLDING = 10,
      OPT_UNDEF = 11,
      OPT_LOOP_UNROLL = 12,
      NUM_PASSES = 13,
   };

   uint32_t active = (1u << NUM_PASSES) - 1u;
   if (!has_loops)
      active &= ~((1u << OPT_LOOP) | (1u << OPT_LOOP_UNROLL));
   if (single_block)
      active &= ~((1u << OPT_REMOVE_PHIS) | (1u << OPT_IF) |
                  (1u << OPT_DEAD_CF) | (1u << OPT_PEEPHOLE_SELECT) |
                  (1u << OPT_PHI_PRECISION));

   const uint32_t dce_wake =
      ((1u << OPT_LOOP) | (1u << OPT_IF) | (1u << OPT_DEAD_CF) |
       (1u << OPT_PEEPHOLE_SELECT) | (1u << OPT_PHI_PRECISION) |
       (1u << OPT_ALGEBRAIC) | (1u << OPT_LOOP_UNROLL)) &
      active;

   uint32_t pending = active;
   for (int p = 0; pending != 0; p = (p + 1) % NUM_PASSES) {
      if (!(pending & (1u << p)))
         continue;
      pending &= ~(1u << p);

      bool progress = false;
      uint32_t wake = active;

      switch (p) {
      case OPT_LOOP:
         NIR_PASS(progress, nir, nir_opt_loop);
         break;
      case OPT_COPY_PROP:
         NIR_PASS(progress, nir, nir_opt_copy_prop);
         wake = active & ~(1u << OPT_COPY_PROP);
         break;
      case OPT_REMOVE_PHIS:
         NIR_PASS(progress, nir, nir_opt_remove_phis);
         break;
      case OPT_DCE:
         NIR_PASS(progress, nir, nir_opt_dce);
         wake = dce_wake;
         break;
      case OPT_IF:
         NIR_PASS(progress, nir, nir_opt_if, 0);
         break;
      case OPT_DEAD_CF:
         NIR_PASS(progress, nir, nir_opt_dead_cf);
         break;
      case OPT_CSE:
         NIR_PASS(progress, nir, nir_opt_cse);
         wake = active & ~(1u << OPT_CSE);
         break;
      case OPT_PEEPHOLE_SELECT:
         NIR_PASS(progress, nir, nir_opt_peephole_select,
                  &peephole_select_options);
         break;
      case OPT_PHI_PRECISION:
         NIR_PASS(progress, nir, nir_opt_phi_precision);
         break;
      case OPT_ALGEBRAIC:
         NIR_PASS(progress, nir, nir_opt_algebraic);
         break;
      case OPT_CONSTANT_FOLDING:
         NIR_PASS(progress, nir, nir_opt_constant_folding);
         wake = active & ~(1u << OPT_CONSTANT_FOLDING);
         break;
      case OPT_UNDEF:
         NIR_PASS(progress, nir, nir_opt_undef);
         break;
      case OPT_LOOP_UNROLL:
         if (agx_nir_has_loop(nir))
            NIR_PASS(progress, nir, nir_opt_loop_unroll);
         break;
      }

      if (progress)
         pending |= wake;
   }
}

/* Native varyings use 32-bit components. Widen narrow integer interfaces
 * before interstage optimization: nir_opt_varyings may retype flat IO as
 * float, after which a numeric half-float conversion loses integer NaN bits.
 * Keep narrowing inside the consumer, where it is ordinary integer ALU.
 */
static bool
hk_widen_integer_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool store;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
      if (b->shader->info.stage == MESA_SHADER_FRAGMENT)
         return false;
      store = true;
      break;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
      if (b->shader->info.stage == MESA_SHADER_VERTEX)
         return false;
      store = false;
      break;
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_per_vertex_output:
      if (b->shader->info.stage == MESA_SHADER_FRAGMENT)
         return false;
      store = false;
      break;
   default:
      return false;
   }

   nir_alu_type type = store ? nir_intrinsic_src_type(intr)
                            : nir_intrinsic_dest_type(intr);
   nir_alu_type base = nir_alu_type_get_base_type(type);
   unsigned bits = store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
   if (bits != 16 || (base != nir_type_int && base != nir_type_uint))
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (store && sem.no_varying)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   if (store) {
      /* XFB observes the original component width independently of the
       * internal varying representation. Retain a separate XFB-only store. */
      if (nir_instr_xfb_write_mask(intr)) {
         nir_intrinsic_instr *xfb = nir_instr_as_intrinsic(
            nir_instr_clone(b->shader, &intr->instr));
         nir_io_semantics xfb_sem = sem;
         xfb_sem.no_varying = true;
         nir_intrinsic_set_io_semantics(xfb, xfb_sem);
         nir_builder_instr_insert(b, &xfb->instr);
         nir_intrinsic_set_io_xfb(intr, (nir_io_xfb){0});
      }
      nir_def *value = nir_convert_to_bit_size(b, intr->src[0].ssa, base, 32);
      nir_src_rewrite(&intr->src[0], value);
      nir_intrinsic_set_src_type(intr, base | 32);
   } else {
      intr->def.bit_size = 32;
      nir_intrinsic_set_dest_type(intr, base | 32);
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *value = nir_u2u16(b, &intr->def);
      nir_def_rewrite_uses_after(&intr->def, value);
   }
   return true;
}

static bool
hk_fs_mesh_builtin_per_primitive(nir_builder *b, nir_intrinsic_instr *intr,
                                 void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_LAYER &&
       sem.location != VARYING_SLOT_VIEWPORT &&
       sem.location != VARYING_SLOT_PRIMITIVE_ID)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *repl = nir_load_per_primitive_input(
      b, intr->def.num_components, intr->def.bit_size, intr->src[0].ssa,
      .base = nir_intrinsic_base(intr),
      .component = nir_intrinsic_component(intr),
      .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = sem);
   nir_def_replace(&intr->def, repl);
   return true;
}

/* M5 task and mesh shaders agree on where the task payload sits at the
 * payload address. A mesh that reads gl_NumWorkGroups takes it from the
 * child grid record the task writes at +0, with the payload from +16
 * (hk_m5_mesh_task_grid()). Any other mesh needs no record, so the pair can
 * drop it and keep the payload at +0, but only when both are compiled here
 * together, linked: the stages of a pipeline, or shader objects created with
 * VK_SHADER_CREATE_LINK_STAGE_BIT_EXT, which must be bound together. A task
 * or mesh shader compiled alone may be drawn with any partner, so it keeps
 * the record layout, as do both stages of every other pairing. Run before
 * hk_m5_mesh_task_grid() and hk_lower_nir(), with the same gl_NumWorkGroups
 * test as the former. */
static bool
hk_m5_no_grid_record(const struct hk_device *dev, uint32_t shader_count,
                     const struct vk_shader_compile_info *infos)
{
   if (!agx_chip_g17_m5(dev->dev.chip) ||
       !hk_m5_task_record(dev->dev.params.features))
      return false;
   const struct vk_shader_compile_info *task = NULL, *mesh = NULL;
   for (uint32_t i = 0; i < shader_count; i++) {
      if (infos[i].stage == MESA_SHADER_TASK)
         task = &infos[i];
      else if (infos[i].stage == MESA_SHADER_MESH)
         mesh = &infos[i];
   }
   return task && mesh &&
          (task->flags & VK_SHADER_CREATE_LINK_STAGE_BIT_EXT) &&
          (mesh->flags & VK_SHADER_CREATE_LINK_STAGE_BIT_EXT) &&
          !hk_nir_reads_intrinsic(mesh->nir, nir_intrinsic_load_num_workgroups);
}

static struct hk_shader *
hk_compile_compute_alt_nir(struct hk_device *dev,
                           const struct vk_shader_compile_info *info,
                           const VkAllocationCallbacks *allocator,
                           enum hk_feature_key features,
                           nir_shader *nir,
                           const struct hk_pack_loop_bound *loop_bound)
{
   struct hk_shader *alternate = calloc(1, sizeof(*alternate));
   if (!alternate) {
      ralloc_free(nir);
      return NULL;
   }
   if (loop_bound)
      alternate->pack_loop_bound = *loop_bound;

   hk_lower_nir(dev, nir, info->robustness, false, info->next_stage_mask,
                info->set_layout_count, info->set_layouts, features);
   const VkResult result =
      hk_compile_nir(dev, allocator, nir, info->flags, info->robustness, NULL,
                     features, alternate, MESA_SHADER_COMPUTE, true, NULL,
                     info->set_layout_count,
                     hk_static_set_mask(info->set_layout_count, info->set_layouts));
   if (result == VK_SUCCESS && alternate->only_linked)
      return alternate;

   hk_shader_destroy(dev, alternate, true);
   free(alternate);
   return NULL;
}

static void
hk_compute_pair_producer_destroy(struct hk_compute_pair_producer *p)
{
   for (uint32_t i = 0; i < p->variant_count; ++i) {
      if (p->variants[i].shader) {
         hk_shader_destroy(p->dev, p->variants[i].shader, true);
         free(p->variants[i].shader);
      }
   }
   for (uint32_t i = 0; i < p->set_layout_count; ++i) {
      if (p->set_layouts[i])
         vk_descriptor_set_layout_unref(&p->dev->vk, p->set_layouts[i]);
   }
   ralloc_free(p->nir);
   simple_mtx_destroy(&p->lock);
   free(p);
}

static struct hk_compute_pair_producer *
hk_compute_pair_producer_alloc(struct hk_device *dev,
                               const struct hk_compute_pair_info *pair)
{
   struct hk_compute_pair_producer *p = calloc(1, sizeof(*p));
   if (!p)
      return NULL;
   pipe_reference_init(&p->ref, 1);
   p->destroy = hk_compute_pair_producer_destroy;
   p->dev = dev;
   simple_mtx_init(&p->lock, mtx_plain);
   p->info = *pair;
   return p;
}

struct hk_compute_pair_producer *
hk_compute_pair_sobel_producer_create(struct hk_device *dev)
{
   const struct hk_compute_pair_info info = {
      .role = HK_COMPUTE_PAIR_SOBEL3X3,
   };
   struct hk_compute_pair_producer *p = hk_compute_pair_producer_alloc(dev, &info);
   if (!p)
      return NULL;

   p->variants[0].shader = calloc(1, sizeof(struct hk_shader));
   if (!p->variants[0].shader) {
      hk_compute_pair_producer_unref(p);
      return NULL;
   }

   p->variant_count = 1;
   return p;
}

struct hk_compute_pair_producer *
hk_compute_pair_producer_create(struct hk_device *dev,
                                const struct vk_shader_compile_info *info,
                                uint32_t features,
                                const struct hk_compute_pair_info *pair,
                                const nir_shader *nir)
{
   if (info->set_layout_count > HK_MAX_SETS)
      return NULL;
   struct hk_compute_pair_producer *p = hk_compute_pair_producer_alloc(dev, pair);
   if (!p)
      return NULL;
   p->nir = nir_shader_clone(NULL, nir);
   if (!p->nir) {
      hk_compute_pair_producer_unref(p);
      return NULL;
   }
   p->flags = info->flags;
   if (info->robustness)
      p->robustness = *info->robustness;
   p->next_stage_mask = info->next_stage_mask;
   p->features = features;
   p->set_layout_count = info->set_layout_count;
   for (uint32_t i = 0; i < info->set_layout_count; ++i) {
      if (info->set_layouts[i])
         p->set_layouts[i] = vk_descriptor_set_layout_ref(info->set_layouts[i]);
   }
   return p;
}

bool
hk_compute_pair_producer_serialize(struct blob *blob,
                                   const struct hk_compute_pair_producer *p)
{
   if (!p->nir || (p->info.role != HK_COMPUTE_PAIR_DEPTHWISE &&
                   p->info.role != HK_COMPUTE_PAIR_GEMM))
      return false;

   blob_write_uint32(blob, p->flags);
   blob_write_bytes(blob, &p->robustness, sizeof(p->robustness));
   blob_write_uint32(blob, p->next_stage_mask);
   blob_write_uint32(blob, p->features);
   blob_write_uint32(blob, p->set_layout_count);
   for (uint32_t i = 0; i < p->set_layout_count; ++i) {
      blob_write_uint8(blob, p->set_layouts[i] != NULL);
      if (p->set_layouts[i] &&
          !hk_descriptor_set_layout_serialize(
             blob, vk_to_hk_descriptor_set_layout(p->set_layouts[i])))
         return false;
   }
   nir_serialize(blob, p->nir, false);
   return !blob->out_of_memory;
}

struct hk_compute_pair_producer *
hk_compute_pair_producer_deserialize(struct hk_device *dev,
                                     struct blob_reader *blob,
                                     const struct hk_compute_pair_info *pair)
{
   if (pair->role != HK_COMPUTE_PAIR_DEPTHWISE &&
       pair->role != HK_COMPUTE_PAIR_GEMM)
      return NULL;

   const VkShaderCreateFlagsEXT flags = blob_read_uint32(blob);
   struct vk_pipeline_robustness_state robustness;
   blob_copy_bytes(blob, &robustness, sizeof(robustness));
   const VkShaderStageFlags next_stage_mask = blob_read_uint32(blob);
   const uint32_t features = blob_read_uint32(blob);
   const uint32_t set_layout_count = blob_read_uint32(blob);
   if (blob->overrun || set_layout_count > HK_MAX_SETS)
      return NULL;

   struct hk_compute_pair_producer *p = hk_compute_pair_producer_alloc(dev, pair);
   if (!p)
      return NULL;
   p->flags = flags;
   p->robustness = robustness;
   p->next_stage_mask = next_stage_mask;
   p->features = features;
   p->set_layout_count = set_layout_count;
   for (uint32_t i = 0; i < set_layout_count; ++i) {
      if (!blob_read_uint8(blob))
         continue;
      struct hk_descriptor_set_layout *layout =
         hk_descriptor_set_layout_deserialize(dev, blob);
      if (!layout) {
         hk_compute_pair_producer_unref(p);
         return NULL;
      }
      p->set_layouts[i] = &layout->vk;
   }

   /* An overrun reads as no layout: refuse before reading NIR from it. */
   if (blob->overrun) {
      hk_compute_pair_producer_unref(p);
      return NULL;
   }
   p->nir = nir_deserialize(NULL, &agx_nir_options, blob);
   if (blob->overrun || !p->nir ||
       p->nir->info.stage != MESA_SHADER_COMPUTE) {
      hk_compute_pair_producer_unref(p);
      return NULL;
   }
   return p;
}

static struct hk_compute_pair_producer *
hk_compute_pair_fadd_producer_create(struct hk_device *dev,
                                     struct hk_shader *fadd_dual,
                                     uint32_t push_bytes)
{
   struct hk_compute_pair_producer *p = calloc(1, sizeof(*p));
   if (!p)
      return NULL;
   pipe_reference_init(&p->ref, 1);
   p->destroy = hk_compute_pair_producer_destroy;
   p->dev = dev;
   simple_mtx_init(&p->lock, mtx_plain);
   p->info.role = HK_COMPUTE_PAIR_FADD;
   p->info.fadd.push_bytes = push_bytes;
   p->variants[0] = (struct hk_compute_pair_variant){
      .shader = fadd_dual,
      .alt_kind = HK_COMPUTE_PAIR_ALT_LINEAR_FADD,
      .dual_write = HK_COMPUTE_PAIR_DUAL_COPY,
   };
   p->variant_count = 1;
   return p;
}

struct hk_shader *
hk_compute_pair_get_or_compile_fused(struct hk_device *dev,
                                     struct hk_compute_pair_producer *prod,
                                     const struct hk_nir_clamp_epilogue *epilogue,
                                     enum hk_compute_pair_alt_kind alt_kind,
                                     enum hk_compute_pair_dual_write dual_write,
                                     const struct hk_nir_fadd_epilogue *fadd_ep,
                                     bool im2col_a,
                                     const struct hk_nir_dw_a_cfg *dw_a,
                                     const struct hk_nir_dw_a_cfg *gemm_dw)
{
   if (!dev || !prod)
      return NULL;
   if (prod->info.role == HK_COMPUTE_PAIR_FADD) {
      if (epilogue || fadd_ep || im2col_a || dw_a || gemm_dw ||
          alt_kind != HK_COMPUTE_PAIR_ALT_LINEAR_FADD ||
          dual_write != HK_COMPUTE_PAIR_DUAL_COPY)
         return NULL;
      return prod->variant_count ? prod->variants[0].shader : NULL;
   }
   if (!prod->nir)
      return NULL;
   if ((im2col_a && dw_a) || (gemm_dw && (im2col_a || dw_a)))
      return NULL;
   if ((dual_write == HK_COMPUTE_PAIR_DUAL_GEMM_DW) != (gemm_dw != NULL))
      return NULL;
   if (!epilogue && dual_write == HK_COMPUTE_PAIR_DUAL_NONE && !im2col_a && !dw_a &&
       !hk_compute_pair_alt_is_gemm_unguarded(alt_kind))
      return NULL;
   if (epilogue && !hk_nir_clamp_epilogue_valid(epilogue))
      return NULL;
   if (dw_a && dw_a->has_epilogue && !hk_nir_clamp_epilogue_valid(&dw_a->epilogue))
      return NULL;
   if (dw_a && dw_a->has_expand && dw_a->has_exp_epilogue &&
       !hk_nir_clamp_epilogue_valid(&dw_a->exp_epilogue))
      return NULL;
   if (gemm_dw && gemm_dw->has_epilogue &&
       !hk_nir_clamp_epilogue_valid(&gemm_dw->epilogue))
      return NULL;
   if (gemm_dw && gemm_dw->has_proj && gemm_dw->has_proj_epilogue &&
       !hk_nir_clamp_epilogue_valid(&gemm_dw->proj_epilogue))
      return NULL;
   if (hk_compute_pair_dual_is_fadd_ep(dual_write) != (fadd_ep != NULL))
      return NULL;
   if (hk_compute_pair_dual_is_fadd(dual_write) &&
       (im2col_a || dw_a || gemm_dw))
      return NULL;
   if (prod->info.role != HK_COMPUTE_PAIR_DEPTHWISE &&
       prod->info.role != HK_COMPUTE_PAIR_GEMM)
      return NULL;
   if (alt_kind == HK_COMPUTE_PAIR_ALT_DEPTHWISE_VEC4 &&
       (prod->info.role != HK_COMPUTE_PAIR_DEPTHWISE ||
        !prod->info.depthwise.vec4_valid))
      return NULL;
   if (hk_compute_pair_alt_is_gemm_cmat(alt_kind) &&
       (prod->info.role != HK_COMPUTE_PAIR_GEMM ||
        !prod->info.gemm.cmat_valid ||
        !agx_chip_cooperative_matrix_supported(dev->dev.chip)))
      return NULL;
   if (im2col_a && !hk_compute_pair_alt_is_gemm_cmat(alt_kind))
      return NULL;
   if ((dw_a || gemm_dw) &&
       !hk_compute_pair_alt_is_gemm_unguarded_for(alt_kind,
                                                  prod->info.gemm.is_guarded))
      return NULL;
   if (dual_write != HK_COMPUTE_PAIR_DUAL_NONE &&
       alt_kind == HK_COMPUTE_PAIR_ALT_NONE)
      return NULL;

   const bool has_ep = epilogue != NULL;
   const bool has_fadd = fadd_ep != NULL;
   const bool has_dw_a = dw_a != NULL;
   const bool has_gemm_dw = gemm_dw != NULL;

   /* Lock-free fast path: prod->variants[] is append-only under prod->lock and
    * published with release semantics on prod->variant_count. */
   const uint32_t fast_count =
      __atomic_load_n(&prod->variant_count, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < fast_count; ++i) {
      const struct hk_compute_pair_variant *v = &prod->variants[i];
      if (v->alt_kind == alt_kind &&
          v->dual_write == dual_write &&
          v->im2col_a == im2col_a &&
          v->has_dw_a == has_dw_a &&
          (!has_dw_a || hk_nir_dw_a_cfg_equal(&v->dw_a, dw_a)) &&
          v->has_gemm_dw == has_gemm_dw &&
          (!has_gemm_dw || hk_nir_dw_a_cfg_equal(&v->gemm_dw, gemm_dw)) &&
          v->has_epilogue == has_ep &&
          (!has_ep || hk_nir_clamp_epilogue_equal(&v->epilogue, epilogue)) &&
          v->has_fadd == has_fadd &&
          (!has_fadd || hk_nir_fadd_epilogue_equal(&v->fadd, fadd_ep))) {
         return v->shader;
      }
   }

   simple_mtx_lock(&prod->lock);
   for (uint32_t i = fast_count; i < prod->variant_count; ++i) {
      const struct hk_compute_pair_variant *v = &prod->variants[i];
      if (v->alt_kind == alt_kind &&
          v->dual_write == dual_write &&
          v->im2col_a == im2col_a &&
          v->has_dw_a == has_dw_a &&
          (!has_dw_a || hk_nir_dw_a_cfg_equal(&v->dw_a, dw_a)) &&
          v->has_gemm_dw == has_gemm_dw &&
          (!has_gemm_dw || hk_nir_dw_a_cfg_equal(&v->gemm_dw, gemm_dw)) &&
          v->has_epilogue == has_ep &&
          (!has_ep || hk_nir_clamp_epilogue_equal(&v->epilogue, epilogue)) &&
          v->has_fadd == has_fadd &&
          (!has_fadd || hk_nir_fadd_epilogue_equal(&v->fadd, fadd_ep))) {
         struct hk_shader *cached = v->shader;
         simple_mtx_unlock(&prod->lock);
         return cached;
      }
   }
   if (prod->variant_count >= HK_COMPUTE_PAIR_MAX_VARIANTS) {
      simple_mtx_unlock(&prod->lock);
      return NULL;
   }

   nir_shader *fused_nir = NULL;
   const enum hk_compute_pair_dual_write base_dual =
      hk_compute_pair_dual_is_fadd(dual_write) ? HK_COMPUTE_PAIR_DUAL_NONE : dual_write;
   struct hk_pack_loop_bound fused_loop_bound = {0};
   if (alt_kind == HK_COMPUTE_PAIR_ALT_DEPTHWISE_VEC4) {
      if (hk_compute_pair_dual_is_fadd(dual_write))
         fused_nir = NULL;
      else
         fused_nir = hk_nir_build_depthwise_vec4(prod->nir, &prod->info.depthwise,
                                                 epilogue, dual_write);
      if (fused_nir)
         hk_nir_bind_depthwise_loop_bounds(fused_nir, &prod->info.depthwise,
                                           &fused_loop_bound);
   } else if (hk_compute_pair_alt_is_gemm_cmat(alt_kind)) {
      struct hk_nir_gemm_output gemm_info = prod->info.gemm;
      if (hk_compute_pair_alt_is_gemm_unguarded(alt_kind))
         gemm_info.is_guarded = false;
      fused_nir = hk_nir_build_gemm_cmat_tiled_with_bound(
         prod->nir, &gemm_info,
         hk_compute_pair_alt_gemm_tile_m(alt_kind),
         hk_compute_pair_alt_gemm_tile_n(alt_kind),
         epilogue, base_dual, fadd_ep, im2col_a, dw_a, gemm_dw,
         &fused_loop_bound);
   } else if (has_ep) {
      const struct hk_nir_clamp_buffer out_buf =
         prod->info.role == HK_COMPUTE_PAIR_DEPTHWISE ? prod->info.depthwise.output
                                                      : prod->info.gemm.output;
      fused_nir = hk_nir_splice_epilogue(prod->nir, out_buf, epilogue);
   }

   if (fused_nir && hk_compute_pair_dual_is_fadd(dual_write)) {
      if (!hk_nir_apply_gemm_fadd(fused_nir, &prod->info.gemm, dual_write)) {
         ralloc_free(fused_nir);
         fused_nir = NULL;
      }
   }

   struct hk_shader *shader = NULL;
   if (fused_nir) {
      struct vk_shader_compile_info synth = {
         .stage = MESA_SHADER_COMPUTE,
         .flags = prod->flags,
         .next_stage_mask = prod->next_stage_mask,
         .set_layout_count = prod->set_layout_count,
         .set_layouts = prod->set_layouts,
         .robustness = &prod->robustness,
      };
      shader = hk_compile_compute_alt_nir(dev, &synth, &dev->vk.alloc,
                                          prod->features, fused_nir,
                                          &fused_loop_bound);
   }

   struct hk_compute_pair_variant var = {
      .has_epilogue = has_ep,
      .has_fadd = has_fadd,
      .im2col_a = im2col_a,
      .has_dw_a = has_dw_a,
      .has_gemm_dw = has_gemm_dw,
      .alt_kind = alt_kind,
      .dual_write = dual_write,
      .shader = shader,
   };
   if (has_ep)
      var.epilogue = *epilogue;
   if (has_fadd)
      var.fadd = *fadd_ep;
   if (has_dw_a)
      var.dw_a = *dw_a;
   if (has_gemm_dw)
      var.gemm_dw = *gemm_dw;
   const uint32_t slot = prod->variant_count;
   prod->variants[slot] = var;
   __atomic_store_n(&prod->variant_count, slot + 1u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&prod->lock);
   return shader;
}

static struct hk_shader *
hk_compile_identity_copy4(struct hk_device *dev,
                          const struct vk_shader_compile_info *info,
                          const VkAllocationCallbacks *allocator,
                          enum hk_feature_key features,
                          struct hk_identity_copy4 *path_out,
                          struct hk_shader **im2col_vec4_out,
                          struct hk_shader **fadd_dual_out)
{
   *im2col_vec4_out = NULL;
   *fadd_dual_out = NULL;
   if ((agx_chip_isa_encoding(dev->dev.chip) != AGX_ISA_ENCODING_AGX2 &&
        !agx_chip_native_or_m5(dev->dev.chip)) ||
       info->stage != MESA_SHADER_COMPUTE || info->nir->info.internal ||
       hk_set_layouts_use_buffers(info->set_layout_count, info->set_layouts) ||
       !hk_nir_copy_identity4_may_match(info->nir))
      return NULL;

   nir_shader *candidate = nir_shader_clone(NULL, info->nir);
   if (!candidate)
      return NULL;

   const nir_opt_access_options access_options = {.is_vulkan = true};
   NIR_PASS(_, candidate, nir_opt_access, &access_options);
   NIR_PASS(_, candidate, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   struct hk_identity_copy4 path = {0};
   nir_shader *copy = hk_nir_copy_identity4(candidate, &path);
   nir_shader *im2col4 = NULL;
   struct hk_pack_loop_bound im2col4_lb = {0};
   nir_shader *fadd_dual_nir = NULL;
   if (copy && path.kind == HK_IDENTITY_COPY4_IM2COL_1X1 && path.im2col_vec4_ok)
      im2col4 = hk_nir_im2col_vec4_with_bound(candidate, &im2col4_lb);
   if (copy && path.kind == HK_IDENTITY_COPY4_LINEAR_FADD &&
       hk_dual_write_push_offset(path.push_bytes) +
          sizeof(struct hk_dual_copy_push) <= HK_MAX_PUSH_SIZE) {
      struct hk_identity_copy4 dual_path = {0};
      fadd_dual_nir = hk_nir_copy_identity4_fadd_dual(candidate, &dual_path);
   }
   ralloc_free(candidate);
   if (!copy) {
      ralloc_free(im2col4);
      ralloc_free(fadd_dual_nir);
      return NULL;
   }

   struct hk_shader *alternate =
      hk_compile_compute_alt_nir(dev, info, allocator, features, copy, NULL);
   if (!alternate) {
      ralloc_free(im2col4);
      ralloc_free(fadd_dual_nir);
      return NULL;
   }

   if (im2col4)
      *im2col_vec4_out =
         hk_compile_compute_alt_nir(dev, info, allocator, features, im2col4, &im2col4_lb);
   if (fadd_dual_nir)
      *fadd_dual_out =
         hk_compile_compute_alt_nir(dev, info, allocator, features, fadd_dual_nir, NULL);

   *path_out = path;
   return alternate;
}

static struct hk_shader *
hk_compile_tensor_op(struct hk_device *dev,
                     const struct vk_shader_compile_info *info,
                     const VkAllocationCallbacks *allocator,
                     enum hk_feature_key features,
                     struct hk_tensor_op_info *info_out,
                     struct hk_shader **secondary_out)
{
   *secondary_out = NULL;
   if ((agx_chip_isa_encoding(dev->dev.chip) != AGX_ISA_ENCODING_AGX2 &&
        !agx_chip_native_or_m5(dev->dev.chip)) ||
       info->stage != MESA_SHADER_COMPUTE || info->nir->info.internal ||
       hk_set_layouts_use_buffers(info->set_layout_count, info->set_layouts) ||
       !hk_nir_tensor_op_may_match(info->nir))
      return NULL;

   nir_shader *candidate = nir_shader_clone(NULL, info->nir);
   if (!candidate)
      return NULL;

   const nir_opt_access_options access_options = {.is_vulkan = true};
   NIR_PASS(_, candidate, nir_opt_access, &access_options);
   NIR_PASS(_, candidate, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   struct hk_tensor_op_info op_info = {0};
   nir_shader *primary_nir = NULL, *secondary_nir = NULL;
   const bool matched = hk_nir_match_and_build_tensor_op(
      candidate, &op_info, &primary_nir, &secondary_nir);
   ralloc_free(candidate);
   if (!matched || !primary_nir) {
      ralloc_free(primary_nir);
      ralloc_free(secondary_nir);
      return NULL;
   }

   struct hk_shader *primary =
      hk_compile_compute_alt_nir(dev, info, allocator, features, primary_nir, NULL);
   if (!primary) {
      ralloc_free(secondary_nir);
      return NULL;
   }

   if (secondary_nir) {
      struct hk_shader *secondary =
         hk_compile_compute_alt_nir(dev, info, allocator, features, secondary_nir, NULL);
      if (!secondary) {
         hk_shader_destroy(dev, primary, true);
         free(primary);
         return NULL;
      }
      *secondary_out = secondary;
   }

   *info_out = op_info;
   return primary;
}

static VkResult
hk_compile_shaders(struct vk_device *vk_dev, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   struct hk_compute_pair_info compute_pair_info = {0};
   bool has_compute_pair = false;
   struct hk_compute_pair_producer *compute_pair_producer = NULL;
   nir_shader *depthwise_vec4_nir = NULL;
   nir_shader *gemm_cmat16_nir = NULL;
   nir_shader *gemm_cmat32_nir = NULL;
   nir_shader *gemm_cmat64_nir = NULL;
   struct hk_pack_loop_bound depthwise_vec4_lb = {0};
   struct hk_pack_loop_bound gemm_cmat16_lb = {0};
   struct hk_pack_loop_bound gemm_cmat32_lb = {0};
   struct hk_pack_loop_bound gemm_cmat64_lb = {0};
   struct hk_shader *identity_copy4 = NULL;
   struct hk_shader *im2col_vec4 = NULL;
   struct hk_shader *fadd_dual = NULL;
   struct hk_identity_copy4 identity_copy4_info = {0};
   struct hk_shader *tensor_op_primary = NULL;
   struct hk_shader *tensor_op_secondary = NULL;
   struct hk_tensor_op_info tensor_op_info = {0};
   nir_shader *shaders[shader_count];
   nir_shader *lr_nirs[shader_count];
   struct hk_local_read_info lr_infos[shader_count];
   bool has_ias[shader_count];
   int vs_covers[shader_count];
   struct hk_byte_stencil_candidate bs_cands[shader_count];
   struct hk_2d_stencil_candidate s2d_cands[shader_count];
   struct hk_compute_opt_candidate co_cands[shader_count];
   memset(bs_cands, 0, sizeof(bs_cands));
   memset(s2d_cands, 0, sizeof(s2d_cands));
   memset(co_cands, 0, sizeof(co_cands));
   memset(lr_nirs, 0, sizeof(lr_nirs));
   memset(lr_infos, 0, sizeof(lr_infos));
   memset(has_ias, 0, sizeof(has_ias));
   struct hk_pack_loop_bound pack_loop_bounds[shader_count];
   memset(pack_loop_bounds, 0, sizeof(pack_loop_bounds));
   bool deferred_min_lod[shader_count];
   bool min_lod_lowered[shader_count];
   bool deferred_sparse_bda[shader_count];
   bool sparse_bda_lowered[shader_count];
   memset(deferred_min_lod, 0, sizeof(deferred_min_lod));
   memset(min_lod_lowered, 0, sizeof(min_lod_lowered));
   memset(deferred_sparse_bda, 0, sizeof(deferred_sparse_bda));
   memset(sparse_bda_lowered, 0, sizeof(sparse_bda_lowered));
   for (uint32_t i = 0; i < shader_count; i++)
      vs_covers[i] = -1;
   bool has_mesh = false;
   bool any_lr = false;
   const bool m5_no_grid_record =
      hk_m5_no_grid_record(dev, shader_count, infos);

   for (uint32_t i = 0; i < shader_count; i++) {
      if (hk_nir_layout_has_descriptors(infos[i].nir, infos[i].set_layout_count,
                                        infos[i].set_layouts))
         continue;

      const mesa_shader_stage stage = infos[i].nir->info.stage;
      for (uint32_t j = 0; j < shader_count; j++)
         ralloc_free(infos[j].nir);
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
      return vk_errorf(dev, VK_ERROR_UNKNOWN,
                       "%s shader uses a descriptor missing from its pipeline "
                       "layout", mesa_shader_stage_name(stage));
   }

   /* Lower shaders, notably lowering I/O. This is a prerequisite for
    * intershader optimization.
    */
   for (uint32_t i = 0; i < shader_count; i++) {
      const struct vk_shader_compile_info *info = &infos[i];
      /* TODO: Multiview with ESO */
      const bool is_multiview = state && state->mv->view_mask != 0;
      enum hk_feature_key hk_features = hk_make_feature_key(features);
      nir_shader *nir = info->nir;

      if (nir->info.stage == MESA_SHADER_MESH)
         has_mesh = true;

      if (nir->info.stage == MESA_SHADER_FRAGMENT && has_mesh) {
         nir_foreach_shader_in_variable(var, nir) {
            if (var->data.location == VARYING_SLOT_PRIMITIVE_ID ||
                var->data.location == VARYING_SLOT_VIEWPORT ||
                var->data.location == VARYING_SLOT_LAYER)
               var->data.per_primitive = true;
         }
      }

      vs_covers[i] = agx_chip_native_or_m5(dev->dev.chip) &&
                     nir->info.stage == MESA_SHADER_VERTEX &&
                     hk_vs_covers_clip_square(nir);
      if (!hk_mesh_task_grid(dev, nir, info->flags)) {
         for (uint32_t j = 0; j < shader_count; j++) {
            ralloc_free(lr_nirs[j]);
            ralloc_free(infos[j].nir);
            ralloc_free(bs_cands[j].tiled_nir);
            ralloc_free(s2d_cands[j].tiled_nir);
            ralloc_free(co_cands[j].opt_nir);
         }
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                          "mesh gl_NumWorkGroups under a task stage needs the task record");
      }
      /* Matrices of flexible dimensions are 16x16 or 8x8 pieces by now. What
       * is left must be a size and an operation the lowering takes. */
      if (agx_chip_g17_m5(dev->dev.chip) &&
          nir->info.stage == MESA_SHADER_COMPUTE &&
          !agx_nir_cmat_supported(nir)) {
         for (uint32_t j = 0; j < shader_count; j++) {
            ralloc_free(lr_nirs[j]);
            ralloc_free(infos[j].nir);
            ralloc_free(bs_cands[j].tiled_nir);
            ralloc_free(s2d_cands[j].tiled_nir);
            ralloc_free(co_cands[j].opt_nir);
         }
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                          "cooperative matrix size or operation not supported");
      }
      if (nir->info.stage == MESA_SHADER_COMPUTE) {
         if (!hk_maybe_build_byte_stencil(dev, nir, info, &bs_cands[i]) &&
             !hk_maybe_build_2d_stencil(dev, nir, info, &s2d_cands[i]))
            hk_maybe_build_compute_opt(dev, nir, info, &co_cands[i]);
      }
      const bool want_lazy_min_lod =
         hk_lazy_min_lod_enabled(dev, nir, hk_features, info->set_layout_count,
                                 info->set_layouts) &&
         hk_nir_needs_image_view_min_lod(nir);
      if (want_lazy_min_lod) {
         if (p_atomic_read(&hk_device_physical(dev)->min_lod_emulation))
            min_lod_lowered[i] = true;
         else
            deferred_min_lod[i] = true;
      }
      const bool want_lazy_sparse_bda =
         hk_lazy_sparse_bda_enabled(dev, nir) &&
         hk_nir_has_sparse_buffer_ops(dev, nir);
      if (want_lazy_sparse_bda) {
         if (hk_sparse_bda_guarded(dev))
            sparse_bda_lowered[i] = true;
         else
            deferred_sparse_bda[i] = true;
      }
      if (nir->info.stage == MESA_SHADER_FRAGMENT) {
         const bool lr_ok =
            hk_nir_scan_input_attachments(nir, &lr_infos[i], &has_ias[i]);
         if (lr_ok && hk_local_read_tilebuffer(dev->dev.chip) &&
             !is_multiview && !has_mesh && !nir->info.internal) {
            lr_nirs[i] = nir_shader_clone(NULL, nir);
            if (lr_nirs[i]) {
               hk_nir_lower_input_attachments_to_outputs(lr_nirs[i]);
               hk_lower_nir_ex(dev, lr_nirs[i], info->robustness, is_multiview,
                               info->next_stage_mask, info->set_layout_count,
                               info->set_layouts, hk_features,
                               deferred_min_lod[i], deferred_sparse_bda[i],
                               NULL);
               if (deferred_sparse_bda[i])
                  hk_lower_nir_post_sparse(dev, lr_nirs[i], info->robustness,
                                           false);
               if (deferred_min_lod[i] || deferred_sparse_bda[i])
                  hk_lower_nir_post_tex(dev, lr_nirs[i], info->robustness,
                                        false, !deferred_sparse_bda[i], false);
               NIR_PASS(_, lr_nirs[i], hk_nir_widen_16bit_varyings,
                        HK_NIR_WIDEN_16BIT_INPUTS);
               NIR_PASS(_, lr_nirs[i], nir_shader_intrinsics_pass,
                        hk_widen_integer_io, nir_metadata_control_flow, NULL);
               any_lr = true;
            }
         }
      }

      if (shader_count == 1)
         identity_copy4 = hk_compile_identity_copy4(dev, info, pAllocator,
                                                    hk_features, &identity_copy4_info,
                                                    &im2col_vec4, &fadd_dual);

      if (shader_count == 1 && !identity_copy4)
         tensor_op_primary = hk_compile_tensor_op(dev, info, pAllocator,
                                                  hk_features, &tensor_op_info,
                                                  &tensor_op_secondary);

      if (shader_count == 1 && info->stage == MESA_SHADER_COMPUTE &&
          !nir->info.internal &&
          (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2 ||
           agx_chip_native_or_m5(dev->dev.chip))) {
         /* The queue fuses pairs wherever it can launch the fused shader
          * (hk_emit_fused_compute_dispatch()), AGX2 included. */
         const bool pair_chip = hk_compute_pair_fusion_chip(dev->dev.chip);
         const struct spirv_to_nir_options spirv = hk_get_spirv_options(
            &hk_device_physical(dev)->vk, info->stage, info->robustness);
         struct hk_compute_pair_info pair = {
            .version = HK_COMPUTE_PAIR_INFO_VERSION,
         };
         if ((nir->info.num_ssbos == 3 || nir->info.num_ssbos == 4) &&
             hk_nir_match_depthwise_output(nir, spirv.ssbo_addr_format,
                                           &pair.depthwise))
            pair.role = HK_COMPUTE_PAIR_DEPTHWISE;
         else if (pair_chip &&
                  (nir->info.num_ssbos == 3 || nir->info.num_ssbos == 4) &&
                  hk_nir_match_gemm_output(nir, spirv.ssbo_addr_format,
                                           &pair.gemm))
            pair.role = HK_COMPUTE_PAIR_GEMM;
         else if (pair_chip &&
                  hk_nir_match_pointwise_clamp(nir, &pair.clamp))
            pair.role = HK_COMPUTE_PAIR_CLAMP;

         if (pair.role) {
            compute_pair_info = pair;
            has_compute_pair = true;
            if ((pair.role == HK_COMPUTE_PAIR_DEPTHWISE ||
                 pair.role == HK_COMPUTE_PAIR_GEMM) &&
                !hk_set_layouts_use_buffers(info->set_layout_count,
                                            info->set_layouts)) {
               if (pair_chip)
                  compute_pair_producer = hk_compute_pair_producer_create(
                     dev, info, hk_features, &pair, nir);
               if (pair.role == HK_COMPUTE_PAIR_DEPTHWISE &&
                   pair.depthwise.vec4_valid) {
                  depthwise_vec4_nir =
                     hk_nir_build_depthwise_vec4(nir, &pair.depthwise, NULL, HK_COMPUTE_PAIR_DUAL_NONE);
                  if (depthwise_vec4_nir)
                     hk_nir_bind_depthwise_loop_bounds(depthwise_vec4_nir,
                                                       &pair.depthwise,
                                                       &depthwise_vec4_lb);
               } else if (pair.role == HK_COMPUTE_PAIR_GEMM &&
                          pair.gemm.cmat_valid &&
                          agx_chip_cooperative_matrix_supported(dev->dev.chip)) {
                  /* Standalone cmat alternates (hk_select_gemm_cmat()), on
                   * AGX2 too: their only matrix op is the 8x8 f32
                   * cmat_muladd_agx, which AGX2 emits. */
                  gemm_cmat16_nir = hk_nir_build_gemm_cmat_with_bound(
                     nir, &pair.gemm, 16, NULL, HK_COMPUTE_PAIR_DUAL_NONE,
                     NULL, false, NULL, NULL, &gemm_cmat16_lb);
                  gemm_cmat32_nir = hk_nir_build_gemm_cmat_with_bound(
                     nir, &pair.gemm, 32, NULL, HK_COMPUTE_PAIR_DUAL_NONE,
                     NULL, false, NULL, NULL, &gemm_cmat32_lb);
                  gemm_cmat64_nir = hk_nir_build_gemm_cmat_with_bound(
                     nir, &pair.gemm, 64, NULL, HK_COMPUTE_PAIR_DUAL_NONE,
                     NULL, false, NULL, NULL, &gemm_cmat64_lb);
               }
            }
         }
      }

      hk_lower_nir_ex(dev, nir, info->robustness, is_multiview,
                      info->next_stage_mask, info->set_layout_count,
                      info->set_layouts, hk_features, deferred_min_lod[i],
                      deferred_sparse_bda[i], &pack_loop_bounds[i]);
      if (nir->info.stage == MESA_SHADER_FRAGMENT && has_mesh)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  hk_fs_mesh_builtin_per_primitive, nir_metadata_control_flow,
                  NULL);

      if (!agx_chip_hal300_path(dev->dev.chip) ||
          agx_chip_g17_m5(dev->dev.chip)) {
         enum hk_nir_widen_16bit_varyings_mode mode = 0;

         if (nir->info.stage == MESA_SHADER_FRAGMENT) {
            mode = HK_NIR_WIDEN_16BIT_INPUTS;
         } else if (nir->info.stage == MESA_SHADER_MESH) {
            /* Native mesh output reaches the same 32-bit UVS words and
             * fragment interpolation as a vertex stage. */
            mode = HK_NIR_WIDEN_16BIT_OUTPUTS;
         } else if (nir->info.stage == MESA_SHADER_VERTEX ||
                    nir->info.stage == MESA_SHADER_TESS_EVAL ||
                    nir->info.stage == MESA_SHADER_GEOMETRY) {
            const VkShaderStageFlags poly_stages =
               VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
               VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
               VK_SHADER_STAGE_GEOMETRY_BIT;

            /* Poly interfaces are raw words in memory. Only the final
             * pre-raster interface needs numeric widening for G17P's 32-bit
             * UVS/interpolation path. */
            if (!(info->next_stage_mask & poly_stages))
               mode = HK_NIR_WIDEN_16BIT_OUTPUTS;
         }

         if (mode)
            NIR_PASS(_, nir, hk_nir_widen_16bit_varyings, mode);
      }

      if (nir->xfb_info) {
         /* Fold constant offset srcs for IO. */
         NIR_PASS(_, nir, nir_opt_constant_folding);

         nir_io_add_intrinsic_xfb_info(nir);
      }

      if (!agx_chip_hal300_path(dev->dev.chip) ||
          agx_chip_g17_m5(dev->dev.chip))
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_widen_integer_io,
                  nir_metadata_control_flow, NULL);

      shaders[i] = nir;
   }

   /* A complete raster pipeline without a fragment shader cannot consume
    * user varyings.  Remove them before AGX assigns the unlinked UVS layout,
    * while preserving fixed-function outputs such as position and any XFB
    * writes.  Besides avoiding pointless vertex work, this keeps AGX3
    * backends on their native immediate-index UVSW form; the dynamic UVS
    * index is only needed when a later fragment shader may still choose the
    * interpolation-class ordering.
    *
    * Do not apply this to pipeline libraries: their pre-raster shader can be
    * linked with a fragment library later. */
   if (agx_chip_native_or_m5(dev->dev.chip) && shader_count > 0 &&
       hk_pipeline_has_no_fragment_shader(state)) {
      nir_shader *last = shaders[shader_count - 1];
      if (last->info.stage <= MESA_SHADER_GEOMETRY)
         NIR_PASS(_, last, nir_remove_outputs, MESA_SHADER_FRAGMENT,
                  BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32), 0);
   }

   /* The same holds for an M5 mesh shader, and there it also decides the
    * output form: agx_nir_lower_m5_mesh gives every primitive private
    * vertices when a per-primitive user word is written
    * (agx_m5_mesh_unwelds), and once corners * max_primitives exceeds the
    * 256 vertices its 8-bit index bytes can name it carries the words on
    * provoking vertices instead (mesh_layout_provoking), with a serial pass
    * per workgroup. A fragmentless triangle mesh declaring max_primitives=256
    * with a per-primitive colour (dEQP-VK.mesh_shader.ext.smoke.monolithic.
    * mesh_shader_triangle_rasterization_disabled) needs neither for a word
    * nothing reads. Layer, viewport, primitive ID, clip and cull
    * words stay: they are not in VAR0..VAR31. A shader that reads its
    * outputs back is left alone (the lowering refuses those regardless). */
   if (agx_chip_g17_m5(dev->dev.chip) && shader_count > 0 &&
       hk_pipeline_has_no_fragment_shader(state)) {
      nir_shader *last = shaders[shader_count - 1];
      if (last->info.stage == MESA_SHADER_MESH) {
         nir_shader_gather_info(last, nir_shader_get_entrypoint(last));
         if (!last->info.outputs_read)
            NIR_PASS(_, last, nir_remove_outputs, MESA_SHADER_FRAGMENT,
                     BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32), 0);
      }
   }

   if (has_mesh && any_lr) {
      for (uint32_t i = 0; i < shader_count; i++) {
         ralloc_free(lr_nirs[i]);
         lr_nirs[i] = NULL;
      }
      any_lr = false;
   }

   struct hk_fs_key color_key;
   hk_populate_fs_key(&color_key, state, dev->dev.chip);
   for (uint32_t i = 0; i < shader_count; i++) {
      if (shaders[i]->info.stage == MESA_SHADER_FRAGMENT) {
         hk_prune_unused_fragment_colors(shaders[i], &color_key);
         if (lr_nirs[i])
            hk_prune_unused_fragment_colors(lr_nirs[i], &color_key);
      }
   }

   if (!any_lr)
      nir_opt_varyings_bulk(shaders, shader_count, true, UINT32_MAX, UINT32_MAX,
                            nir_opts, NULL);

   /* A fragment shader compiled together with its mesh shader reads the
    * per-primitive records with that mesh shader's record layout. */
   if (agx_chip_gen1_mesh(dev->dev.chip) && has_mesh) {
      nir_shader *mesh_nir = NULL, *fs_nir = NULL;
      for (uint32_t i = 0; i < shader_count; i++) {
         if (shaders[i]->info.stage == MESA_SHADER_MESH)
            mesh_nir = shaders[i];
         else if (shaders[i]->info.stage == MESA_SHADER_FRAGMENT)
            fs_nir = shaders[i];
      }
      struct agx_m5_mesh_varyings mesh_varyings;
      if (mesh_nir && fs_nir &&
          agx_gen1_mesh_gather_varyings(mesh_nir, &mesh_varyings))
         agx_nir_lower_gen1_mesh_fragment_layout(fs_nir, &mesh_varyings);
   }

   /* Only a complete pipeline known to have no fragment shader can fix an
    * empty interpolation contract. A pre-raster library or shader object
    * must retain draw-time UVS indices for its eventual fragment consumer. */
   if (agx_chip_native_or_m5(dev->dev.chip) && shader_count > 0 &&
       hk_pipeline_has_no_fragment_shader(state)) {
      nir_shader *last = shaders[shader_count - 1];
      if (last->info.stage <= MESA_SHADER_GEOMETRY) {
         last->info.known_interpolation_qualifiers = true;
         last->info.linear_varyings = 0;
         last->info.perspective_varyings = 0;
      }
   }

   /* A vertex shader compiled together with its fragment shader writes no
    * default layer when that fragment shader never reads gl_Layer: nothing
    * else consumes the output, and its UVS words would be stored for every
    * vertex. A complete pipeline without a fragment shader is the same case:
    * it draws with the empty null_fs (hk_cmd_bind_graphics_shader()). A
    * vertex shader compiled alone keeps it for whichever fragment shader it
    * meets. */
   bool fs_reads_layer = !hk_pipeline_has_no_fragment_shader(state);
   bool has_fragment = false;
   for (uint32_t i = 0; i < shader_count; i++) {
      if (shaders[i]->info.stage == MESA_SHADER_FRAGMENT) {
         has_fragment = true;
         nir_shader_gather_info(shaders[i],
                                nir_shader_get_entrypoint(shaders[i]));
         fs_reads_layer =
            (shaders[i]->info.inputs_read & VARYING_BIT_LAYER) ||
            BITSET_TEST(shaders[i]->info.system_values_read,
                        SYSTEM_VALUE_LAYER_ID);
      }
   }

   /* An M5 mesh shader compiled without a fragment shader, alone or with
    * its task shader, writes a zero layer when it writes none
    * (hk_m5_mesh_default_layer()): a pre-rasterization library or an
    * unlinked shader object may meet a fragment shader that reads gl_Layer.
    * A complete pipeline without a fragment shader cannot. */
   const bool mesh_default_layer =
      agx_chip_g17_m5(dev->dev.chip) && !has_fragment &&
      !hk_pipeline_has_no_fragment_shader(state);

   for (uint32_t i = 0; i < shader_count; i++) {
      const bool no_default_layer =
         !fs_reads_layer && infos[i].stage == MESA_SHADER_VERTEX &&
         infos[i].next_stage_mask == VK_SHADER_STAGE_FRAGMENT_BIT;
      const bool no_grid_record =
         m5_no_grid_record && (infos[i].stage == MESA_SHADER_TASK ||
                               infos[i].stage == MESA_SHADER_MESH);
      VkResult result =
         hk_compile_shader_impl(dev, &infos[i], state, features, pAllocator,
                                NULL, NULL, no_default_layer,
                                mesh_default_layer &&
                                   infos[i].stage == MESA_SHADER_MESH,
                                vs_covers[i], no_grid_record, false,
                                bs_cands[i].tiled_nir ? &bs_cands[i] : NULL,
                                s2d_cands[i].tiled_nir ? &s2d_cands[i] : NULL,
                                co_cands[i].opt_nir ? &co_cands[i] : NULL,
                                lr_nirs[i], &lr_infos[i], has_ias[i],
                                deferred_min_lod[i], min_lod_lowered[i],
                                deferred_sparse_bda[i], sparse_bda_lowered[i],
                                HK_TWIN_BORDER, false, &pack_loop_bounds[i],
                                (struct hk_api_shader **)&shaders_out[i]);
      if (bs_cands[i].tiled_nir) {
         ralloc_free(bs_cands[i].tiled_nir);
         bs_cands[i].tiled_nir = NULL;
      }
      if (s2d_cands[i].tiled_nir) {
         ralloc_free(s2d_cands[i].tiled_nir);
         s2d_cands[i].tiled_nir = NULL;
      }
      if (co_cands[i].opt_nir) {
         ralloc_free(co_cands[i].opt_nir);
         co_cands[i].opt_nir = NULL;
      }
      lr_nirs[i] = NULL;
      if (result != VK_SUCCESS) {
         hk_compute_pair_producer_unref(compute_pair_producer);
         ralloc_free(depthwise_vec4_nir);
         ralloc_free(gemm_cmat16_nir);
         ralloc_free(gemm_cmat32_nir);
         ralloc_free(gemm_cmat64_nir);
         if (identity_copy4) {
            hk_shader_destroy(dev, identity_copy4, true);
            free(identity_copy4);
         }
         if (im2col_vec4) {
            hk_shader_destroy(dev, im2col_vec4, true);
            free(im2col_vec4);
         }
         if (fadd_dual) {
            hk_shader_destroy(dev, fadd_dual, true);
            free(fadd_dual);
         }
         if (tensor_op_primary) {
            hk_shader_destroy(dev, tensor_op_primary, true);
            free(tensor_op_primary);
         }
         if (tensor_op_secondary) {
            hk_shader_destroy(dev, tensor_op_secondary, true);
            free(tensor_op_secondary);
         }
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < i; j++)
            hk_api_shader_destroy(&dev->vk, shaders_out[j], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = i + 1; j < shader_count; j++) {
            ralloc_free(lr_nirs[j]);
            ralloc_free(infos[j].nir);
            ralloc_free(bs_cands[j].tiled_nir);
            ralloc_free(s2d_cands[j].tiled_nir);
            ralloc_free(co_cands[j].opt_nir);
         }

         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         return result;
      }
   }

   if (identity_copy4) {
      struct hk_api_shader *obj =
         container_of(shaders_out[0], struct hk_api_shader, vk);
      obj->identity_copy4 = identity_copy4;
      obj->identity_copy4_info = identity_copy4_info;
      obj->im2col_vec4 = im2col_vec4;
      if (fadd_dual && !has_compute_pair) {
         obj->compute_pair_producer = hk_compute_pair_fadd_producer_create(
            dev, fadd_dual, identity_copy4_info.push_bytes);
         if (!obj->compute_pair_producer) {
            hk_shader_destroy(dev, fadd_dual, true);
            free(fadd_dual);
         }
         fadd_dual = NULL;
      }
   }
   if (fadd_dual) {
      hk_shader_destroy(dev, fadd_dual, true);
      free(fadd_dual);
   }

   if (tensor_op_primary) {
      if (!identity_copy4 && !has_compute_pair) {
         struct hk_api_shader *obj =
            container_of(shaders_out[0], struct hk_api_shader, vk);
         obj->tensor_op_primary = tensor_op_primary;
         obj->tensor_op_secondary = tensor_op_secondary;
         obj->tensor_op_info = tensor_op_info;
      } else {
         hk_shader_destroy(dev, tensor_op_primary, true);
         free(tensor_op_primary);
         if (tensor_op_secondary) {
            hk_shader_destroy(dev, tensor_op_secondary, true);
            free(tensor_op_secondary);
         }
      }
   }

   if (has_compute_pair) {
      const struct vk_shader_compile_info *info = &infos[0];
      struct hk_api_shader *obj =
         container_of(shaders_out[0], struct hk_api_shader, vk);
      obj->compute_pair =
         ralloc_memdup(NULL, &compute_pair_info, sizeof(compute_pair_info));
      if (obj->compute_pair) {
         obj->compute_pair_producer = compute_pair_producer;
         const enum hk_feature_key hk_features = hk_make_feature_key(features);
         if (depthwise_vec4_nir) {
            obj->depthwise_vec4 = hk_compile_compute_alt_nir(
               dev, info, pAllocator, hk_features, depthwise_vec4_nir,
               &depthwise_vec4_lb);
         }
         if (gemm_cmat16_nir) {
            obj->gemm_cmat16 = hk_compile_compute_alt_nir(
               dev, info, pAllocator, hk_features, gemm_cmat16_nir,
               &gemm_cmat16_lb);
         }
         if (gemm_cmat32_nir) {
            obj->gemm_cmat32 = hk_compile_compute_alt_nir(
               dev, info, pAllocator, hk_features, gemm_cmat32_nir,
               &gemm_cmat32_lb);
         }
         if (gemm_cmat64_nir) {
            obj->gemm_cmat64 = hk_compile_compute_alt_nir(
               dev, info, pAllocator, hk_features, gemm_cmat64_nir,
               &gemm_cmat64_lb);
         }
      } else {
         hk_compute_pair_producer_unref(compute_pair_producer);
         ralloc_free(depthwise_vec4_nir);
         ralloc_free(gemm_cmat16_nir);
         ralloc_free(gemm_cmat32_nir);
         ralloc_free(gemm_cmat64_nir);
      }
   }

   /* G17P and M5 link a fragment shader with its epilog into one program, a
    * full compile, and a vertex prolog is compiled on its first use. Do both
    * now rather than at the first draw on the recording thread: for the state
    * a complete pipeline fixes, or for the most common state when compiling
    * shader objects. */
   if (agx_chip_native_or_m5(dev->dev.chip)) {
      struct hk_api_shader *api[MESA_SHADER_MESH + 1] = {NULL};
      for (uint32_t i = 0; i < shader_count; i++) {
         if (infos[i].stage <= MESA_SHADER_MESH)
            api[infos[i].stage] =
               container_of(shaders_out[i], struct hk_api_shader, vk);
      }

      struct hk_api_shader *vs = api[MESA_SHADER_VERTEX];
      struct hk_api_shader *tes = api[MESA_SHADER_TESS_EVAL];
      struct hk_api_shader *gs = api[MESA_SHADER_GEOMETRY];
      struct hk_api_shader *fs = api[MESA_SHADER_FRAGMENT];

      /* A pipeline runs the vertex shader as its hardware program unless
       * tessellation or geometry follow; a shader object may be drawn
       * either way. */
      if (vs) {
         const bool pre_raster_after_vs = tes || gs;
         hk_prelink_vertex(dev, vs, fs, state, !state || !pre_raster_after_vs,
                           !state || pre_raster_after_vs);
      }

      if (fs && !state) {
         hk_prelink_object_fragment(dev, fs);
      } else if (fs && state) {
         const struct hk_shader *hw_vs = NULL;
         if (vs && !api[MESA_SHADER_TASK] && !api[MESA_SHADER_MESH]) {
            hw_vs = gs    ? &gs->variants[HK_GS_VARIANT_RAST]
                    : tes ? &tes->variants[HK_VS_VARIANT_HW]
                          : &vs->variants[HK_VS_VARIANT_HW];
         }
         hk_prelink_pipeline_fragment(dev, hw_vs, fs, state);
      }
      if (fs) {
         for (unsigned v = 0; v < hk_api_num_variants(fs); ++v) {
            if (fs->variants[v].g17p_mono_postopt_nir) {
               ralloc_free(fs->variants[v].g17p_mono_postopt_nir);
               fs->variants[v].g17p_mono_postopt_nir = NULL;
            }
         }
      }
   }

   return VK_SUCCESS;
}

/* Per-variant marker in a serialized hk_api_shader (shader binary version
 * 25).  ABSENT replaces the size-based guess binary version 24 used, which
 * mistook a compiled zero-byte fragment main for a never-compiled variant. */
enum hk_serialized_variant {
   HK_SERIALIZED_COMPILED = 0,
   HK_SERIALIZED_ABSENT = 2,
};

/* Compute shaders on the chips that compile compute alternates carry the
 * bound their loops were proven to (hk_compile_compute_alt_nir()). */
static bool
hk_shader_has_pack_loop_bound(enum agx_chip chip, mesa_shader_stage stage)
{
   return stage == MESA_SHADER_COMPUTE && agx_chip_native_or_m5(chip);
}

static void
hk_pack_loop_ops_serialize(struct blob *blob,
                           const struct hk_pack_loop_op *ops, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      blob_write_uint8(blob, ops[i].kind);
      blob_write_uint8(blob, ops[i].lhs);
      blob_write_uint8(blob, ops[i].rhs);
      blob_write_uint32(blob, ops[i].imm);
   }
}

static void
hk_pack_loop_ops_deserialize(struct blob_reader *blob,
                             struct hk_pack_loop_op *ops, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      ops[i].kind = blob_read_uint8(blob);
      ops[i].lhs = blob_read_uint8(blob);
      ops[i].rhs = blob_read_uint8(blob);
      ops[i].imm = blob_read_uint32(blob);
   }
}

static void
hk_pack_loop_bound_serialize(struct blob *blob,
                             const struct hk_pack_loop_bound *lb)
{
   blob_write_uint8(blob, lb->valid);
   blob_write_uint8(blob, lb->count);
   hk_pack_loop_ops_serialize(blob, lb->ops, lb->count);
   blob_write_uint8(blob, lb->work_valid);
   blob_write_uint8(blob, lb->work_count);
   blob_write_uint32(blob, lb->static_nir_ops);
   hk_pack_loop_ops_serialize(blob, lb->work_ops, lb->work_count);
}

static bool
hk_pack_loop_bound_deserialize(struct blob_reader *blob,
                               struct hk_pack_loop_bound *lb)
{
   memset(lb, 0, sizeof(*lb));
   const uint8_t valid = blob_read_uint8(blob);
   const uint8_t count = blob_read_uint8(blob);
   if (blob->overrun || valid > 1 || count > HK_PACK_LOOP_MAX_OPS)
      return false;
   lb->valid = valid;
   lb->count = count;
   hk_pack_loop_ops_deserialize(blob, lb->ops, count);

   const uint8_t work_valid = blob_read_uint8(blob);
   const uint8_t work_count = blob_read_uint8(blob);
   const uint32_t static_nir_ops = blob_read_uint32(blob);
   if (blob->overrun || work_valid > 1 ||
       work_count > HK_PACK_LOOP_WORK_MAX_OPS)
      return false;
   lb->work_valid = work_valid;
   lb->work_count = work_count;
   lb->static_nir_ops = static_nir_ops;
   hk_pack_loop_ops_deserialize(blob, lb->work_ops, work_count);
   return !blob->overrun;
}

/* A binary's digest is not keyed, so its root prefix is untrusted. Accept
 * only a size the compile path can produce (hk_shader_root_descriptor_size())
 * for the shader's stage and layout: zero (not trimmed, so the whole table is
 * uploaded) or at most the whole table, in 16-byte steps, and holding the
 * stage's floor -- the set pointers the root uniform range loads -- and every
 * root-relative uniform DMA span the launch loads. */
static bool
hk_deserialized_root_valid(const struct hk_shader_info *info,
                           const struct agx_shader_info *b_info,
                           uint32_t root_descriptor_size)
{
   const uint32_t full = sizeof(struct hk_root_descriptor_table);
   if (info->set_count > HK_MAX_SETS ||
       b_info->agx3_uniform_dma_count > AGX3_UNIFORM_DMA_MAX_SPANS ||
       root_descriptor_size > full ||
       (root_descriptor_size % 16 && root_descriptor_size != full))
      return false;

   const uint32_t size = root_descriptor_size ? root_descriptor_size : full;
   if (size < hk_shader_root_descriptor_floor(
                 info->stage, info->set_count, hk_root_descriptor_offset(sets),
                 hk_root_descriptor_offset(push), full))
      return false;

   for (unsigned i = 0; i < b_info->agx3_uniform_dma_count; ++i) {
      const struct agx3_uniform_dma_span *span = &b_info->agx3_uniform_dma[i];
      if (span->source == AGX3_UNIFORM_DMA_POINTER &&
          span->pointer == info->agx3_root_uniform &&
          (uint64_t)span->offset_B + 2 * span->halfs > size)
         return false;
   }
   return true;
}

static VkResult
hk_deserialize_shader_ex(struct hk_device *dev, struct blob_reader *blob,
                         struct hk_shader *shader, bool absent,
                         bool cache_candidate, bool skip_upload)
{
   struct hk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));
   /* A short read leaves info as it was: use none of it. */
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   const uint32_t root_descriptor_size = blob_read_uint32(blob);
   uint8_t mesh_primitive_comps[64] = {0};
   if (agx_chip_gen1_mesh(dev->dev.chip) && info.stage == MESA_SHADER_MESH)
      blob_copy_bytes(blob, mesh_primitive_comps, sizeof(mesh_primitive_comps));

   struct agx_shader_info b_info;
   blob_copy_bytes(blob, &b_info, sizeof(b_info));
   if (blob->overrun ||
       !hk_deserialized_root_valid(&info, &b_info, root_descriptor_size))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct agx_vdm_state_update_program_info agx3_vdm_state_update;
   if (!hk_agx3_vdm_program_cache_deserialize(blob,
                                               &agx3_vdm_state_update))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct hk_pack_loop_bound pack_loop_bound = {0};
   if (hk_shader_has_pack_loop_bound(dev->dev.chip, info.stage) &&
       !hk_pack_loop_bound_deserialize(blob, &pack_loop_bound))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   const uint32_t code_size = blob_read_uint32(blob);
   const uint32_t data_size = blob_read_uint32(blob);
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* A shader with native ray queries runs against the device's ray-query
    * state, which a device enabling no ray-tracing feature does not create.
    * Cache keys keep such binaries apart; refuse one that arrives as an
    * application-supplied binary from a ray-tracing device. */
   if ((info.agx3_gen1_fragment_rq || b_info.uses_ray_traversal) &&
       hk_g17p_rt_enabled(&dev->dev) && !dev->gen1_native_rq)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* The same for the M5 intersector, whose state a device also lacks when
    * one of its allocations failed. That device has the cache keys of one
    * that traverses in hardware: miss here, so the pipeline is compiled for
    * the software traversal. */
   if (b_info.uses_ray_traversal && agx_chip_g17_m5(dev->dev.chip) &&
       !dev->m5_rt.enabled)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* A variant that was never compiled (for instance the software
    * vertex variant of a hardware-only vertex shader) has no code. The
    * compile leaves it without link table, upload or packed counts; restore
    * exactly that, so a deserialized object equals the compiled one field
    * for field (tools/objdiff.py).
    *
    * The serializer marks such a variant explicitly (HK_SERIALIZED_ABSENT).
    * Empty code alone does not identify it: a compiled G17P fragment shader
    * whose main does nothing has code_size == 0 and data_size == 0, yet it
    * needs its link table, upload and packed state like any other compiled
    * variant.  Treating it as never compiled left it with neither a link
    * table nor a lazy one, so every draw failed hk_get_fast_linked() and
    * vkEndCommandBuffer returned VK_ERROR_FEATURE_NOT_PRESENT (zink: device
    * lost) whenever the shader came from a pipeline cache or binary. */
   if (absent) {
      if (code_size != 0 || data_size != 0)
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      shader->b.info = b_info;
      shader->info = info;
      shader->root_descriptor_size = root_descriptor_size;
      memcpy(shader->g17p_mesh_primitive_comps, mesh_primitive_comps,
             sizeof(mesh_primitive_comps));
      shader->agx3_vdm_state_update = agx3_vdm_state_update;
      shader->pack_loop_bound = pack_loop_bound;
      shader->b.info.binary_size = 0;
      return VK_SUCCESS;
   }

   if (skip_upload) {
      blob_skip_bytes(blob, (size_t)code_size + (size_t)data_size);
      if (blob->overrun)
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      shader->b.info = b_info;
      shader->info = info;
      shader->root_descriptor_size = root_descriptor_size;
      memcpy(shader->g17p_mesh_primitive_comps, mesh_primitive_comps,
             sizeof(mesh_primitive_comps));
      shader->agx3_vdm_state_update = agx3_vdm_state_update;
      shader->pack_loop_bound = pack_loop_bound;
      shader->b.info.binary_size = code_size;
      shader->compiled = true;
      return VK_SUCCESS;
   }

   VkResult result = hk_init_link_ht(shader, info.stage);
   if (result != VK_SUCCESS)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Cache templates may only own shareable CPU payloads. Decline before
    * copying/uploading an executable or eagerly linking it, so the caller
    * can deserialize once with the final object's allocation callbacks.
    * VK_NOT_READY is private to this probe and is consumed by the wrapper. */
   if (cache_candidate &&
       (b_info.has_preamble || b_info.rodata.size_16 || !shader->linked.ht))
      return VK_NOT_READY;

   shader->b.info = b_info;
   shader->info = info;
   shader->root_descriptor_size = root_descriptor_size;
   memcpy(shader->g17p_mesh_primitive_comps, mesh_primitive_comps,
          sizeof(mesh_primitive_comps));
   shader->agx3_vdm_state_update = agx3_vdm_state_update;
   shader->pack_loop_bound = pack_loop_bound;
   hk_shader_init_vdm_no_cprog(dev->dev.chip, shader);
   shader->code_size = code_size;
   shader->data_size = data_size;
   shader->b.info.binary_size = code_size;

   if (code_size > 0) {
      shader->code_ptr = malloc(code_size);
      if (shader->code_ptr == NULL)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (data_size > 0) {
      shader->data_ptr = malloc(data_size);
      if (shader->data_ptr == NULL)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   blob_copy_bytes(blob, (void *)shader->code_ptr, shader->code_size);
   blob_copy_bytes(blob, (void *)shader->data_ptr, shader->data_size);
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   shader->b.binary = (void *)shader->code_ptr;
   result = hk_upload_shader(dev, shader);
   if (result != VK_SUCCESS)
      return vk_error(dev, result);
   shader->compiled = true;
   return VK_SUCCESS;
}

VkResult
hk_deserialize_shader(struct hk_device *dev, struct blob_reader *blob,
                      struct hk_shader *shader, bool absent,
                      bool cache_candidate)
{
   return hk_deserialize_shader_ex(dev, blob, shader, absent, cache_candidate,
                                   false);
}

static VkResult
hk_fs_sample_source_deserialize(struct hk_api_shader *obj,
                                struct blob_reader *blob)
{
   struct hk_fs_sample_source *src = calloc(1, sizeof(*src));
   if (!src)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   blob_copy_bytes(blob, &src->key, sizeof(src->key));
   src->flags = blob_read_uint32(blob);
   blob_copy_bytes(blob, &src->robustness, sizeof(src->robustness));
   src->features = blob_read_uint32(blob);
   src->set_layout_count = blob_read_uint32(blob);
   src->static_set_mask = blob_read_uint8(blob);
   src->nir_size = blob_read_uint32(blob);
   const void *nir = blob_read_bytes(blob, src->nir_size);
   if (blob->overrun ||
       !hk_nested_nir_valid(nir, src->nir_size, MESA_SHADER_FRAGMENT)) {
      free(src);
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   src->nir = malloc(src->nir_size);
   if (!src->nir) {
      free(src);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memcpy(src->nir, nir, src->nir_size);
   simple_mtx_init(&src->lock, mtx_plain);

   hk_foreach_variant(obj, shader) {
      if (shader->compiled)
         src->ready_mask |= BITFIELD_BIT(shader - obj->variants);
   }
   src->has_input_attachments = obj->variants[0].info.fs.has_input_attachments;
   obj->sample_source = src;
   return VK_SUCCESS;
}

static VkResult
hk_border_source_deserialize(struct hk_border_source **out,
                             struct blob_reader *blob, mesa_shader_stage stage,
                             bool allow_empty_nir)
{
   struct hk_border_source *src = calloc(1, sizeof(*src));
   if (!src)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   src->has_key = blob_read_uint8(blob);
   blob_copy_bytes(blob, &src->key, sizeof(src->key));
   src->flags = blob_read_uint32(blob);
   src->next_stage_mask = blob_read_uint32(blob);
   blob_copy_bytes(blob, &src->robustness, sizeof(src->robustness));
   src->features = blob_read_uint32(blob);
   src->set_layout_count = blob_read_uint32(blob);
   src->static_set_mask = blob_read_uint8(blob);
   src->nir_size = blob_read_uint32(blob);
   if (src->nir_size == 0) {
      if (blob->overrun || !allow_empty_nir) {
         free(src);
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      }
      simple_mtx_init(&src->lock, mtx_plain);
      *out = src;
      return VK_SUCCESS;
   }
   const void *nir = blob_read_bytes(blob, src->nir_size);
   if (blob->overrun || !hk_nested_nir_valid(nir, src->nir_size, stage)) {
      free(src);
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   src->nir = malloc(src->nir_size);
   if (!src->nir) {
      free(src);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memcpy(src->nir, nir, src->nir_size);
   simple_mtx_init(&src->lock, mtx_plain);
   *out = src;
   return VK_SUCCESS;
}

static void
hk_nir_clamp_buffer_serialize(struct blob *blob,
                              const struct hk_nir_clamp_buffer *b)
{
   blob_write_uint32(blob, b->set);
   blob_write_uint32(blob, b->binding);
   blob_write_uint32(blob, b->offset_B);
}

static void
hk_nir_clamp_buffer_deserialize(struct blob_reader *blob,
                                struct hk_nir_clamp_buffer *b)
{
   b->set = blob_read_uint32(blob);
   b->binding = blob_read_uint32(blob);
   b->offset_B = blob_read_uint32(blob);
}

void
hk_compute_pair_info_serialize(struct blob *blob,
                               const struct hk_compute_pair_info *info)
{
   blob_write_uint32(blob, info->version);
   blob_write_uint32(blob, info->role);
   if (info->role == HK_COMPUTE_PAIR_DEPTHWISE) {
      const struct hk_nir_depthwise_output *d = &info->depthwise;
      hk_nir_clamp_buffer_serialize(blob, &d->output);
      for (unsigned i = 0; i < 3; ++i)
         hk_nir_clamp_buffer_serialize(blob, &d->reads[i]);
      blob_write_uint32(blob, d->width_offset_B);
      blob_write_uint32(blob, d->height_offset_B);
      blob_write_uint32(blob, d->channels_offset_B);
      blob_write_uint32(blob, d->input_width_offset_B);
      blob_write_uint32(blob, d->input_height_offset_B);
      blob_write_uint32(blob, d->kernel_width_offset_B);
      blob_write_uint32(blob, d->kernel_height_offset_B);
      blob_write_uint32(blob, d->stride_x_offset_B);
      blob_write_uint32(blob, d->stride_y_offset_B);
      blob_write_uint32(blob, d->dil_x_offset_B);
      blob_write_uint32(blob, d->dil_y_offset_B);
      blob_write_uint32(blob, d->pad_x_offset_B);
      blob_write_uint32(blob, d->pad_y_offset_B);
      blob_write_uint32(blob, d->has_bias_offset_B);
      blob_write_uint32(blob, d->push_bytes);
      blob_write_uint32(blob, d->fmul_fp_ctrl);
      blob_write_uint32(blob, d->fadd_fp_ctrl);
      blob_write_uint32(blob, d->bias_fadd_fp_ctrl);
      blob_write_uint32(blob, d->out_res_type);
      for (unsigned i = 0; i < 3; ++i)
         blob_write_uint32(blob, d->read_res_type[i]);
      blob_write_uint32(blob, d->desc_comps);
      for (unsigned i = 0; i < 3; ++i)
         blob_write_uint32(blob, d->local_size[i]);
      blob_write_uint32(blob, d->float_controls_execution_mode);
      blob_write_uint8(blob, (d->has_bias_buffer ? 1u : 0u) |
                             (d->vec4_valid ? 2u : 0u));
   } else if (info->role == HK_COMPUTE_PAIR_GEMM) {
      const struct hk_nir_gemm_output *g = &info->gemm;
      hk_nir_clamp_buffer_serialize(blob, &g->output);
      for (unsigned i = 0; i < 3; ++i)
         hk_nir_clamp_buffer_serialize(blob, &g->reads[i]);
      blob_write_uint32(blob, g->m_offset_B);
      blob_write_uint32(blob, g->n_offset_B);
      blob_write_uint32(blob, g->k_offset_B);
      blob_write_uint32(blob, g->bias_mode_offset_B);
      blob_write_uint32(blob, g->push_bytes);
      blob_write_uint32(blob, g->out_res_type);
      for (unsigned i = 0; i < 3; ++i)
         blob_write_uint32(blob, g->read_res_type[i]);
      blob_write_uint32(blob, g->desc_comps);
      for (unsigned i = 0; i < 3; ++i)
         blob_write_uint32(blob, g->local_size[i]);
      blob_write_uint32(blob, g->rows_per_thread);
      blob_write_uint32(blob, g->float_controls_execution_mode);
      blob_write_uint8(blob, g->bias_mode_mask);
      blob_write_uint8(blob, (g->has_bias_mode ? 1u : 0u) |
                             (g->has_bias_buffer ? 2u : 0u) |
                             (g->is_guarded ? 4u : 0u) |
                             (g->cmat_valid ? 8u : 0u));
   } else if (info->role == HK_COMPUTE_PAIR_CLAMP) {
      const struct hk_nir_pointwise_clamp *c = &info->clamp;
      hk_nir_clamp_buffer_serialize(blob, &c->input);
      hk_nir_clamp_buffer_serialize(blob, &c->output);
      blob_write_uint32(blob, c->count_offset_B);
      blob_write_uint8(blob, (c->epilogue.has_lower ? 1u : 0u) |
                             (c->epilogue.has_upper ? 2u : 0u) |
                             (c->epilogue.upper_first ? 4u : 0u));
      blob_write_uint32(blob, c->epilogue.lower_bits);
      blob_write_uint32(blob, c->epilogue.upper_bits);
      blob_write_uint32(blob, c->epilogue.max_fp_math_ctrl);
      blob_write_uint32(blob, c->epilogue.min_fp_math_ctrl);
      blob_write_uint32(blob, c->epilogue.float_controls_execution_mode);
      blob_write_uint32(blob, c->local_size_x);
   }
}

bool
hk_compute_pair_info_deserialize(struct blob_reader *blob,
                                 struct hk_compute_pair_info *info)
{
   *info = (struct hk_compute_pair_info){0};
   info->version = blob_read_uint32(blob);
   info->role = blob_read_uint32(blob);
   if (blob->overrun || info->version != HK_COMPUTE_PAIR_INFO_VERSION)
      return false;

   if (info->role == HK_COMPUTE_PAIR_DEPTHWISE) {
      struct hk_nir_depthwise_output *d = &info->depthwise;
      hk_nir_clamp_buffer_deserialize(blob, &d->output);
      for (unsigned i = 0; i < 3; ++i)
         hk_nir_clamp_buffer_deserialize(blob, &d->reads[i]);
      d->width_offset_B = blob_read_uint32(blob);
      d->height_offset_B = blob_read_uint32(blob);
      d->channels_offset_B = blob_read_uint32(blob);
      d->input_width_offset_B = blob_read_uint32(blob);
      d->input_height_offset_B = blob_read_uint32(blob);
      d->kernel_width_offset_B = blob_read_uint32(blob);
      d->kernel_height_offset_B = blob_read_uint32(blob);
      d->stride_x_offset_B = blob_read_uint32(blob);
      d->stride_y_offset_B = blob_read_uint32(blob);
      d->dil_x_offset_B = blob_read_uint32(blob);
      d->dil_y_offset_B = blob_read_uint32(blob);
      d->pad_x_offset_B = blob_read_uint32(blob);
      d->pad_y_offset_B = blob_read_uint32(blob);
      d->has_bias_offset_B = blob_read_uint32(blob);
      d->push_bytes = blob_read_uint32(blob);
      d->fmul_fp_ctrl = blob_read_uint32(blob);
      d->fadd_fp_ctrl = blob_read_uint32(blob);
      d->bias_fadd_fp_ctrl = blob_read_uint32(blob);
      d->out_res_type = blob_read_uint32(blob);
      for (unsigned i = 0; i < 3; ++i)
         d->read_res_type[i] = blob_read_uint32(blob);
      d->desc_comps = blob_read_uint32(blob);
      for (unsigned i = 0; i < 3; ++i)
         d->local_size[i] = blob_read_uint32(blob);
      d->float_controls_execution_mode = blob_read_uint32(blob);
      const uint8_t flags = blob_read_uint8(blob);
      if (flags & ~3u)
         return false;
      d->has_bias_buffer = (flags & 1u) != 0;
      d->vec4_valid = (flags & 2u) != 0;
   } else if (info->role == HK_COMPUTE_PAIR_GEMM) {
      struct hk_nir_gemm_output *g = &info->gemm;
      hk_nir_clamp_buffer_deserialize(blob, &g->output);
      for (unsigned i = 0; i < 3; ++i)
         hk_nir_clamp_buffer_deserialize(blob, &g->reads[i]);
      g->m_offset_B = blob_read_uint32(blob);
      g->n_offset_B = blob_read_uint32(blob);
      g->k_offset_B = blob_read_uint32(blob);
      g->bias_mode_offset_B = blob_read_uint32(blob);
      g->push_bytes = blob_read_uint32(blob);
      g->out_res_type = blob_read_uint32(blob);
      for (unsigned i = 0; i < 3; ++i)
         g->read_res_type[i] = blob_read_uint32(blob);
      g->desc_comps = blob_read_uint32(blob);
      for (unsigned i = 0; i < 3; ++i)
         g->local_size[i] = blob_read_uint32(blob);
      g->rows_per_thread = blob_read_uint32(blob);
      g->float_controls_execution_mode = blob_read_uint32(blob);
      g->bias_mode_mask = blob_read_uint8(blob);
      const uint8_t flags = blob_read_uint8(blob);
      if (flags & ~15u)
         return false;
      g->has_bias_mode = (flags & 1u) != 0;
      g->has_bias_buffer = (flags & 2u) != 0;
      g->is_guarded = (flags & 4u) != 0;
      g->cmat_valid = (flags & 8u) != 0;
   } else if (info->role == HK_COMPUTE_PAIR_CLAMP) {
      struct hk_nir_pointwise_clamp *c = &info->clamp;
      hk_nir_clamp_buffer_deserialize(blob, &c->input);
      hk_nir_clamp_buffer_deserialize(blob, &c->output);
      c->count_offset_B = blob_read_uint32(blob);
      const uint8_t flags = blob_read_uint8(blob);
      if (flags & ~7u)
         return false;
      c->epilogue.has_lower = (flags & 1u) != 0;
      c->epilogue.has_upper = (flags & 2u) != 0;
      c->epilogue.upper_first = (flags & 4u) != 0;
      c->epilogue.lower_bits = blob_read_uint32(blob);
      c->epilogue.upper_bits = blob_read_uint32(blob);
      c->epilogue.max_fp_math_ctrl = blob_read_uint32(blob);
      c->epilogue.min_fp_math_ctrl = blob_read_uint32(blob);
      c->epilogue.float_controls_execution_mode = blob_read_uint32(blob);
      c->local_size_x = blob_read_uint32(blob);
   } else {
      return false;
   }

   return !blob->overrun && hk_compute_pair_info_valid(info);
}

static void
hk_identity_copy4_serialize(struct blob *blob,
                            const struct hk_identity_copy4 *info,
                            bool has_fadd_dual)
{
   blob_write_uint8(blob, info->kind);
   blob_write_uint8(blob, info->src_count);
   blob_write_uint8(blob, info->src_set);
   blob_write_uint8(blob, info->src1_set);
   blob_write_uint8(blob, info->dst_set);
   blob_write_uint8(blob, info->pad_set);
   blob_write_uint16(blob, info->src_binding);
   blob_write_uint16(blob, info->src1_binding);
   blob_write_uint16(blob, info->dst_binding);
   blob_write_uint16(blob, info->pad_binding);
   blob_write_uint16(blob, info->border_width_offset);
   blob_write_uint16(blob, info->border_height_offset);
   blob_write_uint16(blob, info->input_width_offset);
   blob_write_uint16(blob, info->input_height_offset);
   blob_write_uint16(blob, info->kernel_width_offset);
   blob_write_uint16(blob, info->patches_width_offset);
   blob_write_uint16(blob, info->patches_height_offset);
   blob_write_uint16(blob, info->stride_width_offset);
   blob_write_uint16(blob, info->stride_height_offset);
   blob_write_uint16(blob, info->channels_offset);
   blob_write_uint16(blob, info->count_offset);
   blob_write_uint16(blob, info->src_offset_offset);
   blob_write_uint16(blob, info->dst_offset_offset);
   blob_write_uint16(blob, info->push_bytes);
   for (unsigned i = 0; i < 4; ++i)
      blob_write_uint16(blob, info->in_shape_off[i]);
   for (unsigned i = 0; i < 4; ++i)
      blob_write_uint16(blob, info->out_shape_off[i]);
   for (unsigned i = 0; i < 4; ++i)
      blob_write_uint32(blob, info->pad_idx[i]);
   for (unsigned i = 0; i < 3; ++i)
      blob_write_uint16(blob, info->local[i]);
   const bool has_fadd_meta = info->kind == HK_IDENTITY_COPY4_LINEAR_FADD &&
                              info->fadd_meta_valid;
   blob_write_uint8(blob, (info->im2col_vec4_ok ? 1 : 0) |
                             (has_fadd_dual ? 2 : 0) |
                             (has_fadd_meta ? 4 : 0));
   if (has_fadd_meta) {
      blob_write_uint32(blob, info->fadd_fp_math_ctrl);
      blob_write_uint32(blob, info->fadd_float_controls_execution_mode);
   }
}

static void
hk_identity_copy4_deserialize(struct blob_reader *blob,
                              struct hk_identity_copy4 *info,
                              bool *has_fadd_dual_out)
{
   *info = (struct hk_identity_copy4){0};
   info->kind = blob_read_uint8(blob);
   info->src_count = blob_read_uint8(blob);
   info->src_set = blob_read_uint8(blob);
   info->src1_set = blob_read_uint8(blob);
   info->dst_set = blob_read_uint8(blob);
   info->pad_set = blob_read_uint8(blob);
   info->src_binding = blob_read_uint16(blob);
   info->src1_binding = blob_read_uint16(blob);
   info->dst_binding = blob_read_uint16(blob);
   info->pad_binding = blob_read_uint16(blob);
   info->border_width_offset = blob_read_uint16(blob);
   info->border_height_offset = blob_read_uint16(blob);
   info->input_width_offset = blob_read_uint16(blob);
   info->input_height_offset = blob_read_uint16(blob);
   info->kernel_width_offset = blob_read_uint16(blob);
   info->patches_width_offset = blob_read_uint16(blob);
   info->patches_height_offset = blob_read_uint16(blob);
   info->stride_width_offset = blob_read_uint16(blob);
   info->stride_height_offset = blob_read_uint16(blob);
   info->channels_offset = blob_read_uint16(blob);
   info->count_offset = blob_read_uint16(blob);
   info->src_offset_offset = blob_read_uint16(blob);
   info->dst_offset_offset = blob_read_uint16(blob);
   info->push_bytes = blob_read_uint16(blob);
   for (unsigned i = 0; i < 4; ++i)
      info->in_shape_off[i] = blob_read_uint16(blob);
   for (unsigned i = 0; i < 4; ++i)
      info->out_shape_off[i] = blob_read_uint16(blob);
   for (unsigned i = 0; i < 4; ++i)
      info->pad_idx[i] = blob_read_uint32(blob);
   for (unsigned i = 0; i < 3; ++i)
      info->local[i] = blob_read_uint16(blob);
   const uint8_t flags = blob_read_uint8(blob);
   info->im2col_vec4_ok = (flags & 1) != 0;
   *has_fadd_dual_out = (flags & 2) != 0;
   info->fadd_meta_valid = (flags & 4) != 0;
   if (info->fadd_meta_valid) {
      info->fadd_fp_math_ctrl = blob_read_uint32(blob);
      info->fadd_float_controls_execution_mode = blob_read_uint32(blob);
   }
}

static void
hk_tensor_op_info_serialize(struct blob *blob,
                            const struct hk_tensor_op_info *info)
{
   blob_write_uint8(blob, info->kind);
   blob_write_uint8(blob, info->src_set);
   blob_write_uint8(blob, info->dst_set);
   blob_write_uint16(blob, info->src_binding);
   blob_write_uint16(blob, info->dst_binding);
   blob_write_uint16(blob, info->push_bytes);
   for (unsigned i = 0; i < 3; ++i)
      blob_write_uint16(blob, info->local[i]);
   blob_write_uint16(blob, info->dim_n_off);
   blob_write_uint16(blob, info->dim_h_off);
   blob_write_uint16(blob, info->dim_q_off);
   blob_write_uint16(blob, info->dim_c_off);
   blob_write_uint16(blob, info->dst_stride_y_off);
   blob_write_uint16(blob, info->dst_off_x_off);
   blob_write_uint16(blob, info->dst_stride_q_off);
   blob_write_uint16(blob, info->scale_y_off);
}

static void
hk_tensor_op_info_deserialize(struct blob_reader *blob,
                              struct hk_tensor_op_info *info)
{
   *info = (struct hk_tensor_op_info){0};
   info->kind = blob_read_uint8(blob);
   info->src_set = blob_read_uint8(blob);
   info->dst_set = blob_read_uint8(blob);
   info->src_binding = blob_read_uint16(blob);
   info->dst_binding = blob_read_uint16(blob);
   info->push_bytes = blob_read_uint16(blob);
   for (unsigned i = 0; i < 3; ++i)
      info->local[i] = blob_read_uint16(blob);
   info->dim_n_off = blob_read_uint16(blob);
   info->dim_h_off = blob_read_uint16(blob);
   info->dim_q_off = blob_read_uint16(blob);
   info->dim_c_off = blob_read_uint16(blob);
   info->dst_stride_y_off = blob_read_uint16(blob);
   info->dst_off_x_off = blob_read_uint16(blob);
   info->dst_stride_q_off = blob_read_uint16(blob);
   info->scale_y_off = blob_read_uint16(blob);
}

static VkResult
hk_deserialize_shader_alt(struct hk_device *dev, struct blob_reader *blob,
                          bool skip_upload, struct hk_shader **out)
{
   const uint32_t size = blob_read_uint32(blob);
   const void *payload = blob_read_bytes(blob, size);
   if (blob->overrun || !size)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   struct blob_reader sub;
   blob_reader_init(&sub, payload, size);
   struct hk_shader *alternate = calloc(1, sizeof(*alternate));
   if (!alternate)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      hk_deserialize_shader_ex(dev, &sub, alternate, false, false, skip_upload);
   if (result != VK_SUCCESS || sub.current != sub.end) {
      hk_shader_destroy(dev, alternate, true);
      free(alternate);
      return result == VK_SUCCESS ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT : result;
   }

   *out = alternate;
   return VK_SUCCESS;
}

static VkResult
hk_deserialize_api_shader_impl(struct vk_device *vk_dev,
                               struct blob_reader *blob,
                               uint32_t binary_version,
                               const VkAllocationCallbacks *pAllocator,
                               bool cache_candidate,
                               enum hk_deser_emulation_mode emu_mode,
                               struct vk_shader **shader_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);

   if (binary_version != hk_shader_binary_version(dev->dev.chip))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   mesa_shader_stage stage = blob_read_uint8(blob);
   const unsigned variant_flags = blob_read_uint8(blob);
   const bool sample_variants = variant_flags & 1;
   const bool m5_sample_variants = variant_flags & 32;
   const bool has_source = variant_flags & 2;
   const bool has_mono = variant_flags & 4;
   const bool has_border_source = variant_flags & 8;
   const bool border_emulating = variant_flags & 16;
   const bool has_mesh_source = variant_flags & 64;
   /* Compiled with or without the depth clip control lowering. With it, the
    * shader is right on any device that has the feature; without it, only on
    * one that did not enable it. */
   const bool clip_z = variant_flags & 128;
   const unsigned variant_flags2 = blob_read_uint8(blob);
   const bool has_fbl_source = variant_flags2 & 1;
   const bool has_byte_stencil = variant_flags2 & 2;
   const bool has_local_read = variant_flags2 & 4;
   const bool has_sample_lr = variant_flags2 & 8;
   const bool has_preamble_nir = (variant_flags2 & 16) != 0;
   const bool has_identity_copy4 = (variant_flags2 & 32) != 0;
   const bool has_im2col_vec4 = (variant_flags2 & 64) != 0;
   const bool has_stencil_2d = (variant_flags2 & 128) != 0;
   /* The compute-pair family has a byte of its own. */
   const unsigned variant_flags3 = blob_read_uint8(blob);
   const bool has_compute_pair = (variant_flags3 & 1) != 0;
   const bool has_depthwise_vec4 = (variant_flags3 & 2) != 0;
   const bool has_gemm_cmat32 = (variant_flags3 & 4) != 0;
   const bool has_gemm_cmat64 = (variant_flags3 & 8) != 0;
   const bool has_gemm_cmat16 = (variant_flags3 & 16) != 0;
   const bool has_compute_opt = (variant_flags3 & 32) != 0;
   const bool has_tensor_op = (variant_flags3 & 64) != 0;
   const bool has_tensor_op_alt = (variant_flags3 & 128) != 0;
   const unsigned variant_flags4 = blob_read_uint8(blob);
   const bool has_min_lod_source = (variant_flags4 & 1) != 0;
   const bool min_lod_emulating = (variant_flags4 & 2) != 0;
   const bool has_static_tests_variant = (variant_flags4 & 4) != 0;
   const bool has_sparse_bda_source = (variant_flags4 & 8) != 0;
   const bool sparse_bda_guarded = (variant_flags4 & 16) != 0;
   /* Graphics, compute, task and mesh stages. */
   if (blob->overrun || stage >= MESA_SHADER_MESH_STAGES ||
       (clip_z ? !dev->vk.physical->supported_features.depthClipControl
               : dev->vk.enabled_features.depthClipControl) ||
       ((has_sparse_bda_source || sparse_bda_guarded) &&
        !agx_chip_g17p_or_m5(dev->dev.chip)) ||
       (has_sparse_bda_source && sparse_bda_guarded) ||
       (has_border_source && border_emulating) ||
       (has_min_lod_source && min_lod_emulating) ||
       (has_mesh_source &&
        (stage != MESA_SHADER_FRAGMENT || !agx_chip_gen1_mesh(dev->dev.chip))) ||
       (has_im2col_vec4 && !has_identity_copy4) ||
       (has_tensor_op_alt && !has_tensor_op) ||
       (has_tensor_op && (has_identity_copy4 || has_compute_pair)) ||
       (has_depthwise_vec4 && !has_compute_pair) ||
       ((has_gemm_cmat16 || has_gemm_cmat32 || has_gemm_cmat64) &&
        (!has_compute_pair || !agx_chip_cooperative_matrix_supported(dev->dev.chip))) ||
       ((has_compute_pair || has_identity_copy4 || has_tensor_op) &&
        (stage != MESA_SHADER_COMPUTE ||
         (!agx_chip_native_or_m5(dev->dev.chip) &&
          agx_chip_isa_encoding(dev->dev.chip) != AGX_ISA_ENCODING_AGX2))) ||
       (has_fbl_source && stage != MESA_SHADER_FRAGMENT) ||
       (has_static_tests_variant &&
        (stage != MESA_SHADER_FRAGMENT || !agx_chip_native_or_m5(dev->dev.chip))) ||
       (has_byte_stencil && stage != MESA_SHADER_COMPUTE) ||
       (has_stencil_2d && stage != MESA_SHADER_COMPUTE) ||
       (has_compute_opt && stage != MESA_SHADER_COMPUTE) ||
       (has_local_read && (stage != MESA_SHADER_FRAGMENT ||
                           !hk_local_read_tilebuffer(dev->dev.chip))) ||
       (has_sample_lr && (!has_source || stage != MESA_SHADER_FRAGMENT ||
                          !hk_local_read_tilebuffer(dev->dev.chip))) ||
       (has_preamble_nir && (stage != MESA_SHADER_VERTEX ||
                             !agx_chip_native_or_m5(dev->dev.chip))) ||
       (has_source && !sample_variants) ||
       (m5_sample_variants &&
        (!sample_variants || !agx_chip_g17_m5(dev->dev.chip))) ||
       (sample_variants && (stage != MESA_SHADER_FRAGMENT ||
                            (agx_chip_g17_m5(dev->dev.chip)
                                ? !m5_sample_variants
                                : !agx_chip_native_or_g18g(dev->dev.chip)))) ||
       (has_mono && (stage != MESA_SHADER_FRAGMENT ||
                     (!agx_chip_native_or_m5(dev->dev.chip) &&
                      agx_chip_isa_encoding(dev->dev.chip) != AGX_ISA_ENCODING_AGX2))))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* Shaders compiled with custom-border or image-view minLod emulation that
    * this GPU currently leaves out cannot be demoted, so refuse them. Shaders
    * compiled without emulation (carrying deferred twin NIR) when this GPU now
    * needs it are promoted eagerly below on the pipeline-creation thread and
    * cached in the disk cache under their source key, so pre-warmed caches
    * (border=0 / min_lod=0) neither miss on subsequent runs nor hitch draws.
    * Shaders without eligible texture ops have neither flag and stay cached
    * across every transition. */
   bool promote_border = false;
   bool promote_min_lod = false;
   if (emu_mode == HK_DESER_EMU_PROMOTE) {
      const bool border_emu =
         p_atomic_read(&hk_device_physical(dev)->border_emulation) != 0;
      if (border_emulating && !border_emu)
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      promote_border = has_border_source && border_emu;

      const bool min_lod_emu =
         p_atomic_read(&hk_device_physical(dev)->min_lod_emulation) != 0;
      if (min_lod_emulating && !min_lod_emu)
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      promote_min_lod = has_min_lod_source && min_lod_emu;
   }

   if (sparse_bda_guarded && !hk_sparse_bda_guarded(dev))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   const bool need_promote = promote_border || promote_min_lod;
   if (cache_candidate && (need_promote || has_identity_copy4 ||
                           has_compute_pair || has_tensor_op ||
                           has_static_tests_variant))
      return VK_NOT_READY;

   /* When promoting a deferred-twin blob, keep the temporary unpromoted shell
    * on the default allocator and skip uploading its unpromoted variants. */
   const VkAllocationCallbacks *const out_alloc = pAllocator;
   if (need_promote)
      pAllocator = NULL;

   const unsigned sample_variant_count = sample_variants
      ? (m5_sample_variants ? 4 : 3) : 0;
   size_t size = hk_api_shader_size(stage, sample_variant_count);

   struct hk_api_shader *obj =
      vk_shader_zalloc(&dev->vk, &hk_shader_ops, stage, pAllocator, size);

   if (obj == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   obj->g17p_sample_variants = sample_variant_count;
   obj->border_emulating = border_emulating;
   obj->min_lod_emulating = min_lod_emulating;
   obj->sparse_bda_guarded = sparse_bda_guarded;
   obj->clip_m1_1 = clip_z;

   if (has_compute_pair) {
      struct hk_compute_pair_info pair;
      if (!hk_compute_pair_info_deserialize(blob, &pair) ||
          (has_depthwise_vec4 &&
           (pair.role != HK_COMPUTE_PAIR_DEPTHWISE || !pair.depthwise.vec4_valid)) ||
          ((has_gemm_cmat16 || has_gemm_cmat32 || has_gemm_cmat64) &&
           (pair.role != HK_COMPUTE_PAIR_GEMM || !pair.gemm.cmat_valid))) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      obj->compute_pair = ralloc_memdup(NULL, &pair, sizeof(pair));
      if (!obj->compute_pair) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      const uint32_t producer_size = blob_read_uint32(blob);
      const void *producer_data = blob_read_bytes(blob, producer_size);
      if (blob->overrun) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      if (producer_size) {
         struct blob_reader producer;
         blob_reader_init(&producer, producer_data, producer_size);
         obj->compute_pair_producer =
            hk_compute_pair_producer_deserialize(dev, &producer, &pair);
         if (!obj->compute_pair_producer || producer.current != producer.end) {
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
         }
      }
   }

   bool has_fadd_dual = false;
   if (has_identity_copy4) {
      hk_identity_copy4_deserialize(blob, &obj->identity_copy4_info,
                                    &has_fadd_dual);
      if (blob->overrun ||
          !hk_identity_copy4_supported_local(obj->identity_copy4_info.local) ||
          (has_fadd_dual &&
           (has_compute_pair ||
            obj->identity_copy4_info.kind != HK_IDENTITY_COPY4_LINEAR_FADD))) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
   }

   if (has_tensor_op) {
      hk_tensor_op_info_deserialize(blob, &obj->tensor_op_info);
      if (blob->overrun ||
          !hk_identity_copy4_supported_local(obj->tensor_op_info.local) ||
          obj->tensor_op_info.push_bytes > HK_COMPUTE_OPT_PUSH_BYTES ||
          obj->tensor_op_info.kind < HK_TENSOR_OP_CONCAT_X ||
          obj->tensor_op_info.kind > HK_TENSOR_OP_RESAMPLE_NEAREST ||
          (has_tensor_op_alt &&
           obj->tensor_op_info.kind == HK_TENSOR_OP_RESAMPLE_NEAREST)) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
   }

   hk_foreach_variant(obj, shader) {
      VkResult result;
      const uint8_t marker = blob_read_uint8(blob);
      if (marker == HK_SERIALIZED_COMPILED ||
          marker == HK_SERIALIZED_ABSENT) {
         result = hk_deserialize_shader_ex(dev, blob, shader,
                                           marker == HK_SERIALIZED_ABSENT,
                                           cache_candidate, need_promote);
         if (result == VK_SUCCESS && shader->compiled &&
             shader->info.agx3_combined_sampler_valid)
            obj->any_variant_combined_sampler = true;
      } else {
         result = vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }

      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if ((stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL) &&
       hk_vertex_scratch_needs_compute(&dev->dev, &obj->variants[HK_VS_VARIANT_HW]) &&
       (!obj->variants[HK_VS_VARIANT_SW].compiled ||
        obj->variants[HK_VS_VARIANT_SW].b.info.stage != MESA_SHADER_COMPUTE)) {
      hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }

   if (has_static_tests_variant) {
      struct hk_shader *main = &obj->variants[0];
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &main->static_tests_variant);
      if (result == VK_SUCCESS &&
          !hk_static_tests_variant_matches(main, main->static_tests_variant))
         result = vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_identity_copy4) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->identity_copy4);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_fadd_dual) {
      struct hk_shader *fadd_dual = NULL;
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &fadd_dual);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
      obj->compute_pair_producer = hk_compute_pair_fadd_producer_create(
         dev, fadd_dual, obj->identity_copy4_info.push_bytes);
      if (!obj->compute_pair_producer) {
         hk_shader_destroy(dev, fadd_dual, true);
         free(fadd_dual);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (has_im2col_vec4) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->im2col_vec4);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_depthwise_vec4) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->depthwise_vec4);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_gemm_cmat16) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->gemm_cmat16);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_gemm_cmat32) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->gemm_cmat32);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_gemm_cmat64) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->gemm_cmat64);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_tensor_op) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->tensor_op_primary);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (has_tensor_op_alt) {
      VkResult result = hk_deserialize_shader_alt(
         dev, blob, need_promote, &obj->tensor_op_secondary);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   /* Restore what the compile set on the composed passthrough object. */
   if (stage == MESA_SHADER_MESH && agx_chip_g17_m5(dev->dev.chip)) {
      struct hk_shader *object = &obj->variants[HK_MESH_VARIANT_RAST];
      if (object->compiled && object->only_linked)
         hk_m5_mesh_passthrough_linked(object);
   }

   if (has_source) {
      VkResult result = hk_fs_sample_source_deserialize(obj, blob);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
   }

   if (has_mono) {
      hk_foreach_variant(obj, shader) {
         const uint32_t mono_size = blob_read_uint32(blob);
         if (!mono_size)
            continue;
         const void *mono_nir = blob_read_bytes(blob, mono_size);
         const void *mono_key =
            blob_read_bytes(blob, sizeof(shader->g17p_mono_key));
         const uint8_t mono_preopt = blob_read_uint8(blob);
         /* AGX2 saves the raw uniform-colour shader. Only the native
          * compiler path captures a preoptimized monolithic shader. */
         const bool bad_blob =
            blob->overrun || mono_preopt > 1 ||
            (mono_preopt && agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2);
         shader->g17p_mono_nir = bad_blob ? NULL : malloc(mono_size);
         if (!shader->g17p_mono_nir) {
            const VkResult result = bad_blob
               ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT
               : VK_ERROR_OUT_OF_HOST_MEMORY;
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_error(dev, result);
         }
         memcpy(shader->g17p_mono_nir, mono_nir, mono_size);
         shader->g17p_mono_nir_size = mono_size;
         memcpy(&shader->g17p_mono_key, mono_key,
                sizeof(shader->g17p_mono_key));
         shader->g17p_mono_preoptimized = mono_preopt != 0;
      }
   }

   if (has_border_source) {
      VkResult result = hk_border_source_deserialize(&obj->border_source, blob,
                                                     stage, has_min_lod_source);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
   }

   if (has_mesh_source) {
      VkResult result =
         hk_border_source_deserialize(&obj->mesh_source, blob, stage, false);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
   }

   if (has_fbl_source) {
      VkResult result =
         hk_border_source_deserialize(&obj->fbl_source, blob, stage, false);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
   }

   if (has_min_lod_source) {
      VkResult result =
         hk_border_source_deserialize(&obj->min_lod_source, blob, stage, false);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
   }

   if (has_sparse_bda_source) {
      VkResult result = hk_border_source_deserialize(&obj->sparse_bda_source,
                                                     blob, stage, false);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
   }

   if (has_byte_stencil) {
      struct hk_byte_stencil_variant *bs = calloc(1, sizeof(*bs));
      if (!bs) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      blob_copy_bytes(blob, &bs->plan, sizeof(bs->plan));
      if (blob->overrun) {
         free(bs);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      VkResult bs_res =
         hk_deserialize_shader_ex(dev, blob, &bs->shader, false,
                                  cache_candidate, need_promote);
      if (bs_res != VK_SUCCESS) {
         hk_shader_destroy(dev, &bs->shader, true);
         free(bs);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return bs_res;
      }
      obj->byte_stencil = bs;
   }

   if (has_stencil_2d) {
      struct hk_2d_stencil_variant *s2d = calloc(1, sizeof(*s2d));
      if (!s2d) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      blob_copy_bytes(blob, &s2d->plan, sizeof(s2d->plan));
      if (blob->overrun) {
         free(s2d);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      VkResult s2d_res =
         hk_deserialize_shader_ex(dev, blob, &s2d->shader, false,
                                  cache_candidate, need_promote);
      if (s2d_res != VK_SUCCESS) {
         hk_shader_destroy(dev, &s2d->shader, true);
         free(s2d);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return s2d_res;
      }
      obj->stencil_2d = s2d;
      const uint8_t has_sobel_nms = blob_read_uint8(blob);
      if (blob->overrun || has_sobel_nms > 1) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      if (has_sobel_nms) {
         s2d->sobel_nms = hk_compute_pair_sobel_producer_create(dev);
         if (!s2d->sobel_nms) {
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         s2d_res = hk_deserialize_shader_ex(
            dev, blob, s2d->sobel_nms->variants[0].shader, false,
            cache_candidate, need_promote);
         if (s2d_res != VK_SUCCESS) {
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return s2d_res;
         }
      }
   }

   if (has_compute_opt) {
      struct hk_compute_opt_variant *co = calloc(1, sizeof(*co));
      if (!co) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      blob_copy_bytes(blob, &co->plan, sizeof(co->plan));
      if (blob->overrun) {
         free(co);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      VkResult co_res =
         hk_deserialize_shader_ex(dev, blob, &co->shader, false,
                                  cache_candidate, need_promote);
      if (co_res != VK_SUCCESS) {
         hk_shader_destroy(dev, &co->shader, true);
         free(co);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return co_res;
      }
      obj->compute_opt = co;
   }

   if (has_sample_lr) {
      struct hk_fs_sample_source *src = obj->sample_source;
      blob_copy_bytes(blob, &src->lr_info, sizeof(src->lr_info));
      src->lr_nir_size = blob_read_uint32(blob);
      const void *lr_nir = blob_read_bytes(blob, src->lr_nir_size);
      src->lr_nir = blob->overrun ? NULL : malloc(src->lr_nir_size);
      if (!src->lr_nir) {
         const VkResult result = blob->overrun
            ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT
            : VK_ERROR_OUT_OF_HOST_MEMORY;
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
      memcpy(src->lr_nir, lr_nir, src->lr_nir_size);
      src->has_input_attachments = true;
   }

   if (has_local_read) {
      hk_foreach_variant(obj, shader) {
         const uint32_t lr_size = blob_read_uint32(blob);
         if (!lr_size)
            continue;
         const void *lr_nir = blob_read_bytes(blob, lr_size);
         const void *lr_key =
            blob_read_bytes(blob, sizeof(shader->local_read_key));
         const void *lr_info =
            blob_read_bytes(blob, sizeof(shader->local_read));
         const void *lr_meta =
            blob_read_bytes(blob, sizeof(shader->local_read_meta));
         shader->local_read_nir = blob->overrun ? NULL : malloc(lr_size);
         if (!shader->local_read_nir) {
            const VkResult result = blob->overrun
               ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT
               : VK_ERROR_OUT_OF_HOST_MEMORY;
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_error(dev, result);
         }
         memcpy(shader->local_read_nir, lr_nir, lr_size);
         shader->local_read_nir_size = lr_size;
         memcpy(&shader->local_read_key, lr_key, sizeof(shader->local_read_key));
         memcpy(&shader->local_read, lr_info, sizeof(shader->local_read));
         memcpy(&shader->local_read_meta, lr_meta,
                sizeof(shader->local_read_meta));
      }
   }

   if (has_preamble_nir) {
      hk_foreach_variant(obj, shader) {
         const uint32_t pre_size = blob_read_uint32(blob);
         if (!pre_size)
            continue;
         const void *pre_nir = blob_read_bytes(blob, pre_size);
         shader->preamble_nir = blob->overrun ? NULL : malloc(pre_size);
         if (!shader->preamble_nir) {
            const VkResult result = blob->overrun
               ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT
               : VK_ERROR_OUT_OF_HOST_MEMORY;
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_error(dev, result);
         }
         memcpy(shader->preamble_nir, pre_nir, pre_size);
         shader->preamble_nir_size = pre_size;
      }
   }
   if (need_promote) {
      if (blob->overrun) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
         return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      const enum hk_twin_kind twin_kind =
         promote_min_lod ? HK_TWIN_MIN_LOD : HK_TWIN_BORDER;
      const struct hk_border_source *src =
         promote_min_lod ? obj->min_lod_source : obj->border_source;
      const bool keep_border_emu = promote_border || obj->border_emulating;
      struct hk_api_shader *promoted = NULL;
      VkResult promote_res = hk_get_or_compile_emulation_twin(
         dev, obj, src, twin_kind, keep_border_emu, out_alloc, &promoted);
      hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
      if (promote_res != VK_SUCCESS)
         return promote_res;
      *shader_out = &promoted->vk;
      return VK_SUCCESS;
   }

   VkResult result = hk_shader_prepare_device_for_stage(dev, stage);
   if (result != VK_SUCCESS) {
      hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
      return result;
   }

   *shader_out = &obj->vk;
   return VK_SUCCESS;
}

/* A copy of a source without its twins. */
static struct hk_border_source *
hk_border_source_clone(const struct hk_border_source *from)
{
   struct hk_border_source *src = calloc(1, sizeof(*src));
   if (!src)
      return NULL;
   void *nir = NULL;
   if (from->nir_size) {
      nir = malloc(from->nir_size);
      if (!nir) {
         free(src);
         return NULL;
      }
      memcpy(nir, from->nir, from->nir_size);
   }
   *src = *from;
   src->nir = nir;
   src->twin = NULL;
   simple_mtx_init(&src->lock, mtx_plain);
   return src;
}

static bool
hk_api_shader_matches_emulation(const struct hk_device *dev,
                                const struct hk_api_shader *obj)
{
   const struct hk_physical_device *pdev =
      container_of(dev->vk.physical, struct hk_physical_device, vk);
   const bool border_emu = p_atomic_read(&pdev->border_emulation) != 0;
   if ((obj->border_emulating && !border_emu) ||
       (obj->border_source && border_emu))
      return false;

   const bool min_lod_emu = p_atomic_read(&pdev->min_lod_emulation) != 0;
   if ((obj->min_lod_emulating && !min_lod_emu) ||
       (obj->min_lod_source && min_lod_emu))
      return false;

   if (obj->sparse_bda_guarded &&
       p_atomic_read(&pdev->sparse_bda_residency) == 0)
      return false;

   return true;
}

static struct hk_shader_binary_cache_entry *
hk_shader_binary_cache_find_locked(struct hk_device *dev,
                                   const void *binary, size_t binary_size,
                                   uint64_t binary_hash,
                                   uint32_t binary_version)
{
   const uint32_t count = dev->shader_binary_cache.count;
   for (unsigned i = 0; i < count; ++i) {
      struct hk_shader_binary_cache_entry *entry =
         dev->shader_binary_cache.entries[i];

      if (entry->binary_hash == binary_hash &&
          entry->binary_version == binary_version &&
          entry->binary_size == binary_size &&
          memcmp(entry->binary, binary, binary_size) == 0 &&
          hk_api_shader_matches_emulation(dev, entry->shader))
         return entry;
   }

   return NULL;
}

static bool
hk_shader_binary_payload_cacheable(struct hk_api_shader *obj)
{
   /* A cached payload is immutable CPU code/data only.  Hardware allocations
    * and eager linked variants keep their existing per-object ownership. */
   hk_foreach_variant(obj, shader) {
      /* A never-compiled variant carries nothing to share. */
      if (!shader->compiled)
         continue;
      if (shader->bo || shader->only_linked || !shader->linked.ht)
         return false;
   }

   if (obj->byte_stencil && obj->byte_stencil->shader.compiled) {
      const struct hk_shader *bs = &obj->byte_stencil->shader;
      if (bs->bo || bs->only_linked || !bs->linked.ht)
         return false;
   }

   if (obj->stencil_2d && obj->stencil_2d->shader.compiled) {
      const struct hk_shader *s2d = &obj->stencil_2d->shader;
      if (s2d->bo || s2d->only_linked || !s2d->linked.ht)
         return false;
   }

   if (obj->stencil_2d && obj->stencil_2d->sobel_nms) {
      const struct hk_shader *fused = obj->stencil_2d->sobel_nms->variants[0].shader;
      if (fused->compiled && (fused->bo || fused->only_linked || !fused->linked.ht))
         return false;
   }

   if (obj->compute_opt && obj->compute_opt->shader.compiled) {
      const struct hk_shader *co = &obj->compute_opt->shader;
      if (co->bo || co->only_linked || !co->linked.ht)
         return false;
   }

   return true;
}

static VkResult
hk_shader_binary_cache_clone(struct hk_device *dev,
                             struct hk_shader_binary_cache_entry *entry,
                             const VkAllocationCallbacks *pAllocator,
                             struct vk_shader **shader_out)
{
   const struct hk_api_shader *src_obj = entry->shader;
   const size_t size = hk_api_shader_size(src_obj->vk.stage,
                                          src_obj->g17p_sample_variants);
   struct hk_api_shader *obj =
      vk_shader_zalloc(&dev->vk, &hk_shader_ops, src_obj->vk.stage,
                       pAllocator, size);
   if (!obj) {
      hk_shader_binary_cache_entry_unref(dev, entry);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   obj->is_passthrough = src_obj->is_passthrough;
   obj->g17p_sample_variants = src_obj->g17p_sample_variants;
   obj->any_variant_combined_sampler =
      p_atomic_read_relaxed(&src_obj->any_variant_combined_sampler);
   for (unsigned i = 0; i < hk_api_num_variants(src_obj); ++i) {
      if (src_obj->variants[i].compiled &&
          src_obj->variants[i].info.agx3_combined_sampler_valid)
         obj->any_variant_combined_sampler = true;
   }
   obj->border_emulating = src_obj->border_emulating;
   obj->min_lod_emulating = src_obj->min_lod_emulating;
   obj->sparse_bda_guarded = src_obj->sparse_bda_guarded;
   obj->clip_m1_1 = src_obj->clip_m1_1;
   obj->binary_cache_entry = entry;

   if (src_obj->sample_source) {
      const struct hk_fs_sample_source *from = src_obj->sample_source;
      struct hk_fs_sample_source *src = calloc(1, sizeof(*src));
      void *nir = src ? malloc(from->nir_size) : NULL;
      if (!nir) {
         free(src);
         vk_shader_free(&dev->vk, pAllocator, &obj->vk);
         hk_shader_binary_cache_entry_unref(dev, entry);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      *src = *from;
      memcpy(nir, from->nir, from->nir_size);
      src->nir = nir;
      src->lr_nir = NULL;
      src->lr_nir_size = 0;
      if (from->lr_nir && from->lr_nir_size) {
         src->lr_nir = malloc(from->lr_nir_size);
         if (!src->lr_nir) {
            free(nir);
            free(src);
            vk_shader_free(&dev->vk, pAllocator, &obj->vk);
            hk_shader_binary_cache_entry_unref(dev, entry);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         memcpy(src->lr_nir, from->lr_nir, from->lr_nir_size);
         src->lr_nir_size = from->lr_nir_size;
      }
      src->owned_mask = 0;
      src->ready_mask = 0;
      simple_mtx_init(&src->lock, mtx_plain);
      for (unsigned i = 0; i < hk_api_num_variants(src_obj); ++i) {
         if (src_obj->variants[i].compiled)
            src->ready_mask |= BITFIELD_BIT(i);
      }
      obj->sample_source = src;
   }

   if (src_obj->border_source) {
      obj->border_source = hk_border_source_clone(src_obj->border_source);
      if (!obj->border_source) {
         hk_fs_sample_source_destroy(obj->sample_source);
         vk_shader_free(&dev->vk, pAllocator, &obj->vk);
         hk_shader_binary_cache_entry_unref(dev, entry);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (src_obj->mesh_source) {
      obj->mesh_source = hk_border_source_clone(src_obj->mesh_source);
      if (!obj->mesh_source) {
         hk_border_source_destroy(dev, obj->border_source);
         hk_fs_sample_source_destroy(obj->sample_source);
         vk_shader_free(&dev->vk, pAllocator, &obj->vk);
         hk_shader_binary_cache_entry_unref(dev, entry);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (src_obj->fbl_source) {
      obj->fbl_source = hk_border_source_clone(src_obj->fbl_source);
      if (!obj->fbl_source) {
         hk_border_source_destroy(dev, obj->mesh_source);
         hk_border_source_destroy(dev, obj->border_source);
         hk_fs_sample_source_destroy(obj->sample_source);
         vk_shader_free(&dev->vk, pAllocator, &obj->vk);
         hk_shader_binary_cache_entry_unref(dev, entry);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (src_obj->min_lod_source) {
      obj->min_lod_source = hk_border_source_clone(src_obj->min_lod_source);
      if (!obj->min_lod_source) {
         hk_border_source_destroy(dev, obj->fbl_source);
         hk_border_source_destroy(dev, obj->mesh_source);
         hk_border_source_destroy(dev, obj->border_source);
         hk_fs_sample_source_destroy(obj->sample_source);
         vk_shader_free(&dev->vk, pAllocator, &obj->vk);
         hk_shader_binary_cache_entry_unref(dev, entry);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (src_obj->sparse_bda_source) {
      obj->sparse_bda_source =
         hk_border_source_clone(src_obj->sparse_bda_source);
      if (!obj->sparse_bda_source) {
         hk_border_source_destroy(dev, obj->min_lod_source);
         hk_border_source_destroy(dev, obj->fbl_source);
         hk_border_source_destroy(dev, obj->mesh_source);
         hk_border_source_destroy(dev, obj->border_source);
         hk_fs_sample_source_destroy(obj->sample_source);
         vk_shader_free(&dev->vk, pAllocator, &obj->vk);
         hk_shader_binary_cache_entry_unref(dev, entry);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   for (unsigned i = 0; i < hk_api_num_variants(src_obj); ++i) {
      struct hk_shader *dst = &obj->variants[i];
      const struct hk_shader *src = &src_obj->variants[i];

      *dst = *src;
      memset(&dst->linked, 0, sizeof(dst->linked));
      dst->only_linked = NULL;
      dst->uvs_linked = NULL;
      dst->bo = NULL;
      /* The clone owns its own copy of the inline-blend and local-read NIR. */
      dst->g17p_mono_nir = NULL;
      dst->g17p_mono_nir_size = 0;
      dst->g17p_mono_postopt_nir = NULL;
      dst->g17p_mono_preoptimized = false;
      if (src->g17p_mono_nir) {
         dst->g17p_mono_nir = malloc(src->g17p_mono_nir_size);
         if (dst->g17p_mono_nir) {
            memcpy(dst->g17p_mono_nir, src->g17p_mono_nir,
                   src->g17p_mono_nir_size);
            dst->g17p_mono_nir_size = src->g17p_mono_nir_size;
            dst->g17p_mono_preoptimized = src->g17p_mono_preoptimized;
         }
      }
      dst->local_read_nir = NULL;
      dst->local_read_nir_size = 0;
      if (src->local_read_nir) {
         dst->local_read_nir = malloc(src->local_read_nir_size);
         if (dst->local_read_nir) {
            memcpy(dst->local_read_nir, src->local_read_nir,
                   src->local_read_nir_size);
            dst->local_read_nir_size = src->local_read_nir_size;
         }
      }
      dst->preamble_nir = NULL;
      dst->preamble_nir_size = 0;
      dst->preamble_cs = NULL;
      dst->preamble_cs_attempted = false;
      if (src->preamble_nir) {
         dst->preamble_nir = malloc(src->preamble_nir_size);
         if (dst->preamble_nir) {
            memcpy(dst->preamble_nir, src->preamble_nir,
                   src->preamble_nir_size);
            dst->preamble_nir_size = src->preamble_nir_size;
         }
      }
      simple_mtx_init(&dst->linked.lock, mtx_plain);
      /* Every compiled variant links on demand, including one whose main
       * compiled to zero bytes. */
      dst->linked.lazy_ht = src->compiled;
   }

   if (src_obj->byte_stencil) {
      struct hk_byte_stencil_variant *bs = calloc(1, sizeof(*bs));
      if (!bs) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      bs->plan = src_obj->byte_stencil->plan;
      struct hk_shader *dst = &bs->shader;
      const struct hk_shader *src = &src_obj->byte_stencil->shader;
      *dst = *src;
      memset(&dst->linked, 0, sizeof(dst->linked));
      dst->only_linked = NULL;
      dst->uvs_linked = NULL;
      dst->bo = NULL;
      dst->g17p_mono_nir = NULL;
      dst->g17p_mono_nir_size = 0;
      dst->g17p_mono_postopt_nir = NULL;
      simple_mtx_init(&dst->linked.lock, mtx_plain);
      dst->linked.lazy_ht = src->compiled;
      obj->byte_stencil = bs;
   }

   if (src_obj->stencil_2d) {
      struct hk_2d_stencil_variant *s2d = calloc(1, sizeof(*s2d));
      if (!s2d) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      s2d->plan = src_obj->stencil_2d->plan;
      struct hk_shader *dst = &s2d->shader;
      const struct hk_shader *src = &src_obj->stencil_2d->shader;
      *dst = *src;
      memset(&dst->linked, 0, sizeof(dst->linked));
      dst->only_linked = NULL;
      dst->uvs_linked = NULL;
      dst->bo = NULL;
      dst->g17p_mono_nir = NULL;
      dst->g17p_mono_nir_size = 0;
      dst->g17p_mono_postopt_nir = NULL;
      simple_mtx_init(&dst->linked.lock, mtx_plain);
      dst->linked.lazy_ht = src->compiled;
      /* The fused variant owns its payload independently of the cache entry. */
      s2d->sobel_nms =
         hk_compute_pair_producer_ref(src_obj->stencil_2d->sobel_nms);
      obj->stencil_2d = s2d;
   }

   if (src_obj->compute_opt) {
      struct hk_compute_opt_variant *co = calloc(1, sizeof(*co));
      if (!co) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      co->plan = src_obj->compute_opt->plan;
      struct hk_shader *dst = &co->shader;
      const struct hk_shader *src = &src_obj->compute_opt->shader;
      *dst = *src;
      memset(&dst->linked, 0, sizeof(dst->linked));
      dst->only_linked = NULL;
      dst->uvs_linked = NULL;
      dst->bo = NULL;
      dst->g17p_mono_nir = NULL;
      dst->g17p_mono_nir_size = 0;
      dst->g17p_mono_postopt_nir = NULL;
      simple_mtx_init(&dst->linked.lock, mtx_plain);
      dst->linked.lazy_ht = src->compiled;
      obj->compute_opt = co;
   }

   *shader_out = &obj->vk;
   return VK_SUCCESS;
}

static VkResult
hk_deserialize_api_shader(struct vk_device *vk_dev, struct blob_reader *blob,
                          uint32_t binary_version,
                          const VkAllocationCallbacks *pAllocator,
                          struct vk_shader **shader_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   const size_t bytes = (size_t)(blob->end - blob->current);
   const void *binary = blob->current;
   const size_t binary_size = bytes;

   /* This callback is used by both standalone shader-binary import and the
    * pipeline cache.  Only the former has a vk_shader_bin_header immediately
    * before blob->current.  Compare the exact driver payload for cache hits;
    * the common Vulkan layer has already validated standalone binaries with
    * BLAKE3, and a second hash here would only repeat work.  This also keeps
    * pipeline-cache readers from accessing memory before their allocation. */

   const uint64_t binary_hash = XXH64(binary, binary_size, binary_version);

   u_rwlock_rdlock(&dev->shader_binary_cache.lock);
   struct hk_shader_binary_cache_entry *entry =
      hk_shader_binary_cache_find_locked(dev, binary, binary_size, binary_hash,
                                         binary_version);
   if (entry)
      p_atomic_inc(&entry->refcount);
   const bool cache_has_room =
      !entry && dev->shader_binary_cache.count < HK_SHADER_BINARY_CACHE_MAX;
   u_rwlock_rdunlock(&dev->shader_binary_cache.lock);

   /* Entries remain installed until device destruction. A full-cache miss
    * cannot gain a slot, so decode directly with the caller's allocator.
    * Existing hits still share their template; racing insertions below keep
    * their locked recheck when a slot was available at this first lookup. */
   if (!entry && !cache_has_room)
      return hk_deserialize_api_shader_impl(
         vk_dev, blob, binary_version, pAllocator, false,
         HK_DESER_EMU_PROMOTE, shader_out);

   VkResult result;
   if (entry) {
      blob->current = blob->end;
      result = hk_shader_binary_cache_clone(dev, entry, pAllocator, shader_out);
   } else {
      struct blob_reader template_blob = *blob;
      struct vk_shader *template_vk = NULL;
      result = hk_deserialize_api_shader_impl(
         vk_dev, &template_blob, binary_version, NULL, true,
         HK_DESER_EMU_PROMOTE, &template_vk);

      if (result == VK_NOT_READY) {
         /* The probe released its partial CPU-only object. Re-read the
          * original blob with the final allocator, including the explicit
          * device callbacks used by pipeline-cache imports. */
         return hk_deserialize_api_shader_impl(
            vk_dev, blob, binary_version, pAllocator, false,
            HK_DESER_EMU_PROMOTE, shader_out);
      }

      struct hk_api_shader *template_obj = result == VK_SUCCESS
         ? container_of(template_vk, struct hk_api_shader, vk)
         : NULL;
      if (result == VK_SUCCESS &&
          hk_shader_binary_payload_cacheable(template_obj)) {
         struct hk_shader_binary_cache_entry *new_entry =
            calloc(1, sizeof(*new_entry));
         if (new_entry)
            new_entry->binary = malloc(binary_size);
         if (new_entry && !new_entry->binary) {
            free(new_entry);
            new_entry = NULL;
         }

         if (new_entry && new_entry->binary) {
            memcpy(new_entry->binary, binary, binary_size);
            new_entry->binary_size = binary_size;
            new_entry->binary_hash = binary_hash;
            new_entry->binary_version = binary_version;
            new_entry->shader = template_obj;
            p_atomic_set(&new_entry->refcount, 2); /* cache + wrapper below */

            u_rwlock_wrlock(&dev->shader_binary_cache.lock);
            entry = hk_shader_binary_cache_find_locked(
               dev, binary, binary_size, binary_hash, binary_version);
            if (entry) {
               p_atomic_inc(&entry->refcount);
            } else if (dev->shader_binary_cache.count <
                       HK_SHADER_BINARY_CACHE_MAX) {
               dev->shader_binary_cache.entries[dev->shader_binary_cache.count++] =
                  new_entry;
               entry = new_entry;
               new_entry = NULL;
            }
            u_rwlock_wrunlock(&dev->shader_binary_cache.lock);
         }

         if (new_entry) {
            hk_shader_binary_cache_entry_destroy(dev, new_entry);
            new_entry = NULL;
            template_obj = NULL;
         } else if (entry && entry->shader != template_obj) {
            hk_api_shader_destroy(vk_dev, &template_obj->vk, NULL);
            template_obj = NULL;
         }

         if (entry) {
            blob->current = blob->end;
            result = hk_shader_binary_cache_clone(
               dev, entry, pAllocator, shader_out);
         } else {
            if (template_obj)
               hk_api_shader_destroy(vk_dev, &template_obj->vk, NULL);
            result = hk_deserialize_api_shader_impl(
               vk_dev, blob, binary_version, pAllocator, false,
               HK_DESER_EMU_PROMOTE, shader_out);
         }
      } else if (result == VK_SUCCESS) {
         hk_api_shader_destroy(vk_dev, template_vk, NULL);
         result = hk_deserialize_api_shader_impl(
            vk_dev, blob, binary_version, pAllocator, false,
            HK_DESER_EMU_PROMOTE, shader_out);
      }
   }

   return result;
}

void
hk_shader_serialize(struct vk_device *vk_dev, const struct hk_shader *shader,
                    struct blob *blob)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   blob_write_uint32(blob, shader->root_descriptor_size);
   if (agx_chip_gen1_mesh(dev->dev.chip) &&
       shader->info.stage == MESA_SHADER_MESH)
      blob_write_bytes(blob, shader->g17p_mesh_primitive_comps,
                       sizeof(shader->g17p_mesh_primitive_comps));
   blob_write_bytes(blob, &shader->b.info, sizeof(shader->b.info));
   if (!hk_agx3_vdm_program_cache_serialize(
          blob, &shader->agx3_vdm_state_update))
      return;
   if (hk_shader_has_pack_loop_bound(dev->dev.chip, shader->info.stage))
      hk_pack_loop_bound_serialize(blob, &shader->pack_loop_bound);

   blob_write_uint32(blob, shader->code_size);
   blob_write_uint32(blob, shader->data_size);
   blob_write_bytes(blob, shader->code_ptr, shader->code_size);
   blob_write_bytes(blob, shader->data_ptr, shader->data_size);
}

/* A compute-pair producer follows its pair's info, size-prefixed: size 0 for
 * a shader without one, which then is not fused at submission. A
 * serialization a producer refuses leaves size 0 too. */
static bool
hk_write_compute_pair_producer(struct blob *blob,
                               const struct hk_compute_pair_producer *p)
{
   struct blob payload;
   blob_init(&payload);
   const bool written = p && hk_compute_pair_producer_serialize(&payload, p) &&
                        payload.size <= UINT32_MAX;
   blob_write_uint32(blob, written ? payload.size : 0);
   if (written)
      blob_write_bytes(blob, payload.data, payload.size);
   blob_finish(&payload);
   return !blob->out_of_memory;
}

static bool
hk_api_shader_serialize(struct vk_device *vk_dev,
                        const struct vk_shader *vk_shader, struct blob *blob)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   const struct hk_fs_sample_source *src = obj->sample_source;
   bool mono = false;
   bool local_read = false;
   bool preamble_nir = false;
   hk_foreach_variant(obj, shader) {
      const unsigned i = shader - obj->variants;
      const bool ready =
         src ? (p_atomic_read(&src->ready_mask) & BITFIELD_BIT(i))
             : shader->compiled;
      if (ready && shader->g17p_mono_nir)
         mono = true;
      if (ready && shader->local_read_nir)
         local_read = true;
      if (ready && shader->preamble_nir)
         preamble_nir = true;
   }
   const bool sample_lr = src && src->lr_nir != NULL;
   const struct hk_shader *static_tests_variant = obj->variants[0].static_tests_variant;
   if (vk_shader->stage != MESA_SHADER_FRAGMENT ||
       obj->variants[0].info.fs.has_input_attachments)
      static_tests_variant = NULL;
   const struct hk_border_source *border = obj->border_source;
   blob_write_uint8(blob, vk_shader->stage);
   blob_write_uint8(blob, (obj->g17p_sample_variants ? 1 : 0) | (src ? 2 : 0) |
                             (mono ? 4 : 0) | (border ? 8 : 0) |
                             (obj->border_emulating ? 16 : 0) |
                             (obj->g17p_sample_variants == 4 ? 32 : 0) |
                             (obj->mesh_source ? 64 : 0) |
                             (obj->clip_m1_1 ? 128 : 0));
   blob_write_uint8(blob, (obj->fbl_source ? 1 : 0) |
                             (obj->byte_stencil ? 2 : 0) |
                             (local_read ? 4 : 0) |
                             (sample_lr ? 8 : 0) |
                             (preamble_nir ? 16 : 0) |
                             (obj->identity_copy4 ? 32 : 0) |
                             (obj->im2col_vec4 ? 64 : 0) |
                             (obj->stencil_2d ? 128 : 0));
   blob_write_uint8(blob, (obj->compute_pair ? 1 : 0) |
                             (obj->depthwise_vec4 ? 2 : 0) |
                             (obj->gemm_cmat32 ? 4 : 0) |
                             (obj->gemm_cmat64 ? 8 : 0) |
                             (obj->gemm_cmat16 ? 16 : 0) |
                             (obj->compute_opt ? 32 : 0) |
                             (obj->tensor_op_primary ? 64 : 0) |
                             (obj->tensor_op_secondary ? 128 : 0));
   blob_write_uint8(blob, (obj->min_lod_source ? 1 : 0) |
                             (obj->min_lod_emulating ? 2 : 0) |
                             (static_tests_variant ? 4 : 0) |
                             (obj->sparse_bda_source ? 8 : 0) |
                             (obj->sparse_bda_guarded ? 16 : 0));
   if (obj->compute_pair) {
      hk_compute_pair_info_serialize(blob, obj->compute_pair);
      if (!hk_write_compute_pair_producer(blob, obj->compute_pair_producer))
         return false;
   }
   struct hk_shader *fadd_dual =
      (obj->identity_copy4 &&
       obj->identity_copy4_info.kind == HK_IDENTITY_COPY4_LINEAR_FADD &&
       obj->compute_pair_producer &&
       obj->compute_pair_producer->info.role == HK_COMPUTE_PAIR_FADD &&
       obj->compute_pair_producer->variant_count == 1)
         ? obj->compute_pair_producer->variants[0].shader
         : NULL;
   if (obj->identity_copy4)
      hk_identity_copy4_serialize(blob, &obj->identity_copy4_info,
                                  fadd_dual != NULL);
   if (obj->tensor_op_primary)
      hk_tensor_op_info_serialize(blob, &obj->tensor_op_info);

   hk_foreach_variant(obj, shader) {
      const unsigned i = shader - obj->variants;
      const bool ready =
         src ? (p_atomic_read(&src->ready_mask) & BITFIELD_BIT(i))
             : shader->compiled;
      blob_write_uint8(blob, ready ? HK_SERIALIZED_COMPILED
                                   : HK_SERIALIZED_ABSENT);
      if (ready) {
         hk_shader_serialize(vk_dev, shader, blob);
      } else {
         /* Possibly being built right now: describe it as never compiled. */
         const struct hk_shader absent = {0};
         hk_shader_serialize(vk_dev, src ? &absent : shader, blob);
      }
   }

   if (static_tests_variant) {
      struct blob alternate;
      blob_init(&alternate);
      hk_shader_serialize(vk_dev, static_tests_variant, &alternate);
      const bool encoded = !alternate.out_of_memory && alternate.size <= UINT32_MAX &&
                           blob_write_uint32(blob, alternate.size) &&
                           blob_write_bytes(blob, alternate.data, alternate.size);
      blob_finish(&alternate);
      if (!encoded)
         return false;
   }

   /* Multisample variants not built yet keep their source. */
   if (src) {
      blob_write_bytes(blob, &src->key, sizeof(src->key));
      blob_write_uint32(blob, src->flags);
      blob_write_bytes(blob, &src->robustness, sizeof(src->robustness));
      blob_write_uint32(blob, src->features);
      blob_write_uint32(blob, src->set_layout_count);
      blob_write_uint8(blob, src->static_set_mask);
      blob_write_uint32(blob, src->nir_size);
      blob_write_bytes(blob, src->nir, src->nir_size);
   }

   /* The NIR an inline-blend fragment program is rebuilt from at fast-link,
    * so a shader that comes from a cache or a binary blends inline exactly
    * like a freshly compiled one. */
   if (mono) {
      hk_foreach_variant(obj, shader) {
         const unsigned i = shader - obj->variants;
         const bool ready =
            src ? (p_atomic_read(&src->ready_mask) & BITFIELD_BIT(i))
                : shader->compiled;
         const uint32_t size =
            ready && shader->g17p_mono_nir ? shader->g17p_mono_nir_size : 0;
         blob_write_uint32(blob, size);
         if (size) {
            blob_write_bytes(blob, shader->g17p_mono_nir, size);
            blob_write_bytes(blob, &shader->g17p_mono_key,
                             sizeof(shader->g17p_mono_key));
            blob_write_uint8(blob, shader->g17p_mono_preoptimized ? 1 : 0);
         }
      }
   }

   const struct hk_shader *compute_alts[9] = {
      obj->identity_copy4,
      fadd_dual,
      obj->im2col_vec4,
      obj->depthwise_vec4,
      obj->gemm_cmat16,
      obj->gemm_cmat32,
      obj->gemm_cmat64,
      obj->tensor_op_primary,
      obj->tensor_op_secondary,
   };
   for (unsigned ai = 0; ai < ARRAY_SIZE(compute_alts); ++ai) {
      if (!compute_alts[ai])
         continue;
      struct blob alternate;
      blob_init(&alternate);
      hk_shader_serialize(vk_dev, compute_alts[ai], &alternate);
      const bool encoded = !alternate.out_of_memory && alternate.size <= UINT32_MAX &&
                           blob_write_uint32(blob, alternate.size) &&
                           blob_write_bytes(blob, alternate.data, alternate.size);
      blob_finish(&alternate);
      if (!encoded)
         return false;
   }

   /* A shader compiled without custom-border emulation keeps what its
    * emulating twin compiles from, a G17P fragment shader compiled without
    * its mesh shader what its mesh twins compile from, and a fragment shader
    * with a dynamic feedback loop what its zs_self_dep twin compiles from. */
   const struct hk_border_source *sources[] = {border, obj->mesh_source,
                                               obj->fbl_source,
                                               obj->min_lod_source,
                                               obj->sparse_bda_source};
   for (unsigned i = 0; i < ARRAY_SIZE(sources); ++i) {
      if (!sources[i])
         continue;
      blob_write_uint8(blob, sources[i]->has_key);
      blob_write_bytes(blob, &sources[i]->key, sizeof(sources[i]->key));
      blob_write_uint32(blob, sources[i]->flags);
      blob_write_uint32(blob, sources[i]->next_stage_mask);
      blob_write_bytes(blob, &sources[i]->robustness,
                       sizeof(sources[i]->robustness));
      blob_write_uint32(blob, sources[i]->features);
      blob_write_uint32(blob, sources[i]->set_layout_count);
      blob_write_uint8(blob, sources[i]->static_set_mask);
      blob_write_uint32(blob, sources[i]->nir_size);
      if (sources[i]->nir_size)
         blob_write_bytes(blob, sources[i]->nir, sources[i]->nir_size);
   }

   if (obj->byte_stencil) {
      blob_write_bytes(blob, &obj->byte_stencil->plan,
                       sizeof(obj->byte_stencil->plan));
      hk_shader_serialize(vk_dev, &obj->byte_stencil->shader, blob);
   }

   if (obj->stencil_2d) {
      blob_write_bytes(blob, &obj->stencil_2d->plan,
                       sizeof(obj->stencil_2d->plan));
      hk_shader_serialize(vk_dev, &obj->stencil_2d->shader, blob);
      const struct hk_compute_pair_producer *fused = obj->stencil_2d->sobel_nms;
      blob_write_uint8(blob, fused != NULL);
      if (fused)
         hk_shader_serialize(vk_dev, fused->variants[0].shader, blob);
   }

   if (obj->compute_opt) {
      blob_write_bytes(blob, &obj->compute_opt->plan,
                       sizeof(obj->compute_opt->plan));
      hk_shader_serialize(vk_dev, &obj->compute_opt->shader, blob);
   }

   if (sample_lr) {
      blob_write_bytes(blob, &src->lr_info, sizeof(src->lr_info));
      blob_write_uint32(blob, src->lr_nir_size);
      blob_write_bytes(blob, src->lr_nir, src->lr_nir_size);
   }

   if (local_read) {
      hk_foreach_variant(obj, shader) {
         const unsigned i = shader - obj->variants;
         const bool ready =
            src ? (p_atomic_read(&src->ready_mask) & BITFIELD_BIT(i))
                : shader->compiled;
         const uint32_t size =
            ready && shader->local_read_nir ? shader->local_read_nir_size : 0;
         blob_write_uint32(blob, size);
         if (size) {
            blob_write_bytes(blob, shader->local_read_nir, size);
            blob_write_bytes(blob, &shader->local_read_key,
                             sizeof(shader->local_read_key));
            blob_write_bytes(blob, &shader->local_read,
                             sizeof(shader->local_read));
            blob_write_bytes(blob, &shader->local_read_meta,
                             sizeof(shader->local_read_meta));
         }
      }
   }

   if (preamble_nir) {
      hk_foreach_variant(obj, shader) {
         const unsigned i = shader - obj->variants;
         const bool ready =
            src ? (p_atomic_read(&src->ready_mask) & BITFIELD_BIT(i))
                : shader->compiled;
         const uint32_t size =
            ready && shader->preamble_nir ? shader->preamble_nir_size : 0;
         blob_write_uint32(blob, size);
         if (size)
            blob_write_bytes(blob, shader->preamble_nir, size);
      }
   }
   return !blob->out_of_memory;
}

struct hk_shader *
hk_shader_get_preamble_cs(struct hk_device *dev, struct hk_shader *vs)
{
   if (!vs || !vs->preamble_nir || !vs->b.info.agx3_preamble_hoistable ||
       !agx_chip_native_or_m5(dev->dev.chip) || dev->dev.chip == AGX_CHIP_G18G)
      return NULL;

   if (p_atomic_read(&vs->preamble_cs_attempted))
      return p_atomic_read(&vs->preamble_cs);

   simple_mtx_lock(&vs->linked.lock);
   if (vs->preamble_cs_attempted) {
      struct hk_shader *cached = vs->preamble_cs;
      simple_mtx_unlock(&vs->linked.lock);
      return cached;
   }

   struct hk_shader *cs = NULL;
   nir_shader *nir = hk_deserialize_nested_nir(
      NULL, vs->preamble_nir, vs->preamble_nir_size, MESA_SHADER_COMPUTE);
   if (nir) {
      cs = calloc(1, sizeof(*cs));
      if (cs) {
         struct agx_shader_key cs_key = {
            .dev = agx_gather_device_key(&dev->dev),
            .reserved_preamble = AGX_ABI_AGX3_PRECOMP_ARG_HALFS + 8,
            .no_preamble = true,
         };
         if (agx_compile_shader_nir(nir, &cs_key, &cs->b)) {
            cs->info.stage = MESA_SHADER_COMPUTE;
            cs->code_ptr = cs->b.binary;
            cs->code_size = cs->b.info.binary_size;
            if (hk_init_link_ht(cs, MESA_SHADER_COMPUTE) == VK_SUCCESS) {
               if (hk_upload_shader(dev, cs) == VK_SUCCESS &&
                   cs->only_linked && cs->only_linked->b.bo &&
                   cs->only_linked->b.bo->va && cs->only_linked->b.size > 0 &&
                   cs->b.info.agx3_staging_known && !cs->b.info.has_preamble &&
                   (!cs->b.info.rodata.size_16 || (cs->bo && cs->bo->va))) {
                  cs->compiled = true;
               } else {
                  hk_shader_destroy(dev, cs, true);
                  free(cs);
                  cs = NULL;
               }
            } else {
               free(cs->b.binary);
               free(cs);
               cs = NULL;
            }
         } else {
            free(cs);
            cs = NULL;
         }
      }
   }
   ralloc_free(nir);

   p_atomic_set(&vs->preamble_cs, cs);
   p_atomic_set(&vs->preamble_cs_attempted, true);
   simple_mtx_unlock(&vs->linked.lock);
   return cs;
}

static VkResult
hk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props)
   {
      props->stages = mesa_to_vk_shader_stage(obj->vk.stage);
      props->subgroupSize = 32;
      VK_COPY_STR(props->name, _mesa_shader_stage_to_string(obj->vk.stage));
      VK_PRINT_STR(props->description, "%s shader",
                   _mesa_shader_stage_to_string(obj->vk.stage));
   }

   return vk_outarray_status(&out);
}

static VkResult
hk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out, statistics,
                          statistic_count);

   assert(executable_index == 0);

   /* TODO: find a sane way to report multiple variants and have that play nice
    * with zink.
    */
   struct hk_shader *shader = hk_any_variant(obj);
   vk_add_agx2_stats(out, &shader->b.info.stats);
   return vk_outarray_status(&out);
}

static bool
write_ir_text(VkPipelineExecutableInternalRepresentationKHR *ir,
              const char *data)
{
   ir->isText = VK_TRUE;

   size_t data_len = strlen(data) + 1;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   strncpy(ir->pData, data, ir->dataSize);
   if (ir->dataSize < data_len)
      return false;

   ir->dataSize = data_len;
   return true;
}

static VkResult
hk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR, out,
                          internal_representations,
                          internal_representation_count);
   bool incomplete_text = false;

   assert(executable_index == 0);

   /* TODO */
#if 0
   vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
      VK_COPY_STR(ir->name, "AGX assembly");
      VK_COPY_STR(ir->description, "AGX assembly");
      if (!write_ir_text(ir, TODO))
         incomplete_text = true;
   }
#endif

   return incomplete_text ? VK_INCOMPLETE : vk_outarray_status(&out);
}

static const struct vk_shader_ops hk_shader_ops = {
   .destroy = hk_api_shader_destroy,
   .serialize = hk_api_shader_serialize,
   .get_executable_properties = hk_shader_get_executable_properties,
   .get_executable_statistics = hk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      hk_shader_get_executable_internal_representations,
};

const struct vk_device_shader_ops hk_device_shader_ops = {
   .get_nir_options = hk_get_nir_options,
   .get_spirv_options = hk_get_spirv_options,
   .preprocess_nir = hk_preprocess_nir,
   .hash_state = hk_hash_graphics_state,
   .compile = hk_compile_shaders,
   .deserialize = hk_deserialize_api_shader,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = hk_cmd_bind_shaders,
};

/*
 * A refused graphics pipeline is invisible.  vkCreateGraphicsPipelines hands
 * the application a bare VkResult; the application drops every draw that
 * would have used the pipeline, the frame comes out blank, and nothing in the
 * log says which pipeline died.  That is exactly how one unsupported pipeline
 * shape hides inside a page whose other pipelines render.
 *
 * Only one refusal inside this driver is reachable from pipeline creation --
 * the AGX3 packer in hk_compile_nir(), which names the stage it could not
 * encode -- so a -8 with no packer line is not this driver refusing at all.
 * Making that distinction requires the driver to say something on *every*
 * failure, so wrap the common entrypoint and print the refused pipeline's
 * shape: its index, its stages and their SPIR-V sizes, its create flags and
 * graphics-pipeline-library subset, its dynamic state, and the fixed-function
 * state a chip gate can plausibly reject.  Nothing is printed on success.
 */
struct hk_pipeline_strbuf {
   char data[512];
   size_t len;
};

static void PRINTFLIKE(2, 3)
hk_pipeline_strbuf_appendf(struct hk_pipeline_strbuf *b, const char *fmt, ...)
{
   if (b->len + 1 >= sizeof(b->data))
      return;

   va_list ap;
   va_start(ap, fmt);
   int n = vsnprintf(b->data + b->len, sizeof(b->data) - b->len, fmt, ap);
   va_end(ap);

   if (n > 0)
      b->len = MIN2(b->len + (size_t)n, sizeof(b->data) - 1);
}

static const char *
hk_shader_stage_bit_name(VkShaderStageFlagBits stage)
{
   switch (stage) {
   case VK_SHADER_STAGE_VERTEX_BIT:
      return "vs";
   case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      return "tcs";
   case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
      return "tes";
   case VK_SHADER_STAGE_GEOMETRY_BIT:
      return "gs";
   case VK_SHADER_STAGE_FRAGMENT_BIT:
      return "fs";
   case VK_SHADER_STAGE_TASK_BIT_EXT:
      return "task";
   case VK_SHADER_STAGE_MESH_BIT_EXT:
      return "mesh";
   default:
      return "unknown";
   }
}

static size_t
hk_pipeline_stage_spirv_size(const VkPipelineShaderStageCreateInfo *stage)
{
   if (stage->module != VK_NULL_HANDLE)
      return vk_shader_module_from_handle(stage->module)->size;

   /* VK_KHR_maintenance5 lets the SPIR-V ride in the stage's pNext with no
    * VkShaderModule at all. */
   const VkShaderModuleCreateInfo *inline_module =
      vk_find_struct_const(stage->pNext, SHADER_MODULE_CREATE_INFO);

   return inline_module ? inline_module->codeSize : 0;
}

static void
hk_log_refused_graphics_pipeline(const VkGraphicsPipelineCreateInfo *info,
                                 uint32_t index, uint32_t count,
                                 VkResult result)
{
   mesa_loge("hk: vkCreateGraphicsPipelines refused pipeline %u of %u: %s",
             index, count, vk_Result_to_str(result));

   const VkPipelineCreateFlags2KHR flags =
      vk_graphics_pipeline_create_flags(info);
   const VkGraphicsPipelineLibraryCreateInfoEXT *gpl = vk_find_struct_const(
      info->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
   const VkPipelineLibraryCreateInfoKHR *libs =
      vk_find_struct_const(info->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);

   mesa_loge("hk:   flags=0x%" PRIx64 " gpl_subset=0x%x linked_libraries=%u",
             (uint64_t)flags, gpl ? gpl->flags : 0u,
             libs ? libs->libraryCount : 0u);

   for (uint32_t s = 0; s < info->stageCount; s++) {
      const VkPipelineShaderStageCreateInfo *stage = &info->pStages[s];

      mesa_loge("hk:   stage %-4s entry \"%s\" spirv=%zu bytes flags=0x%x",
                hk_shader_stage_bit_name(stage->stage),
                stage->pName ? stage->pName : "(null)",
                hk_pipeline_stage_spirv_size(stage), stage->flags);
   }

   if (info->pDynamicState) {
      struct hk_pipeline_strbuf dyn = {0};

      for (uint32_t d = 0; d < info->pDynamicState->dynamicStateCount; d++) {
         hk_pipeline_strbuf_appendf(
            &dyn, "%s%s", d ? " " : "",
            vk_DynamicState_to_str(info->pDynamicState->pDynamicStates[d]));
      }

      mesa_loge("hk:   dynamic(%u): %s",
                info->pDynamicState->dynamicStateCount, dyn.data);
   } else {
      mesa_loge("hk:   dynamic(0): all state static");
   }

   if (info->pInputAssemblyState) {
      mesa_loge("hk:   ia: topology=%u restart=%u",
                info->pInputAssemblyState->topology,
                info->pInputAssemblyState->primitiveRestartEnable);
   }

   if (info->pVertexInputState) {
      mesa_loge("hk:   vi: bindings=%u attributes=%u",
                info->pVertexInputState->vertexBindingDescriptionCount,
                info->pVertexInputState->vertexAttributeDescriptionCount);
   }

   if (info->pTessellationState) {
      mesa_loge("hk:   tess: patch_control_points=%u",
                info->pTessellationState->patchControlPoints);
   }

   if (info->pViewportState) {
      mesa_loge("hk:   vp: viewports=%u scissors=%u",
                info->pViewportState->viewportCount,
                info->pViewportState->scissorCount);
   }

   if (info->pRasterizationState) {
      const VkPipelineRasterizationStateCreateInfo *rs =
         info->pRasterizationState;

      mesa_loge("hk:   rs: discard=%u polygon=%u cull=0x%x front=%u "
                "depth_clamp=%u depth_bias=%u line_width=%f",
                rs->rasterizerDiscardEnable, rs->polygonMode, rs->cullMode,
                rs->frontFace, rs->depthClampEnable, rs->depthBiasEnable,
                rs->lineWidth);
   }

   if (info->pMultisampleState) {
      const VkPipelineMultisampleStateCreateInfo *ms = info->pMultisampleState;

      mesa_loge("hk:   ms: samples=%u sample_shading=%u min=%f "
                "sample_mask=0x%x alpha_to_coverage=%u alpha_to_one=%u",
                ms->rasterizationSamples, ms->sampleShadingEnable,
                ms->minSampleShading,
                ms->pSampleMask ? ms->pSampleMask[0] : 0xffffffffu,
                ms->alphaToCoverageEnable, ms->alphaToOneEnable);
   }

   if (info->pDepthStencilState) {
      const VkPipelineDepthStencilStateCreateInfo *ds =
         info->pDepthStencilState;

      mesa_loge("hk:   ds: test=%u write=%u op=%u bounds=%u stencil=%u",
                ds->depthTestEnable, ds->depthWriteEnable, ds->depthCompareOp,
                ds->depthBoundsTestEnable, ds->stencilTestEnable);
   }

   if (info->pColorBlendState) {
      const VkPipelineColorBlendStateCreateInfo *cb = info->pColorBlendState;
      struct hk_pipeline_strbuf att = {0};

      for (uint32_t a = 0; a < cb->attachmentCount && cb->pAttachments; a++) {
         hk_pipeline_strbuf_appendf(&att, "%s[%u]=en%u/mask%x",
                                    a ? " " : "", a,
                                    cb->pAttachments[a].blendEnable,
                                    cb->pAttachments[a].colorWriteMask);
      }

      mesa_loge("hk:   cb: logic_op=%u/%u attachments=%u %s",
                cb->logicOpEnable, cb->logicOp, cb->attachmentCount, att.data);
   }

   const VkPipelineRenderingCreateInfo *rendering =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);

   if (rendering) {
      struct hk_pipeline_strbuf colors = {0};

      for (uint32_t a = 0;
           a < rendering->colorAttachmentCount &&
           rendering->pColorAttachmentFormats;
           a++) {
         hk_pipeline_strbuf_appendf(
            &colors, "%s%s", a ? " " : "",
            vk_Format_to_str(rendering->pColorAttachmentFormats[a]));
      }

      mesa_loge("hk:   rendering: view_mask=0x%x color=%u [%s] depth=%s "
                "stencil=%s",
                rendering->viewMask, rendering->colorAttachmentCount,
                colors.data, vk_Format_to_str(rendering->depthAttachmentFormat),
                vk_Format_to_str(rendering->stencilAttachmentFormat));
   } else {
      mesa_loge("hk:   render_pass=%s subpass=%u",
                info->renderPass != VK_NULL_HANDLE ? "yes" : "none",
                info->subpass);
   }
}

static void
hk_prelink_promoted_graphics_pipeline(struct hk_device *dev,
                                      const VkGraphicsPipelineCreateInfo *info,
                                      VkPipeline pipeline_handle)
{
   if (!agx_chip_native_or_m5(dev->dev.chip) ||
       pipeline_handle == VK_NULL_HANDLE)
      return;

   VK_FROM_HANDLE(vk_pipeline, pipeline, pipeline_handle);
   struct vk_shader *vk_vs =
      vk_pipeline_get_shader(pipeline, MESA_SHADER_VERTEX);
   struct vk_shader *vk_tes =
      vk_pipeline_get_shader(pipeline, MESA_SHADER_TESS_EVAL);
   struct vk_shader *vk_gs =
      vk_pipeline_get_shader(pipeline, MESA_SHADER_GEOMETRY);
   struct vk_shader *vk_fs =
      vk_pipeline_get_shader(pipeline, MESA_SHADER_FRAGMENT);
   struct vk_shader *vk_task =
      vk_pipeline_get_shader(pipeline, MESA_SHADER_TASK);
   struct vk_shader *vk_mesh =
      vk_pipeline_get_shader(pipeline, MESA_SHADER_MESH);

   struct hk_api_shader *vs =
      vk_vs ? container_of(vk_vs, struct hk_api_shader, vk) : NULL;
   struct hk_api_shader *tes =
      vk_tes ? container_of(vk_tes, struct hk_api_shader, vk) : NULL;
   struct hk_api_shader *gs =
      vk_gs ? container_of(vk_gs, struct hk_api_shader, vk) : NULL;
   struct hk_api_shader *fs =
      vk_fs ? container_of(vk_fs, struct hk_api_shader, vk) : NULL;

   const bool need_vs = vs && p_atomic_read(&vs->prelink_pending);
   const bool need_fs = fs && p_atomic_read(&fs->prelink_pending);
   if (!need_vs && !need_fs)
      return;

   if ((vk_graphics_pipeline_create_flags(info) &
        VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) ||
       vk_find_struct_const(info->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR))
      return;

   const bool prelink_vs = need_vs && p_atomic_xchg(&vs->prelink_pending, 0);
   const bool prelink_fs = need_fs && p_atomic_xchg(&fs->prelink_pending, 0);
   if (!prelink_vs && !prelink_fs)
      return;

   struct vk_graphics_pipeline_all_state all_state;
   struct vk_graphics_pipeline_state state = {0};
   if (vk_graphics_pipeline_state_fill(&dev->vk, &state, info, NULL, NULL, 0,
                                       &all_state, NULL, 0, NULL) != VK_SUCCESS)
      return;

   if (prelink_vs) {
      const bool pre_raster_after_vs = tes || gs;
      hk_prelink_vertex(dev, vs, fs, &state, !pre_raster_after_vs,
                        pre_raster_after_vs);
   }
   if (prelink_fs) {
      const struct hk_shader *hw_vs = NULL;
      if (vs && !vk_task && !vk_mesh) {
         hw_vs = gs    ? &gs->variants[HK_GS_VARIANT_RAST]
                 : tes ? &tes->variants[HK_VS_VARIANT_HW]
                       : &vs->variants[HK_VS_VARIANT_HW];
      }
      hk_prelink_pipeline_fragment(dev, hw_vs, fs, &state);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache,
                           uint32_t createInfoCount,
                           const VkGraphicsPipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VkResult result = vk_common_CreateGraphicsPipelines(
      device, pipelineCache, createInfoCount, pCreateInfos, pAllocator,
      pPipelines);

   /* Prelink any freshly promoted emulation twins on this pipeline-creation
    * thread so G17P/M5 inline-blend programs do not compile on the draw path. */
   for (uint32_t i = 0; i < createInfoCount; ++i)
      hk_prelink_promoted_graphics_pipeline(dev, &pCreateInfos[i], pPipelines[i]);

   /* VK_PIPELINE_COMPILE_REQUIRED is the answer the application asked for
    * with VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, not a
    * refusal. */
   if (result == VK_SUCCESS || result == VK_PIPELINE_COMPILE_REQUIRED ||
       createInfoCount == 0)
      return result;

   /* vk_common_CreateGraphicsPipelines() zeroes pPipelines up front and
    * returns on the first hard failure, so the first null handle names the
    * pipeline that was refused. */
   uint32_t failed = 0;
   while (failed + 1 < createInfoCount && pPipelines[failed] != VK_NULL_HANDLE)
      failed++;

   hk_log_refused_graphics_pipeline(&pCreateInfos[failed], failed,
                                    createInfoCount, result);
   return result;
}

/*
 * The compute entrypoint has the same blind spot, and a translation layer's
 * internal compute pipelines (format conversion, mip generation, blits) fail
 * the same way: the operation silently does nothing and the frame is wrong
 * somewhere else entirely.
 */
VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateComputePipelines(VkDevice device, VkPipelineCache pipelineCache,
                          uint32_t createInfoCount,
                          const VkComputePipelineCreateInfo *pCreateInfos,
                          const VkAllocationCallbacks *pAllocator,
                          VkPipeline *pPipelines)
{
   VkResult result = vk_common_CreateComputePipelines(
      device, pipelineCache, createInfoCount, pCreateInfos, pAllocator,
      pPipelines);

   if (result == VK_SUCCESS || result == VK_PIPELINE_COMPILE_REQUIRED ||
       createInfoCount == 0)
      return result;

   uint32_t failed = 0;
   while (failed + 1 < createInfoCount && pPipelines[failed] != VK_NULL_HANDLE)
      failed++;

   const VkComputePipelineCreateInfo *info = &pCreateInfos[failed];
   mesa_loge("hk: vkCreateComputePipelines refused pipeline %u of %u: %s",
             failed, createInfoCount, vk_Result_to_str(result));
   mesa_loge("hk:   flags=0x%x stage entry \"%s\" spirv=%zu bytes "
             "stage_flags=0x%x",
             info->flags, info->stage.pName ? info->stage.pName : "(null)",
             hk_pipeline_stage_spirv_size(&info->stage), info->stage.flags);
   return result;
}

struct hk_linked_shader *
hk_fast_link(struct hk_device *dev, bool fragment, struct hk_shader *main,
             struct agx_shader_part *prolog, struct agx_shader_part *epilog,
             unsigned nr_samples_shaded)
{
   return hk_fast_link_part(dev, fragment, main, NULL, prolog, epilog,
                            nr_samples_shaded, NULL);
}

struct hk_linked_shader *
hk_fast_link_vertex(struct hk_device *dev, struct hk_shader *main,
                    struct agx_shader_part *prolog, uint64_t flat,
                    uint64_t linear)
{
   uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
   const bool relocatable = main->info.uvs.relocatable;
   if (relocatable)
      agx_uvs_relocation_map(&main->info.uvs, flat, linear, map);

   return hk_fast_link_part(dev, false, main, NULL, prolog, NULL, 0,
                            relocatable ? map : NULL);
}

struct hk_uvs_fs_key {
   uint64_t flat, linear;
};
DERIVE_HASH_TABLE(hk_uvs_fs_key);

struct hk_linked_shader *
hk_only_linked_for_fs(struct hk_device *dev, struct hk_shader *shader,
                      uint64_t flat, uint64_t linear)
{
   const uint64_t written = shader->info.uvs.written;
   const struct hk_uvs_fs_key key = {flat & written, linear & written};

   /* only_linked itself places the varyings for no flat or linear input. */
   if (!shader->info.uvs.relocatable || (!key.flat && !key.linear))
      return shader->only_linked;

   struct hk_linked_shader *linked = NULL;
   simple_mtx_lock(&shader->linked.lock);
   if (!shader->uvs_linked)
      shader->uvs_linked = hk_uvs_fs_key_table_create(NULL);

   struct hash_entry *ent =
      shader->uvs_linked ? _mesa_hash_table_search(shader->uvs_linked, &key)
                         : NULL;
   if (ent) {
      linked = ent->data;
   } else if (shader->uvs_linked) {
      struct hk_uvs_fs_key *clone =
         ralloc_memdup(shader->uvs_linked, &key, sizeof(key));
      linked = clone ? hk_fast_link_vertex(dev, shader, NULL, key.flat,
                                           key.linear)
                     : NULL;
      if (linked)
         _mesa_hash_table_insert(shader->uvs_linked, clone, linked);
      else
         ralloc_free(clone);
   }
   simple_mtx_unlock(&shader->linked.lock);
   return linked;
}

/* Prove the complete new loader before exposing a specialized executable.
 * The only external inputs are the original root and the new program's own
 * constant pool; every imported uniform half must be covered by those ranges. */
static bool
hk_m5_fragment_variant_preflight(struct hk_device *dev,
                                 const struct hk_shader *s,
                                 const struct hk_linked_shader *linked,
                                 const struct agx_fs_epilog_key *key)
{
   if (!s->info.agx3_uses_root || s->info.set_count ||
       s->info.agx3_root_uniform != AGX_ABI_FUNI_ROOT ||
       s->b.info.agx3_uniform_dma_count)
      return false;

   struct agx3_ioto_uniform_range ranges[2];
   size_t count = 1;
   if (!hk_agx3_g17p_root_range(AGX_ABI_FUNI_ROOT, 0,
                                 dev->dev.shader_base + 0x10000,
                                 hk_shader_root_size(s), &ranges[0]))
      return false;
   if (s->b.info.rodata.size_16) {
      const struct agx_rodata *rodata = &s->b.info.rodata;
      if (!hk_agx3_g17p_rodata_range(rodata->base_uniform, rodata->size_16,
                                      hk_shader_code_va(s), rodata->offset,
                                      s->b.info.binary_size, &ranges[count]))
         return false;
      count++;
   }
   for (unsigned half = 0; half < AGX3_CPROG_INPUT_HALVES; ++half) {
      if (!(s->b.info.agx3_preamble_inputs.halves[half / 64] & BITFIELD64_BIT(half % 64)))
         continue;
      bool covered = false;
      for (unsigned i = 0; i < count; ++i)
         covered |= half >= ranges[i].start_halfs &&
                    half - ranges[i].start_halfs < ranges[i].size_halfs;
      if (!covered)
         return false;
   }

   const struct agx_tilebuffer_layout tib = key->native_imageblock
      ? agx_build_tilebuffer_layout_resident(key->rt_formats, 8, 1, true,
           key->max_sample_size_B, key->max_bytes_per_tile,
           key->max_samples_per_tile, key->resident_mask)
      : agx_build_tilebuffer_layout_with_limits(key->rt_formats, 8, 1, true,
           key->max_sample_size_B, key->max_bytes_per_tile,
           key->max_samples_per_tile);
   const uint32_t pass = linked->b.fragment_control.opaque[0] >> 29;
   struct hk_agx3_g17p_graphics_program_desc desc = {
      .usc_clusters = dev->dev.params.num_clusters_total,
      .program_va = dev->dev.shader_base + 0x20000,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges, .uniform_range_count = count,
      .shader_binary_size = linked->b.size,
      .scratch_size = MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size),
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .fragment = true,
      .writes_sample_mask = pass == AGX_PASS_TYPE_PUNCH_THROUGH ||
                           pass == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH,
      .colour_classes = linked->b.g17p_colour_classes,
      .imageblock = { .sample_size_B = tib.sample_size_B, .nr_samples = 1,
                      .tile_size_px = tib.tile_size },
      .patchable = true,
      .cprog_inputs = &s->b.info.agx3_preamble_inputs,
   };
   if (!hk_agx3_g17p_constant_program_from_binary(s->code_ptr, s->code_size,
          s->b.info.preamble_offset, s->b.info.preamble_size, hk_shader_code_va(s),
          s->b.info.binary_size, &desc.constant_program))
      return false;
   desc.constant_program.request_prelude = s->b.info.agx3_preamble_uniform_inputs;
   struct agx3_g17p_graphics_program_template *program = malloc(sizeof(*program));
   if (!program)
      return false;
   bool valid = hk_agx3_g17p_graphics_program_template_generate(dev->dev.chip, &desc, program);
   free(program);
   return valid;
}

struct hk_linked_shader *
hk_fast_link_fragment_variant(struct hk_device *dev,
                              const struct hk_shader *source,
                              const struct agx_shader_part *part,
                              const struct agx_fs_epilog_key *key)
{
   if (!part || !part->binary || !part->info.binary_size ||
       part->info.preamble_offset > part->info.binary_size ||
       part->info.preamble_size > part->info.binary_size - part->info.preamble_offset ||
       !agx_chip_g17_m5(dev->dev.chip) ||
       !hk_g17p_native_cprog_qualified(&part->info))
      return NULL;

   struct hk_shader *variant = rzalloc(NULL, struct hk_shader);
   if (!variant)
      return NULL;
   /* Only original constant-offset push loads are retained, and the epilog
    * admits no external loads. Hoisting cannot add a root access class. The
    * new constant pool and input layout belong to part->info below. */
   variant->info = source->info;
   variant->b = *part;
   variant->b.binary = NULL;
   variant->code_size = part->info.binary_size;
   variant->compiled = true;
   variant->bo = hk_code_alloc(dev, variant->code_size, &variant->bo_offset);
   if (!variant->bo)
      goto fail;
   uint8_t *bo_code = (uint8_t *)agx_bo_map(variant->bo) + variant->bo_offset;
   memcpy(bo_code, part->binary, variant->code_size);
   agx_bo_assert_range(variant->bo, variant->bo_offset, variant->code_size);
   variant->code_ptr = bo_code;
   variant->b.binary = bo_code;
   variant->code_is_bo_mapped = true;
   variant->preamble_addr = hk_shader_code_va(variant) + part->info.preamble_offset;
   struct hk_linked_shader *linked = hk_fast_link(dev, true, variant, NULL, NULL, 0);
   if (!linked)
      goto fail;
   linked->variant_source = variant;
   ralloc_steal(linked, variant);
   if (!hk_m5_fragment_variant_preflight(dev, variant, linked, key)) {
      hk_destroy_linked_shader(dev, linked);
      return NULL;
   }
   if (agx_get_compiler_debug() & AGX_DBG_SHADERDB)
      fprintf(stderr, "M5 uniform blend: selected preflighted variant\n");
   return linked;

fail:
   if (variant->bo)
      agx_bo_unreference(&dev->dev, variant->bo);
   ralloc_free(variant);
   return NULL;
}

struct hk_linked_shader *
hk_fast_link_part(struct hk_device *dev, bool fragment, struct hk_shader *main,
                  struct agx_shader_part *main_part,
                  struct agx_shader_part *prolog, struct agx_shader_part *epilog,
                  unsigned nr_samples_shaded, const uint8_t *uvs_map)
{
   struct hk_linked_shader *s = rzalloc(NULL, struct hk_linked_shader);
   if (!s)
      return NULL;
   if (!agx_fast_link(&s->b, &dev->dev, fragment,
                      main_part ? main_part : &main->b, prolog, epilog,
                      nr_samples_shaded, uvs_map)) {
      ralloc_free(s);
      return NULL;
   }

   if (fragment) {
      unsigned samplers = main->b.info.sampler_state_count;
      if (s->b.uses_txf)
         samplers = MAX2(samplers, 1);

      agx_pack(&s->fs_counts, FRAGMENT_SHADER_WORD_0, cfg) {
         cfg.cf_binding_count = s->b.cf.nr_bindings;
         cfg.uniform_register_count = main->b.info.push_count;
         cfg.preshader_register_count = main->b.info.nr_preamble_gprs;
         cfg.texture_state_register_count = main->b.info.texture_state_count;
         cfg.sampler_state_register_count =
            agx_translate_sampler_state_count(samplers, false);
      }

      bool gv_ok = s->b.cf.nr_bindings > 0;
      for (unsigned i = 0; gv_ok && i < s->b.cf.nr_bindings; ++i) {
         const struct agx_cf_binding *b = &s->b.cf.bindings[i];
         const bool user =
            (b->slot >= VARYING_SLOT_VAR0 && b->slot <= VARYING_SLOT_VAR31) ||
            b->slot == VARYING_SLOT_LAYER || b->slot == VARYING_SLOT_VIEWPORT ||
            b->slot == VARYING_SLOT_CLIP_DIST0 ||
            b->slot == VARYING_SLOT_CLIP_DIST1 ||
            b->slot == VARYING_SLOT_CULL_PRIMITIVE ||
            b->slot == VARYING_SLOT_CULL_PRIMITIVE + 1;
         if (!(b->slot == VARYING_SLOT_POS || user ||
               b->slot == VARYING_SLOT_PNTC ||
               b->slot == VARYING_SLOT_PRIMITIVE_ID)) {
            gv_ok = false;
            break;
         }
      }
      s->m5_cf_general_varyings_ok = gv_ok;
   }

   /* HAL200 consumes the joined Ioto program built at command-recording time.
    * The legacy USC list below is not part of that contract. */
   if (agx_chip_command_stream_generation(dev->dev.chip) !=
       AGX_CS_GENERATION_AGX2) {
      hk_g17p_prewarm_linked_compute_shader(dev, main, s);
      return s;
   }

   /* Now that we've linked, bake the USC words to bind this program */
   struct agx_usc_builder b = agx_usc_builder(s->usc.data, sizeof(s->usc.data));

   if (main && main->b.info.rodata.size_16) {
      agx_usc_immediates(&b, &main->b.info.rodata, hk_shader_code_va(main));
   }

   if (s->b.uses_txf)
      agx_usc_push_packed(&b, SAMPLER, dev->dev.txf_sampler);

   agx_usc_shared_non_fragment(&b, &main->b.info, 0);
   agx_usc_push_packed(&b, SHADER, s->b.shader);
   agx_usc_push_packed(&b, REGISTERS, s->b.regs);

   if (fragment)
      agx_usc_push_packed(&b, FRAGMENT_PROPERTIES, s->b.fragment_props);

   if (main && main->b.info.has_preamble) {
      agx_usc_pack(&b, PRESHADER, cfg) {
         cfg.code = agx_usc_addr(&dev->dev, main->preamble_addr);
      }
   } else {
      agx_usc_pack(&b, NO_PRESHADER, cfg)
         ;
   }

   s->usc.size = b.head - s->usc.data;
   return s;
}
