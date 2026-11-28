/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2023 Advanced Micro Devices, Inc.
 * Copyright 2018 Intel Corporation
 * SPDX-License-Identifier: MIT
 */
#include "hk_shader.h"
#include "util/u_debug.h"

#include "hk_nir_ray_tracing.h"
#include "hk_nir_forward_image_stores.h"
#include "hk_nir_widen_16bit_varyings.h"
#include "hk_nir_lower_robust_image.h"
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
#include "nir.h"
#include "nir_serialize.h"
#include "util/blob.h"
#include "nir_builder.h"

#include "agx_bo.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_native_descriptor.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_shader.h"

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

#include "asahi/compiler/agx_compile.h"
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

   uint8_t pad;
};

struct hk_shader_binary_cache_entry {
   uint8_t *binary;
   size_t binary_size;
   uint32_t binary_version;
   struct hk_api_shader *shader;

   /* Protected by hk_device::shader_binary_cache.lock.  The cache owns one
    * reference and each live API wrapper owns one. */
   uint32_t refcount;
};

static_assert(sizeof(struct hk_fs_key) == 4, "packed");

struct hk_vs_key {
   struct agx_velem_key attribs[32];
   bool skip_prolog;
   bool static_strides;
   bool kill_psiz;
   bool pad[1];
};
static_assert(sizeof(struct hk_vs_key) == 260, "packed");

union hk_key {
   struct hk_vs_key vs;
   struct hk_fs_key fs;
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
         rs->storage_buffers, rs->null_storage_buffer_descriptor),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = hk_ubo_addr_format(rs->uniform_buffers),
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = HK_MIN_SSBO_ALIGNMENT,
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

   __auto_type _ao229 = nir_channel(&b, nir_load_frag_coord(&b), 2);
   __auto_type _ao230 = nir_imm_int(&b, 0);
   nir_store_output(
      &b, _ao229, _ao230,
      .base = 0, .write_mask = 0x1, .component = 0,
      .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DEPTH, .num_slots = 1});

   nir->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
}

void
hk_preprocess_nir_internal(struct vk_physical_device *vk_pdev, nir_shader *nir)
{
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
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      struct nir_lower_sysvals_to_varyings_options sysvals_opts = {
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };

      nir_lower_sysvals_to_varyings(nir, &sysvals_opts);

   }

   NIR_PASS(_, nir, nir_lower_system_values);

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
   if (((struct hk_physical_device *)vk_pdev)->dev.chip == AGX_CHIP_G17P) {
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

   /* Optimize but allow copies because we haven't lowered them yet */
   if (((struct hk_physical_device *)vk_pdev)->dev.chip == AGX_CHIP_G17P)
      agx_preprocess_nir_g17p(nir);
   else if (((struct hk_physical_device *)vk_pdev)->dev.chip == AGX_CHIP_G18G)
      agx_preprocess_nir_g18g(nir);
   else
      agx_preprocess_nir(nir);

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_var_copies);
}

static void
hk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   hk_preprocess_nir_internal(vk_pdev, nir);
   nir_lower_compute_system_values_options csv_options = {
      .has_base_workgroup_id = true,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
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
   if (chip == AGX_CHIP_G17P && state->ms != NULL &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES))
      key->g17p_samples = state->ms->rasterization_samples;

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
};

/* What a dynamic-sample-count G17P fragment shader needs to compile its
 * multisample variants later: its NIR before any sample lowering and the
 * inputs of hk_compile_nir(). */
struct hk_fs_sample_source {
   simple_mtx_t lock;
   void *nir;
   size_t nir_size;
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

static enum hk_feature_key
hk_make_feature_key(const struct vk_features *feats)
{
   if (!feats)
      return HK_FEAT_CUSTOM_BORDER;

   return (feats->customBorderColors ? HK_FEAT_CUSTOM_BORDER : 0) |
          (feats->descriptorBindingSampledImageUpdateAfterBind
              ? HK_FEAT_SAMPLED_IMAGE_UPDATE_AFTER_BIND
              : 0) |
          (feats->robustBufferAccess ? HK_FEAT_ROBUST_BUFFER_ACCESS : 0) |
          (feats->robustBufferAccess2 ? HK_FEAT_ROBUST_BUFFER_ACCESS_2 : 0) |
          (feats->pipelineRobustness ? HK_FEAT_PIPELINE_ROBUSTNESS : 0);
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
   }

   if (state && (stages & VK_SHADER_STAGE_FRAGMENT_BIT)) {
      struct hk_fs_key key;
      hk_populate_fs_key(&key, state,
                         container_of(device, struct hk_physical_device, vk)
                            ->dev.chip);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   }

   if (state &&
       (stages & (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                  VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                  VK_SHADER_STAGE_GEOMETRY_BIT))) {
      const bool is_multiview = state->mv->view_mask != 0;
      _mesa_blake3_update(&blake3_ctx, &is_multiview, sizeof(is_multiview));
   }

   /* G17P removes user varyings from fragmentless pipelines, so the same
    * pre-rasterization shader compiles differently for a library. */
   if (((struct hk_physical_device *)device)->dev.chip == AGX_CHIP_G17P &&
       !(stages & VK_SHADER_STAGE_FRAGMENT_BIT)) {
      const bool no_fragment_shader = hk_pipeline_has_no_fragment_shader(state);
      _mesa_blake3_update(&blake3_ctx, &no_fragment_shader,
                          sizeof(no_fragment_shader));
   }

   enum hk_feature_key feature_key = hk_make_feature_key(features);
   _mesa_blake3_update(&blake3_ctx, &feature_key, sizeof(feature_key));

   /* Whether G17P shaders compile the custom-border emulation in
    * (hk_compile_shader_impl): a cached shader was compiled the same way. */
   struct hk_physical_device *pdev =
      container_of(device, struct hk_physical_device, vk);
   if (agx_native_graphics(&pdev->dev)) {
      const uint32_t border = p_atomic_read(&pdev->border_emulation);
      _mesa_blake3_update(&blake3_ctx, &border, sizeof(border));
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
      __auto_type _ao202 = nir_uge(b, bound, offs);
      __auto_type _ao203 = nir_imm_zero(b, data->num_components, data->bit_size);
      return nir_bcsel(b, _ao202, data,
                       _ao203);
   }
}

static bool
is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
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

   /* TODO: handle also the iadd(amul) pattern, this is important */

   /* Otherwise bounds check in bytes */
   nir_def *sat_offset = nir_umin_imm(b, offset, UINT32_MAX - (load_size - 1));
   return nir_ult(b, nir_iadd_imm(b, sat_offset, load_size - 1), bound);
}

static nir_def *
bound_offset(nir_builder *b, nir_def *valid, nir_scalar offset)
{
   /* If we can, clamp the source of an amul instead of the result, to remain
    * compatible with the hardware address mode.
    */
   if (is_op(offset, nir_op_amul)) {
      nir_scalar srcs[] = {
         nir_scalar_chase_alu_src(offset, 0),
         nir_scalar_chase_alu_src(offset, 1),
      };
      unsigned i = nir_scalar_is_const(srcs[0]) ? 1 : 0;
      nir_def *x = nir_mov_scalar(b, srcs[i]);
      nir_def *y = nir_mov_scalar(b, srcs[1 - i]);

      return nir_amul(b, nir_bcsel(b, valid, x, nir_imm_int(b, 0)), y);
   }

   /* Similar case for when there's an addition (chain) in the way */
   if (is_op(offset, nir_op_iadd)) {
      nir_scalar x = nir_scalar_chase_alu_src(offset, 0);
      nir_scalar y = nir_scalar_chase_alu_src(offset, 1);

      if (is_op(x, nir_op_amul) || is_op(y, nir_op_amul)) {
         return nir_iadd(b, bound_offset(b, valid, x),
                         bound_offset(b, valid, y));
      }
   }

   nir_def *def = nir_mov_scalar(b, offset);

   /* If the offset fits within the zero page, clamping is pointless */
   if (nir_scalar_is_const(offset) &&
       (nir_scalar_as_uint(offset) + 16) < AGX_ZERO_PAGE_SIZE)
      return def;

   /* Otherwise, fallback on clamping the offset */
   return nir_bcsel(b, valid, def, nir_imm_int(b, 0));
}

static void
lower_load_global_bounded(nir_builder *b, nir_intrinsic_instr *intr)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = intr->src[0].ssa;
   nir_def *offset = intr->src[1].ssa;

   /* Bounds check compatibly with the hardware address mode */
   nir_def *valid = check_in_bounds(b, intr);
   base = nir_bcsel(b, valid, base, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   offset = bound_offset(b, valid, nir_scalar_resolved(offset, 0));

   enum gl_access_qualifier access = nir_intrinsic_access(intr);

   if (intr->intrinsic == nir_intrinsic_load_global_constant_bounded) {
      access |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
   }

   nir_def *val = nir_load_global(
      b, intr->def.num_components, intr->def.bit_size,
      nir_iadd(b, base, nir_u2u64(b, offset)),
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr), .access = access);

   nir_def_replace(&intr->def, val);
}

static bool
lower_load_global_constant_offset_instr(nir_builder *b,
                                        nir_intrinsic_instr *intrin, void *data)
{
   bool *has_soft_fault = data;

   if (intrin->intrinsic == nir_intrinsic_load_global_bounded ||
       (intrin->intrinsic == nir_intrinsic_load_global_constant_bounded &&
        !(*has_soft_fault))) {

      lower_load_global_bounded(b, intrin);
      return true;
   }

   if (intrin->intrinsic != nir_intrinsic_load_global_constant_offset &&
       intrin->intrinsic != nir_intrinsic_load_global_constant_bounded)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *base_addr = intrin->src[0].ssa;
   nir_def *offset = intrin->src[1].ssa;
   nir_def *bound = NULL;

   unsigned bit_size = intrin->def.bit_size;
   assert(bit_size >= 8 && bit_size % 8 == 0);
   unsigned byte_size = bit_size / 8;
   unsigned load_size = byte_size * intrin->num_components;

   if (intrin->intrinsic == nir_intrinsic_load_global_constant_bounded) {
      bound = intrin->src[2].ssa;
   }

   unsigned align_mul = nir_intrinsic_align_mul(intrin);
   unsigned align_offset = nir_intrinsic_align_offset(intrin);

   nir_def *val = nir_load_global_constant(
      b, intrin->def.num_components, intrin->def.bit_size,
      nir_iadd(b, base_addr, nir_u2u64(b, offset)), .align_mul = align_mul,
      .align_offset = align_offset, .access = nir_intrinsic_access(intrin));

   if (intrin->intrinsic == nir_intrinsic_load_global_constant_bounded) {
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
         /* Saturation makes a wrapping address fail the unsigned check. */
         offset = nir_uadd_sat(b, offset, nir_imm_int(b, load_size));
         val = bounds_check(b, val, offset, bound);
      }
   }

   nir_def_replace(&intrin->def, val);
   return true;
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
lookup_packed_ycbcr_sampler(nir_tex_instr *tex, const void *state)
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
   const struct hk_sampler *sampler = lookup_ycbcr_sampler(
      state, var->data.descriptor_set, var->data.binding, index);
   return sampler && hk_packed_ycbcr_bits(sampler->ycbcr.format) ? sampler : NULL;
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
   __auto_type _ao196 = nir_imax(b, x, nir_imm_int(b, 0));
   __auto_type _ao197 = nir_iadd_imm(b, nir_channel(b, word_size, 0), -1);
   x = nir_imin(b, _ao196,
                  _ao197);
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
   __auto_type _ao200 = nir_imul_imm(b, nir_channel(b, word_size, 0), 2);
   __auto_type _ao201 = nir_channel(b, word_size, 1);
   nir_def *size = nir_vec2(b, _ao200,
                             _ao201);
   nir_def *coord = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
   __auto_type _ao163 = nir_channels(b, coord, 3);
   __auto_type _ao164 = nir_i2f32(b, size);
   nir_def *ij = nir_f2i32(b, nir_ffloor(b,
      nir_fmul(b, _ao163, _ao164)));
   __auto_type _ao175 = nir_imax(b, ij, nir_imm_int(b, 0));
   __auto_type _ao176 = nir_iadd_imm(b, size, -1);
   ij = nir_imin(b, _ao175, _ao176);
   nir_def *i = nir_channel(b, ij, 0), *j = nir_channel(b, ij, 1);
   nir_def *layer = NULL;
   if (tex->is_array) {
      layer = nir_f2i32(b, nir_fround_even(b, nir_channel(b, coord, 2)));
      __auto_type _ao208 = nir_imax(b, layer, nir_imm_int(b, 0));
      __auto_type _ao209 = nir_iadd_imm(b, nir_channel(b, word_size, 2), -1);
      layer = nir_imin(b, _ao208,
                         _ao209);
   }
   nir_def *word_x = nir_ishr_imm(b, i, 1);
   nir_def *word = packed_ycbcr_word(b, tex, word_x, j, layer, word_size);
   __auto_type _ao212 = nir_ine_imm(b, nir_iand_imm(b, i, 1), 0);
   __auto_type _ao213 = nir_channel(b, word, first ? 2 : 3);
   __auto_type _ao214 = nir_channel(b, word, first ? 0 : 1);
   nir_def *y = nir_bcsel(b, _ao212,
      _ao213, _ao214);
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
         __auto_type _ao161 = nir_fdot(b, dx, dx);
         __auto_type _ao162 = nir_fdot(b, dy, dy);
         lod = nir_ffma_imm12(
            b,
            nir_flog2(b, nir_fmax(b, _ao161, _ao162)),
            0.5, sampler->mip_lod_bias);
      } else {
         lod = nir_get_texture_lod(b, tex);
         if (tex->op == nir_texop_txb)
            lod = nir_fadd(
               b, lod,
               tex->src[nir_tex_instr_src_index(tex, nir_tex_src_bias)].src.ssa);
      }
      __auto_type _ao224 = nir_fle_imm(b, lod, 0.0);
      __auto_type _ao225 = nir_imm_bool(b, sampler->mag_filter == VK_FILTER_LINEAR);
      __auto_type _ao226 = nir_imm_bool(b, sampler->min_filter == VK_FILTER_LINEAR);
      linear =
         nir_bcsel(b, _ao224,
                   _ao225,
                   _ao226);
   }

   nir_def *pos = nir_bcsel(b, linear, nir_fadd_imm(b, uv, -0.5), uv);
   nir_def *base = nir_ffloor(b, pos);
   __auto_type _ao169 = nir_ffract(b, pos);
   __auto_type _ao170 = nir_imm_vec2(b, 0, 0);
   nir_def *weight =
      nir_bcsel(b, linear, _ao169, _ao170);
   nir_def *taps[4];
   for (unsigned tap = 0; tap < 4; ++tap) {
      nir_def *xy = nir_fadd(b, base, nir_imm_vec2(b, tap & 1, tap >> 1));
      __auto_type _ao182 = nir_fmax(b, xy, nir_imm_float(b, 0));
      __auto_type _ao183 = nir_fadd_imm(b, size, -1);
      xy = nir_fmin(b, _ao182,
                    _ao183);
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
   __auto_type _ao192 = nir_flrp(b, taps[0], taps[1], x);
   __auto_type _ao193 = nir_flrp(b, taps[2], taps[3], x);
   nir_def *result = nir_flrp(b, _ao192,
                              _ao193, y);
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
   __auto_type _ao165 = nir_channels(b, coord, 3);
   __auto_type _ao166 = nir_i2f32(b, size);
   nir_def *pos = nir_fadd_imm(
      b, nir_fmul(b, _ao165, _ao166), -0.5);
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
      __auto_type _ao204 = nir_imax(b, layer, nir_imm_int(b, 0));
      __auto_type _ao205 = nir_iadd_imm(b, nir_channel(b, &txs->def, 2), -1);
      layer = nir_imin(b, _ao204,
                       _ao205);
   }

   nir_def *taps[4];
   for (unsigned tap = 0; tap < 4; ++tap) {
      nir_def *xy = nir_iadd(b, ibase, nir_imm_ivec2(b, tap & 1, tap >> 1));
      __auto_type _ao180 = nir_imax(b, xy, nir_imm_int(b, 0));
      __auto_type _ao181 = nir_iadd_imm(b, size, -1);
      xy = nir_imin(b, _ao180,
                    _ao181);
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
   __auto_type _ao194 = nir_flrp(b, taps[0], taps[1], x);
   __auto_type _ao195 = nir_flrp(b, taps[2], taps[3], x);
   nir_def *result = nir_flrp(b, _ao194,
                              _ao195, y);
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

static int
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
static void
hk_lower_multiview(nir_shader *nir)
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

static bool
lower(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (!nir_tex_instr_need_sampler(tex) || nir_tex_instr_is_query(tex))
      return false;

   /* XXX: this is a really weird edge case, is this even well-defined? */
   if (tex->is_shadow)
      return false;

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *has_custom = has_custom_border(b, tex);

   nir_instr *orig = nir_instr_clone(b->shader, &tex->instr);
   nir_builder_instr_insert(b, orig);
   nir_def *clamp_to_1 = &nir_instr_as_tex(orig)->def;

   nir_push_if(b, has_custom);
   nir_def *replaced = NULL;
   {
      /* Sample again, this time with clamp-to-0 instead of clamp-to-1 */
      nir_instr *clone_instr = nir_instr_clone(b->shader, &tex->instr);
      nir_builder_instr_insert(b, clone_instr);

      nir_tex_instr *tex_0 = nir_instr_as_tex(clone_instr);
      nir_def *clamp_to_0 = &tex_0->def;

      tex_0->backend_flags |= AGX_TEXTURE_FLAG_CLAMP_TO_0;

      /* Grab the border colour */
      nir_def *border = query_custom_border(b, tex_0);

      if (tex->op == nir_texop_tg4) {
         border = nir_replicate(b, nir_channel(b, border, tex->component), 4);
      }

      /* Combine together with the border */
      if (nir_alu_type_get_base_type(tex->dest_type) == nir_type_float &&
          tex->op != nir_texop_tg4) {

         /* For floats, lerp together:
          *
          * For border texels:  (1 * border) + (0 * border      ) = border
          * For regular texels: (x * border) + (x * (1 - border)) = x.
          *
          * Linear filtering is linear (duh), so lerping is compatible.
          */
         replaced = nir_flrp(b, clamp_to_0, clamp_to_1, border);
         b->shader->info.flrp_lowered = false;
      } else {
         /* For integers, just select componentwise since there is no linear
          * filtering. Gathers also use this path since they are unfiltered in
          * each component.
          */
         replaced = nir_bcsel(b, nir_ieq(b, clamp_to_0, clamp_to_1), clamp_to_0,
                              border);
      }
   }
   nir_pop_if(b, NULL);

   /* Put it together with a phi */
   nir_def *phi = nir_if_phi(b, replaced, clamp_to_1);
   nir_def_replace(&tex->def, phi);
   return true;
}

static bool
agx_nir_lower_custom_border(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, lower, nir_metadata_none, NULL);
}

/* Whether nif is the branch agx_nir_lower_custom_border() put around
 * clamp-to-0 sample tex_0, after descriptor lowering: taken iff the sampler's
 * clamp-to-0 index c is not negative, i.e. `if (c >= 0)`, with tex_0 sampling
 * c without its integer-border bit (hk_nir_lower_descriptors()). */
static bool
hk_is_border_emulation_if(nir_if *nif, nir_tex_instr *tex_0)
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
   return nir_scalar_equal(tested, nir_scalar_chase_movs(c)) &&
          nir_scalar_is_zero(nir_scalar_chase_alu_src(cond, 1));
}

/* The branches of the custom-border emulation, which hold the only
 * clamp-to-0 samples hk makes. Returns false, and the shader keeps the
 * emulation, unless every clamp-to-0 sample sits directly in the then-list
 * of its branch (hk_is_border_emulation_if()). */
static bool
hk_find_border_emulation(nir_shader *nir, struct util_dynarray *ifs)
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
                !hk_is_border_emulation_if(nif, nir_instr_as_tex(instr)))
               return false;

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

/* Unformatted float images may name scaled views. Their native descriptor
 * uses integer texels; the shader performs the Vulkan numerical conversion.
 * The descriptor's existing type/channel fields avoid a new software ABI. */
static bool
lower_scaled_storage(nir_builder *b, nir_intrinsic_instr *intr, void *unused)
{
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
      __auto_type _ao171 = nir_i2f32(b, value);
      __auto_type _ao172 = nir_u2f32(b, value);
      nir_def *converted =
         nir_bcsel(b, is_signed, _ao171, _ao172);
      nir_def_rewrite_uses_after(
         value, nir_bcsel(b, is_integer, converted, value));
      return true;
   }

   nir_def *channels = nir_iand_imm(b, nir_ushr_imm(b, header, 6), 127);
   __auto_type _ao198 = nir_ieq_imm(b, channels, AGX_CHANNELS_R8G8);
   __auto_type _ao199 = nir_ieq_imm(b, channels, AGX_CHANNELS_R8G8B8A8);
   __auto_type _ao222 = nir_ieq_imm(b, channels, AGX_CHANNELS_R8);
   __auto_type _ao223 = nir_ior(b, _ao198,
              _ao199);
   nir_def *is_8 = nir_ior(
      b, _ao222,
      _ao223);
   __auto_type _ao206 = nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16);
   __auto_type _ao207 = nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16B16A16);
   __auto_type _ao227 = nir_ieq_imm(b, channels, AGX_CHANNELS_R16);
   __auto_type _ao228 = nir_ior(b, _ao206,
              _ao207);
   nir_def *is_16 = nir_ior(
      b, _ao227,
      _ao228);
   nir_push_if(b, nir_iand(b, is_integer, nir_ior(b, is_8, is_16)));
   {
      __auto_type _ao184 = nir_imm_float(b, 256);
      __auto_type _ao185 = nir_imm_float(b, 65536);
      nir_def *limit = nir_bcsel(b, is_8, _ao184,
                                 _ao185);
      nir_def *signed_limit = nir_fmul_imm(b, limit, 0.5);
      nir_def *upper = nir_fadd_imm(
         b, nir_bcsel(b, is_signed, signed_limit, limit), -1);
      __auto_type _ao188 = nir_fneg(b, signed_limit);
      __auto_type _ao189 = nir_imm_float(b, 0);
      nir_def *lower = nir_bcsel(b, is_signed, _ao188,
                                 _ao189);
      nir_def *rounded = nir_fround_even(b, intr->src[3].ssa);
      nir_def *clamped = nir_fmin(b, nir_fmax(b, rounded, lower), upper);
      __auto_type _ao186 = nir_f2i32(b, clamped);
      __auto_type _ao187 = nir_f2u32(b, clamped);
      nir_def *value = nir_bcsel(b, is_signed, _ao186,
                                 _ao187);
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
   const unsigned offset = 32 +
      offsetof(struct hk_sampled_image_descriptor_sw, scaled_conversion);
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

   __auto_type _ao177 = nir_ieq_imm(b, kind, 1);
   __auto_type _ao178 = nir_i2f32(b, value);
   __auto_type _ao179 = nir_u2f32(b, value);
   nir_def *converted = nir_bcsel(b, _ao177,
      _ao178, _ao179);
   __auto_type _ao215 = nir_ine_imm(b, nir_iand_imm(b, kind, 4), 0);
   __auto_type _ao216 = nir_imm_float(b, 65535);
   __auto_type _ao217 = nir_imm_float(b, 255);
   nir_def *scale = nir_bcsel(b, _ao215,
                             _ao216, _ao217);
   __auto_type _ao190 = nir_ine_imm(b, nir_iand_imm(b, kind, 128), 0);
   __auto_type _ao191 = nir_imm_float(b, 1023);
   scale = nir_bcsel(b, _ao190,
                     _ao191, scale);
   nir_def *factors[4];
   for (unsigned c = 0; c < value->num_components; ++c) {
      unsigned component = tex->op == nir_texop_tg4 ? tex->component : c;
      __auto_type _ao218 = nir_ine_imm(b, nir_iand_imm(
            b, kind, BITFIELD_BIT(8 + component)), 0);
      __auto_type _ao219 = nir_imm_float(b, 3);
      __auto_type _ao231 = nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(3 + component)), 0);
      __auto_type _ao232 = nir_bcsel(b, _ao218,
            _ao219, scale);
      __auto_type _ao233 = nir_imm_float(b, 1);
      factors[c] = nir_bcsel(b,
         _ao231,
         _ao232,
         _ao233);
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
   __auto_type _ao167 = nir_ine_imm(b, uvs, 0);
   __auto_type _ao168 = nir_imm_int(b, 0);
   nir_def *def = nir_bcsel(b, _ao167, orig, _ao168);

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
      __auto_type _ao210 = nir_ieq_imm(b, swizzle_a, AGX_CHANNEL_1);
      __auto_type _ao211 = nir_imm_zero(b, 1, tex->def.bit_size);
      nir_def *alpha = nir_bcsel(b, _ao210,
                                 one, _ao211);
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
      return true;
   default:
      return false;
   }
}

static void
hk_lower_nir(struct hk_device *dev, nir_shader *nir,
             const struct vk_pipeline_robustness_state *rs, bool is_multiview,
             VkShaderStageFlags next_stage_mask, uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             enum hk_feature_key features)
{
   if (HK_PERF(dev, NOROBUST)) {
      rs = &vk_robustness_disabled;
   }

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_input_attachments,
               &(nir_input_attachment_options){
                  .use_view_id_for_layer = is_multiview,
               });

      NIR_PASS(_, nir, nir_shader_tex_pass, lower_subpass_dim, nir_metadata_all,
               NULL);
      NIR_PASS(_, nir, nir_lower_wpos_center);

      if (dev->dev.chip == AGX_CHIP_G17P) {
         NIR_PASS(_, nir, agx_nir_lower_g17p_helper_samples);
      }
   }

   if (is_multiview &&
       hk_lower_multiview_stage(nir->info.stage, next_stage_mask))
      hk_lower_multiview(nir);

   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      NIR_PASS(_, nir, nir_lower_patch_vertices,
               nir->info.tess.tcs_vertices_out, NULL);
   }

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_packed_ycbcr_size,
            nir_metadata_control_flow, (void *)&ycbcr_state);
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_ycbcr_explicit,
            nir_metadata_none, (void *)&ycbcr_state);
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_packed_ycbcr_center,
            nir_metadata_none, (void *)&ycbcr_state);
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_ycbcr_chroma_blend,
            nir_metadata_none, (void *)&ycbcr_state);
   if (agx_native_graphics(&dev->dev)) {
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_ycbcr_plane_range,
               nir_metadata_control_flow, (void *)&ycbcr_state);
   }

   /* Lower push constants before lower_descriptors */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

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
      dev->dev.chip == AGX_CHIP_G16G &&
      rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;

   /* A G17P image load does not see a store made earlier in the same
    * invocation; forward the stored value. Run it before the robust lowering
    * so the loads and stores it tracks are still unconditional. */
   if (dev->dev.chip == AGX_CHIP_G17P)
      NIR_PASS(_, nir, hk_nir_forward_image_stores, lower_g17p_robust_images);
   NIR_PASS(_, nir, hk_nir_lower_robust_image_access,
            lower_g17p_robust_images);
   if (native_robust_images) {
      NIR_PASS(_, nir, nir_lower_robust_access_cb, should_lower_robust,
               hk_native_robust_oob_alpha, &native_robust_images);
   }
   if (native_robust_images) {
      const nir_lower_tex_options offsets = {.lower_txf_offset = true};
      NIR_PASS(_, nir, nir_lower_tex, &offsets);
      NIR_PASS(_, nir, nir_shader_tex_pass, hk_lower_native_robust_txf,
               nir_metadata_control_flow, NULL);
   }

   /* We must do early lowering before hk_nir_lower_descriptors, since this will
    * create lod_bias instructions.
    *
    * Only the Gen4 sampler word has no LOD-bias field. On every later
    * generation hk_CreateSampler writes the API bias into the hardware
    * sampler (SAMPLER_HAL200.lod_bias, SAMPLER_GEN5.lod_bias) and
    * deliberately publishes a *zero* software bias, so lowering the software
    * bias into the shader adds a descriptor crawl that provably computes
    * nothing: it turns every tex into txb(load 0), and every txd into
    * gradients scaled by exp2(load 0). Skipping it is a no-op for the value
    * and keeps a genuine API bias or gradient as the shader's own operand.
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
   if (dev->dev.chip == AGX_CHIP_G17P)
      NIR_PASS(_, nir, agx_nir_lower_g17p_texture_early, support_lod_bias);
   else
      NIR_PASS(_, nir, agx_nir_lower_texture_early, support_lod_bias);

   struct hk_instance *instance = hk_physical_device_instance(
      (struct hk_physical_device *)dev->vk.physical);

   if (instance->image_view_min_lod) {
      NIR_PASS(_, nir, hk_nir_lower_image_view_min_lod);
   }

   if (((features & HK_FEAT_CUSTOM_BORDER) || agx_native_graphics(&dev->dev)) &&
       !HK_PERF(dev, NOBORDER)) {
      NIR_PASS(_, nir, agx_nir_lower_custom_border);
   }

   NIR_PASS(_, nir, hk_nir_lower_descriptors, rs, set_layout_count,
            set_layouts, dev->vk.enabled_features.sparseResidencyBuffer,
            dev->dev.sparse_ro_offset,
            hk_device_physical(dev)->scaled_sampling);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            hk_buffer_addr_format(rs->storage_buffers,
                                  rs->null_storage_buffer_descriptor));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            hk_ubo_addr_format(rs->uniform_buffers));

   /* Ray queries lower to a software traversal loop of ALU and global loads.
    * It has to run after descriptor lowering, because rq_initialize's
    * acceleration-structure source must already be a resolved 64-bit address
    * by the time the traversal reads a node through it, and before shared
    * memory is laid out, because the pass introduces shader temporaries that
    * nir_lower_vars_to_ssa still has to promote. */
   if (nir->info.ray_queries > 0) {
      NIR_PASS(_, nir, hk_nir_lower_ray_queries);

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

   /* Before inserting bounds checks, we want to do a fair bit of optimization.
    * lower_load_global_constant_offset_instr has special optimizations for
    * constant offsets, so we want as many offsets to be constant as possible.
    */
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   nir_move_options opts = nir_move_load_ssbo | nir_move_load_ubo;
   NIR_PASS(progress, nir, nir_opt_sink, opts);
   NIR_PASS(progress, nir, nir_opt_move, opts);

   bool soft_fault = agx_has_soft_fault(&dev->dev);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            lower_load_global_constant_offset_instr, nir_metadata_none,
            &soft_fault);

   assert(nir->info.shared_size == 0);

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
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

      if (dev->dev.chip == AGX_CHIP_G17P)
         lower_indirect_modes |= nir_var_shader_in;
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      lower_indirect_modes |= nir_var_shader_in | nir_var_shader_out;
   }

   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            lower_indirect_modes, UINT32_MAX);

   /* SPIR-V represents a fragment gl_Layer read as load_layer_id, and the
    * generic AGX options deliberately keep that system-value form for AGX2.
    * G17P has no fragment layer system register: Apple's shaders consume the
    * raster layer through a flat coefficient. Convert the sysval back to a
    * shader input here, after the generic system-value lowering but before IO
    * lowering, so the regular varying linker builds the coefficient binding. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       dev->dev.chip == AGX_CHIP_G17P) {
      const nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .layer_id = true,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings,
               &sysvals_to_varyings);
   }

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_viewport_fs,
               nir_metadata_control_flow, NULL);
   }

   if (agx_chip_descriptor_generation(dev->dev.chip) == 9) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_scaled_storage,
               nir_metadata_none, NULL);
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_scaled_sample,
               hk_scaled_sample_guard(nir) ? nir_metadata_none
                                           : nir_metadata_control_flow,
               hk_device_physical(dev));
   }

   if (dev->dev.chip == AGX_CHIP_G17P) {
      /* hk_nir_lower_robust_image_access() leaves formatless loads to this
       * pass. */
      NIR_PASS(_, nir, agx_nir_lower_texture_with_buffer_metadata,
               agx_chip_descriptor_generation(dev->dev.chip),
               lower_g17p_robust_images, dev->dev.sparse_ro_offset,
               dev->vk.enabled_features.sparseResidencyBuffer);
   } else {
      NIR_PASS(_, nir, agx_nir_lower_texture_for_generation,
               agx_chip_descriptor_generation(dev->dev.chip));
   }
   NIR_PASS(_, nir, agx_nir_lower_multisampled_image_store);

   if (dev->dev.chip == AGX_CHIP_G17P)
      agx_preprocess_nir_g17p(nir);
   else if (dev->dev.chip == AGX_CHIP_G18G)
      agx_preprocess_nir_g18g(nir);
   else
      agx_preprocess_nir(nir);

   nir_opt_peephole_select_options peephole_select_options = {
      .limit = 0,
      .discard_ok = true,
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);
   NIR_PASS(_, nir, nir_opt_if,
            nir_opt_if_optimize_phi_true_false | nir_opt_if_avoid_64bit_phis);
}

/* Report a failed executable-preamble upload, so the caller's error path
 * destroys the half-built shader instead of keeping one with preamble_addr
 * 0. */
static VkResult
hk_upload_shader(struct hk_device *dev, struct hk_shader *shader)
{
   if (shader->b.info.has_preamble || shader->b.info.rodata.size_16) {
      /* TODO: Do we wnat to compact? Revisit when we rework prolog/epilogs. */
      size_t size = shader->b.info.binary_size;
      assert(size > 0);

      shader->bo = hk_code_alloc(dev, size, &shader->bo_offset);
      if (!shader->bo)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      memcpy((uint8_t *)agx_bo_map(shader->bo) + shader->bo_offset,
             shader->b.binary, size);
      if (agx_bo_sync_for_device(shader->bo, shader->bo_offset, size)) {
         agx_bo_unreference(&dev->dev, shader->bo);
         shader->bo = NULL;
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      shader->preamble_addr =
         hk_shader_code_va(shader) + shader->b.info.preamble_offset;
   }

   if (!shader->linked.ht) {
      /* If we only have a single variant, link now. */
      shader->only_linked = hk_fast_link(dev, false, shader, NULL, NULL, 0);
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

static bool
lower_uniforms(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   /* Root is first, descriptor sets follow immediately. */
   unsigned *root_ = data;
   unsigned root = *root_;
   unsigned sets = root + 4;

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
      __auto_type _ao220 = nir_mov_scalar(b, x);
      __auto_type _ao221 = nir_imm_int(b, nir_scalar_as_uint(y) >>
                                           record_log2);
      return nir_build_alu2(b, op, _ao220,
                            _ao221);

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
 * descriptor set. G17P's imgwci instead takes a PBE heap from a uniform and
 * the index of a PBE record in that heap, so the set itself is the heap and
 * the store carries its record index.
 */
static bool
hk_g17p_lower_storage_records(nir_builder *b, nir_intrinsic_instr *intr,
                              UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_bindless_image_store)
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
                           UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_is_first_fan_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   const unsigned offset = hk_root_descriptor_offset(draw.provoking);
   __auto_type _ao173 = nir_load_root_agx(b);
   __auto_type _ao174 = nir_imm_int64(b, offset);
   nir_def *addr = nir_iadd(
      b, _ao173, _ao174);
   nir_def *provoking = nir_load_global_constant(
      b, 1, 16, addr, .align_mul = 2, .access = ACCESS_CAN_SPECULATE);
   nir_def_replace(&intr->def, nir_ieq_imm(b, provoking, 1));
   return true;
}

static bool
hk_g17p_apply_api_mask_to_force_early(nir_builder *b,
                                      nir_intrinsic_instr *intr, void *data)
{
   bool *done = data;
   if (*done || intr->intrinsic != nir_intrinsic_sample_mask_agx)
      return false;

   /* Fold the API mask into the one forced-early coverage update.  A separate
    * prolog MOVMSK followed by the main shader's forced-early MOVMSK loses the
    * surviving samples on G17P; Apple's native program performs one combined
    * update before reading the post-test coverage for fragment side effects. */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *api = nir_load_api_sample_mask_agx(b);
   nir_src_rewrite(&intr->src[1],
                   nir_iand(b, intr->src[1].ssa,
                            nir_u2uN(b, api, nir_src_bit_size(intr->src[1]))));
   *done = true;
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

static bool
hk_g17p_shift_vertex_preamble(UNUSED nir_builder *b,
                              nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_preamble)
      return false;

   const unsigned base = *(const unsigned *)data;
   const unsigned old = nir_intrinsic_base(intr);
   if (old > UINT16_MAX - base)
      return false;

   nir_intrinsic_set_base(intr, old + base);
   return true;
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

static void
hk_lower_hw_vs(nir_shader *nir, struct hk_shader *shader, bool kill_psiz,
               bool layer_as_varying, bool original_vertex_stage)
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

   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, nir, agx_nir_lower_cull_distance_vs);

   /* Native fragment Layer reads use a flat coefficient, including for
    * independently compiled stages whose VS does not explicitly write Layer. */
   shader->info.g17p_default_layer_zero =
      original_vertex_stage && layer_as_varying &&
      !nir->info.layer_viewport_relative &&
      !(nir->info.outputs_written & VARYING_BIT_LAYER);
   if (layer_as_varying)
      NIR_PASS(_, nir, agx_nir_lower_default_layer);

   NIR_PASS(_, nir, agx_nir_lower_uvs, &shader->info.uvs,
            layer_as_varying);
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
static bool
hk_g17p_unrolls_sample_shading(const nir_shader *nir,
                               const struct hk_fs_key *key)
{
   if (key->g17p_samples != 2 && key->g17p_samples != 4)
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
   if (agx_g17p_sample_exports_end(&layout, key->g17p_samples) <=
       AGX3B_NUM_REGS)
      return true;

   agx_g17p_colour_layout_init(&layout, locations, size_32, comps, true);
   return agx_g17p_sample_exports_end(&layout, key->g17p_samples) <=
          AGX3B_NUM_REGS;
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
      mesa_loge("G17P vertex constant program failed to compile; "
                "compiling without it");
   }

   memset(&shader->b, 0, sizeof(shader->b));
   ralloc_free(attempt);
   return false;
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
                         struct hk_shader *shader)
{
   nir_shader *attempt = nir_shader_clone(NULL, *nir);
   if (!attempt)
      return false;

   const char *declined = "compile";
   if (agx_compile_shader_nir(attempt, key, &shader->b)) {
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
      mesa_logw("G17P fragment constant program failed to compile; "
                "compiling without it");
   }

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

/* The descriptor sets whose buffer descriptors a draw's launch may copy
 * from when it is recorded (AGX3_UNIFORM_DMA_BUFFER): sets no binding of
 * which may be updated after it is bound or while a command buffer using it
 * is pending. Push descriptor sets are recorded too. */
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

static VkResult
hk_compile_nir(struct hk_device *dev, const VkAllocationCallbacks *pAllocator,
               nir_shader *nir, VkShaderCreateFlagsEXT shader_flags,
               const struct vk_pipeline_robustness_state *rs,
               const union hk_key *key, enum hk_feature_key features,
               struct hk_shader *shader, mesa_shader_stage sw_stage, bool hw,
               nir_xfb_info *xfb_info, unsigned set_count,
               uint8_t static_set_mask)
{
   unsigned nr_vbos = 0;
   bool kill_psiz = false;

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

   if (dev->dev.chip == AGX_CHIP_G17P &&
       nir->info.stage == MESA_SHADER_VERTEX) {
      /* Software vertex variants feed geometry/tessellation through CDM.
       * They use the same indexed texture heap and shifted vertex uniforms
       * as hardware VS variants; legacy descriptor-base/index operands do
       * not encode as native G17P texture fetches. Lower before changing the
       * NIR stage so both variants retain the vertex preamble convention. */
      if (agx_nir_lower_g17p_indexed_samplers(nir)) {
         shader->info.agx3_indexed_sampler_valid = true;

         /* Native G17P publishes texture/sampler heap pointers in halves
          * 0..7. The monolithic VBO lowering may already have materialized
          * vertex ABI preamble loads, so move those as one unit before root
          * and descriptor-set lowering allocates the following ranges. */
         const unsigned base = AGX_ABI_G17P_TEXTURE_POINTER_HALFS;
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  hk_g17p_shift_vertex_preamble,
                  nir_metadata_control_flow, (void *)&base);
      }
   } else if (dev->dev.chip == AGX_CHIP_G17P &&
              (nir->info.stage == MESA_SHADER_GEOMETRY ||
               nir->info.stage == MESA_SHADER_TESS_CTRL ||
               nir->info.stage == MESA_SHADER_TESS_EVAL)) {
      /* Poly executes geometry variants through CDM, so they use the native
       * indexed texture/sampler heaps just like compute shaders. Metal has no
       * geometry stage, but its indexed explicit-level vertex witness emits
       * the same register-operand SMP form selected after this rewrite. */
      if (agx_nir_lower_g17p_indexed_samplers(nir))
         shader->info.agx3_indexed_sampler_valid = true;
   } else if ((dev->dev.chip == AGX_CHIP_G17P ||
               dev->dev.chip == AGX_CHIP_G17G ||
               dev->dev.chip == AGX_CHIP_G18G) &&
              nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* The combined-sampler lowering can refuse after changing the shader,
       * so it works on a copy -- made only for a shader it may apply to. */
      nir_shader *candidate =
         !dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind &&
               agx_nir_g17p_combined_sampler_candidate(nir)
            ? nir_shader_clone(NULL, nir)
            : NULL;
      struct agx_g17p_combined_sampler_binding binding;
      if (candidate &&
          !dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind &&
          (dev->dev.chip == AGX_CHIP_G17G
             ? agx_nir_lower_g17g_combined_sampler(candidate, &binding)
             : agx_nir_lower_g17p_combined_sampler(candidate, &binding))) {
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
         if (dev->dev.chip == AGX_CHIP_G17G) {
            candidate = nir_shader_clone(NULL, nir);
            if (candidate && agx_nir_lower_g17g_indexed_samplers(candidate)) {
               ralloc_free(nir);
               nir = candidate;
               shader->info.agx3_indexed_sampler_valid = true;
            } else {
               ralloc_free(candidate);
            }
         } else if (agx_nir_lower_g17p_indexed_samplers(nir))
            shader->info.agx3_indexed_sampler_valid = true;
      }
   } else if (dev->dev.chip == AGX_CHIP_G18G &&
              nir->info.stage == MESA_SHADER_COMPUTE) {
      nir_shader *candidate = nir_shader_clone(NULL, nir);
      if (candidate && agx_nir_lower_g17p_indexed_samplers(candidate)) {
         ralloc_free(nir);
         nir = candidate;
         shader->info.agx3_indexed_sampler_valid = true;
      } else {
         ralloc_free(candidate);
      }
   } else if (dev->dev.chip == AGX_CHIP_G17G &&
              nir->info.stage == MESA_SHADER_COMPUTE) {
      nir_shader *candidate = nir_shader_clone(NULL, nir);
      if (candidate && agx_nir_lower_g17g_indexed_reads(candidate)) {
         ralloc_free(nir);
         nir = candidate;
         shader->info.agx3_indexed_sampler_valid = true;
      } else {
         ralloc_free(candidate);
      }
   } else if (dev->dev.chip == AGX_CHIP_G17P &&
              nir->info.stage == MESA_SHADER_COMPUTE) {
      nir_shader *candidate = nir_shader_clone(NULL, nir);
      struct agx_g17p_sampled_storage_binding sampled_storage;
      if (candidate &&
          !dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind &&
          agx_nir_lower_g17p_sampled_storage(candidate, &sampled_storage)) {
         ralloc_free(nir);
         nir = candidate;
         shader->info.agx3_sampled_storage_valid = true;
         shader->info.agx3_sampled_storage = sampled_storage;
      } else {
         ralloc_free(candidate);
         candidate = nir_shader_clone(NULL, nir);
         struct agx_g17p_storage_image_binding storage;
         if (candidate &&
             agx_nir_lower_g17p_storage_image(candidate, &storage)) {
            ralloc_free(nir);
            nir = candidate;
            shader->info.agx3_storage_image_valid = true;
            shader->info.agx3_storage_image = storage;
         } else {
            ralloc_free(candidate);
            candidate = nir_shader_clone(NULL, nir);
            struct agx_g17p_combined_sampler_binding sampled_binding;
            if (candidate &&
                !dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind &&
                agx_nir_lower_g17p_combined_sampler(candidate,
                                                    &sampled_binding)) {
               ralloc_free(nir);
               nir = candidate;
               shader->info.agx3_combined_sampler_valid = true;
               shader->info.agx3_combined_sampler = sampled_binding;
               shader->info.agx3_txf_texture_valid = true;
               shader->info.agx3_txf_texture.texture_offset_B =
                  sampled_binding.texture_offset_B;
            } else {
               ralloc_free(candidate);
               candidate = nir_shader_clone(NULL, nir);
               if (candidate &&
                   agx_nir_lower_g17p_indexed_samplers(candidate)) {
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
               } else {
                  ralloc_free(candidate);
                  candidate = nir_shader_clone(NULL, nir);
                  struct agx_g17p_txf_binding binding;
                  if (candidate &&
                      agx_nir_lower_g17p_txf(candidate, &binding) &&
                      (!(binding.texture_offset_B &
                         (HK_G17P_TEXTURE_STATE_ALIGN - 1)) ||
                       !dev->vk.enabled_features
                           .descriptorBindingSampledImageUpdateAfterBind)) {
                     ralloc_free(nir);
                     nir = candidate;
                     shader->info.agx3_txf_texture_valid = true;
                     shader->info.agx3_txf_texture = binding;
                  } else {
                     ralloc_free(candidate);
                  }
               }
            }
         }
      }
   }

   /* For now, only shader objects are supported */
   if (sw_stage == MESA_SHADER_VERTEX) {
      nr_vbos = DIV_ROUND_UP(
         BITSET_LAST_BIT(shader->info.vs.attrib_components_read), 4);
      kill_psiz = key->vs.kill_psiz;
   } else if (sw_stage == MESA_SHADER_FRAGMENT) {
      shader->info.fs.writes_memory = nir->info.writes_memory;
      shader->info.fs.interp.linear = nir->info.linear_varyings;
      shader->info.fs.interp.flat =
         ~(nir->info.linear_varyings | nir->info.perspective_varyings);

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

      if (dev->dev.chip == AGX_CHIP_G17P)
         shader->info.fs.g17p_colour_unit_range =
            agx_nir_fs_colour_outputs_unit_range(nir);

      NIR_PASS(_, nir, agx_nir_lower_fs_output_to_epilog_for_device,
               dev->dev.chip, &shader->info.fs.epilog_key);
      if (dev->dev.chip == AGX_CHIP_G17P)
         NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred);
      else
         NIR_PASS(_, nir, agx_nir_lower_sample_mask);
      if (dev->dev.chip == AGX_CHIP_G17P &&
          nir->info.fs.early_fragment_tests) {
         bool done = false;
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  hk_g17p_apply_api_mask_to_force_early,
                  nir_metadata_control_flow, &done);
      }

      if (nir->info.fs.uses_sample_shading &&
          dev->dev.chip == AGX_CHIP_G17P) {
         /* hk_compile_shader() kept sample shading only for a fixed count.
          * The linked epilog unrolls the same samples. */
         assert(key && (key->fs.g17p_samples == 2 ||
                        key->fs.g17p_samples == 4));

         struct agx_fs_epilog_link_info *link = &shader->info.fs.epilog_key;
         struct agx_g17p_colour_layout layout;

         /* Pack the colours only where the ABI's slots do not fit the
          * register file, which hk_g17p_unrolls_sample_shading() has already
          * admitted this shader on. Every shape that fits keeps the layout
          * and the code it has today. */
         agx_g17p_colour_layout_init(&layout, link->loc_written,
                                     link->size_32, link->colour_comps,
                                     false);

         if (agx_g17p_sample_exports_end(&layout, key->fs.g17p_samples) >
             AGX3B_NUM_REGS) {
            NIR_PASS(_, nir, agx_nir_pack_g17p_colour_exports, link);
            agx_g17p_colour_layout_init(&layout, link->loc_written,
                                        link->size_32, link->colour_comps,
                                        true);
         }

         /* hk_g17p_unrolls_sample_shading() charges every location it could
          * not read exactly the ABI's whole slot, so the layout the split
          * recorded is never larger than the one it admitted. Fail the shader
          * rather than name export registers outside the file if that ever
          * stops holding: halves 192..255 fit the encoding but crash the
          * co-processor. */
         if (agx_g17p_sample_exports_end(&layout, key->fs.g17p_samples) >
             AGX3B_NUM_REGS) {
            assert(!"the gate admitted a fragment whose exports do not fit");
            ralloc_free(nir);
            return vk_errorf(dev, VK_ERROR_UNKNOWN,
                             "G17P: %u-sample colour exports need %u halves "
                             "of a %u-half register file",
                             key->fs.g17p_samples,
                             agx_g17p_sample_exports_end(&layout,
                                                         key->fs.g17p_samples),
                             (unsigned)AGX3B_NUM_REGS);
         }

         NIR_PASS(_, nir, agx_nir_lower_to_per_sample);
         NIR_PASS(_, nir, agx_nir_unroll_g17p_samples_layout,
                  key->fs.g17p_samples, &layout);
         nir->info.fs.uses_sample_shading = false;
      } else if (nir->info.fs.uses_sample_shading) {
         /* Ensure the sample mask is preserved in register */
         nir_builder b =
            nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));

         nir_def *mask =
            nir_load_exported_agx(&b, 1, 16, .base = AGX_ABI_FIN_SAMPLE_MASK);

         nir_export_agx(&b, mask, .base = AGX_ABI_FOUT_SAMPLE_MASK);

         NIR_PASS(_, nir, agx_nir_lower_to_per_sample);
      }

      /* Explicit interpolateAtSample() is not sample shading. Fold its
       * single-sample clamp too, without cloning the per-pixel shader body
       * or guessing a G17P samples-log2 special-register encoding. */
      if (dev->dev.chip == AGX_CHIP_G17P && key->fs.g17p_samples)
         NIR_PASS(_, nir, agx_nir_specialize_sample_count,
                  key->fs.g17p_samples);

      NIR_PASS(_, nir, agx_nir_lower_fs_active_samples_to_register);
      /* G17P exposes the raster layer through the flat coefficient table.
       * SR28 is the compute grid-Z register and does not hold a fragment
       * layer on this generation. */
      NIR_PASS(_, nir, agx_nir_lower_interpolation,
               dev->dev.chip == AGX_CHIP_G17P);
      if (dev->dev.chip == AGX_CHIP_G17G)
         NIR_PASS(_, nir, agx_nir_fix_g17g_constant_interpolation);
      if (dev->dev.chip == AGX_CHIP_G17P) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  hk_g17p_lower_is_first_fan,
                  nir_metadata_control_flow, NULL);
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
         NIR_PASS(_, nir, poly_nir_lower_tes, hw);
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
         if (dev->dev.chip == AGX_CHIP_G17P) {
            NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                     hk_g17p_saturate_layer_viewport,
                     nir_metadata_control_flow, NULL);
         }
         hk_lower_hw_vs(nir, shader, kill_psiz,
                        dev->dev.chip == AGX_CHIP_G17P,
                        sw_stage == MESA_SHADER_VERTEX);
         outputs = nir->info.outputs_written;
      } else {
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
      }
   }

   unsigned root = (shader->info.agx3_storage_image_valid ||
                    shader->info.agx3_sampled_storage_valid ||
                    shader->info.agx3_indexed_storage_valid)
                      ? AGX_G17P_STORAGE_ROOT_HALFS
                   : (shader->info.agx3_txf_texture_valid ||
                      shader->info.agx3_indexed_sampler_valid)
                      ? AGX_G17P_TXF_ROOT_HALFS
                      : 0;
   const unsigned vertex_uniform_base =
      sw_stage == MESA_SHADER_VERTEX &&
      shader->info.agx3_indexed_sampler_valid
         ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS
         : 0;
   if (sw_stage == MESA_SHADER_FRAGMENT)
      root = AGX_ABI_FUNI_ROOT;
   else if (sw_stage == MESA_SHADER_VERTEX)
      root = vertex_uniform_base + AGX_ABI_VUNI_COUNT_VK(nr_vbos);

   shader->info.set_count = set_count;
   shader->info.agx3_root_uniform = root;

   /* XXX: rename */
   NIR_PASS(_, nir, hk_lower_uvs_index, sw_stage, nr_vbos,
            vertex_uniform_base);
   /* Stage lowering can introduce driver sysvals (for example discard's
    * no_epilog_discard mask). hk_lower_uvs_index turns those into root
    * accesses, so gather the resource requirement after that pass and before
    * lower_uniforms removes the load_root_agx markers. */
   if (dev->dev.chip == AGX_CHIP_G17P)
      shader->info.agx3_uses_root = hk_nir_uses_root(nir);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_uniforms,
            nir_metadata_control_flow, &root);

   if (dev->dev.chip == AGX_CHIP_G17P) {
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

   struct agx_shader_key backend_key = {
      .reserved_preamble = root + (4 * (1 + set_count)),
      .dev = agx_gather_device_key(&dev->dev),
      .no_stop = nir->info.stage == MESA_SHADER_FRAGMENT,
      .has_scratch = !nir->info.internal,
      .promote_constants = true,
      .promote_textures = true,
      .g17p_sparse_vertex_outputs =
         dev->dev.chip == AGX_CHIP_G17P && hw &&
         hk_g17p_sparse_vertex_outputs(&nir->info, sw_stage,
                                       xfb_info && xfb_info->output_count),
      /* The fragment constant program is formed only when the fragment reads
       * descriptor-backed memory (UBO/SSBO/texture/image) it can hoist. A
       * push-constant-only fragment keeps uniform DMA: its CProg measured
       * longer offline (light FS main 48 -> 52 + 12-instruction CProg, and
       * the loop's uniform compare/early compare were lost). Descriptor
       * lowering above uses immediate native state slots, never the AGX2
       * texture/sampler-state-store protocol. */
      .no_preamble = dev->dev.chip == AGX_CHIP_G17G ||
         dev->dev.chip == AGX_CHIP_G18G ||
         (dev->dev.chip == AGX_CHIP_G17P &&
         !(nir->info.stage == MESA_SHADER_FRAGMENT &&
           (nir->info.num_ubos || nir->info.num_ssbos ||
            nir->info.num_textures || nir->info.num_images ||
            hk_nir_has_tex(nir)))),
   };

   /* The native constant-program lowering applies exactly when G17P lets
    * this compile form a preamble (fragment and vertex constant programs);
    * carried in the key, never in the global debug word. */
   backend_key.g17p_native_uniforms =
      dev->dev.chip == AGX_CHIP_G17P && !backend_key.no_preamble;

   /* Uniform DMA: the root table, every descriptor set pointer, the dynamic
    * buffers and the buffers of static sets are driver-resolvable
    * (hk_g17p_graphics_uniform_ranges publishes the spans). A hardware vertex
    * program copies into the uniforms its constant program leaves free; a
    * fragment program copies only when it forms none. */
   const bool vs_dma = sw_stage == MESA_SHADER_VERTEX && hw &&
                       nir->info.stage == MESA_SHADER_VERTEX;
   if (dev->dev.chip == AGX_CHIP_G17P &&
       ((backend_key.no_preamble && sw_stage == MESA_SHADER_FRAGMENT &&
         nir->info.stage == MESA_SHADER_FRAGMENT) || vs_dma)) {
      backend_key.g17p_uniform_dma = true;
      backend_key.g17p_dma_root = root;
      backend_key.g17p_dma_set_mask = BITFIELD_MASK(MIN2(set_count, 8));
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
      backend_key.fs.nr_samples = key->fs.g17p_samples;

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

   /* Inline blend: keep what fast-link needs to rebuild this
    * fragment program with its colour epilog inlined. Per-sample shading and
    * internal shaders keep the split parts. */
   if (dev->dev.chip == AGX_CHIP_G17P &&
       (agx_get_fs_structure_flags() & AGX_FS_STRUCTURE_INLINE_BLEND) &&
       sw_stage == MESA_SHADER_FRAGMENT &&
       nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       !nir->info.fs.uses_sample_shading) {
      struct blob blob;
      blob_init(&blob);
      nir_serialize(&blob, nir, false);
      if (!blob.out_of_memory) {
         shader->g17p_mono_nir = malloc(blob.size);
         if (shader->g17p_mono_nir) {
            memcpy(shader->g17p_mono_nir, blob.data, blob.size);
            shader->g17p_mono_nir_size = blob.size;
            shader->g17p_mono_key = backend_key;
         }
      }
      blob_finish(&blob);
   }

   /* G17P hardware vertex programs (API VS, GS raster and native TES
    * variants) run per-draw uniform work once in a native vertex constant
    * program, as Apple's compiler does: e.g. ProjMat * ModelViewMat. */
   const bool vs_cprog = dev->dev.chip == AGX_CHIP_G17P && hw &&
                         nir->info.stage == MESA_SHADER_VERTEX;
   bool compiled = vs_cprog &&
      hk_g17p_compile_vs_cprog(dev, &nir, &backend_key, shader);
   if (!compiled && dev->dev.chip == AGX_CHIP_G17P &&
       nir->info.stage == MESA_SHADER_FRAGMENT && !backend_key.no_preamble)
      compiled = hk_g17p_compile_fs_cprog(&nir, &backend_key, shader);
   if (!compiled)
      compiled = agx_compile_shader_nir(nir, &backend_key, &shader->b);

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

   shader->code_ptr = shader->b.binary;
   shader->code_size = shader->b.info.binary_size;

   if (sw_stage == MESA_SHADER_FRAGMENT)
      shader->info.fs.g17p_samples = MAX2(backend_key.fs.nr_samples, 1);

   shader->info.stage = sw_stage;
   shader->info.clip_distance_array_size = nir->info.clip_distance_array_size;
   shader->info.cull_distance_array_size = nir->info.cull_distance_array_size;
   shader->b.info.outputs = outputs;

   /* A geometry raster variant is a hardware vertex program too: software
    * geometry only changes how its input vertices were produced.  Build the
    * same byte-grounded VertexProgramVariant payload from the final UVS
    * layout, while leaving compute-only GS variants untouched. */
   if ((dev->dev.chip == AGX_CHIP_G17P || dev->dev.chip == AGX_CHIP_G17G ||
        dev->dev.chip == AGX_CHIP_G18G) && hw &&
       shader->b.info.stage == MESA_SHADER_VERTEX) {
      struct hk_agx3_g17p_vertex_compile_info compiler_info;
      hk_g17p_vertex_compile_info_init(shader, vs_cprog, &compiler_info);
      const bool state_ok = (dev->dev.chip == AGX_CHIP_G17G ||
                             dev->dev.chip == AGX_CHIP_G18G)
         ? hk_agx3_g17g_vertex_program_info(
              dev->dev.chip, &compiler_info, &shader->agx3_vdm_state_update)
         : hk_agx3_g17p_vertex_program_info(
              dev->dev.chip, &compiler_info, &shader->agx3_vdm_state_update);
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

static const struct vk_shader_ops hk_shader_ops;

static void
hk_destroy_linked_shader(struct hk_device *dev, struct hk_linked_shader *linked)
{
   hk_g17p_linked_compute_cache_finish(linked);
   hk_g17p_linked_graphics_cache_finish(dev, linked);
   agx_bo_unreference(&dev->dev, linked->b.bo);
   ralloc_free(linked);
}

static void
hk_shader_destroy(struct hk_device *dev, struct hk_shader *s,
                  bool owns_payload)
{
   if (owns_payload) {
      free((void *)s->code_ptr);
      free((void *)s->data_ptr);
      agx_bo_unreference(&dev->dev, s->bo);
   }

   simple_mtx_destroy(&s->linked.lock);
   free(s->g17p_mono_nir);
   s->g17p_mono_nir = NULL;

   if (s->only_linked)
      hk_destroy_linked_shader(dev, s->only_linked);

   if (s->linked.ht) {
      hash_table_foreach(s->linked.ht, entry) {
         hk_destroy_linked_shader(dev, entry->data);
      }
      _mesa_hash_table_destroy(s->linked.ht, NULL);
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
   bool destroy;

   simple_mtx_lock(&dev->shader_binary_cache.lock);
   assert(entry->refcount > 0);
   destroy = --entry->refcount == 0;
   simple_mtx_unlock(&dev->shader_binary_cache.lock);

   if (destroy)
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

   if (obj->binary_cache_entry)
      hk_shader_binary_cache_entry_unref(dev, obj->binary_cache_entry);

   vk_shader_free(&dev->vk, pAllocator, &obj->vk);
}

void
hk_shader_binary_cache_finish(struct hk_device *dev)
{
   for (unsigned i = 0; i < HK_SHADER_BINARY_CACHE_MAX; ++i) {
      struct hk_shader_binary_cache_entry *entry =
         dev->shader_binary_cache.entries[i];
      dev->shader_binary_cache.entries[i] = NULL;
      if (entry)
         hk_shader_binary_cache_entry_unref(dev, entry);
   }

   simple_mtx_destroy(&dev->shader_binary_cache.lock);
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

static VkResult
hk_fs_sample_source_init(struct hk_api_shader *obj, const nir_shader *nir,
                         const union hk_key *key,
                         const struct vk_shader_compile_info *info,
                         enum hk_feature_key features,
                         uint8_t static_set_mask)
{
   struct hk_fs_sample_source *src = calloc(1, sizeof(*src));
   if (!src)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, false);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      free(src);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   blob_finish_get_buffer(&blob, &src->nir, &src->nir_size);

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
   free(src);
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

   if (samples == 1)
      NIR_PASS(_, nir, agx_nir_lower_g17p_1x_sample_shading);
   NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics, false);

   VkResult result = hk_compile_nir(dev, pAllocator, nir, src->flags,
                                    &src->robustness, &key, src->features,
                                    &obj->variants[i], MESA_SHADER_FRAGMENT,
                                    true, NULL, src->set_layout_count,
                                    src->static_set_mask);
   if (result == VK_SUCCESS)
      p_atomic_set(&src->ready_mask, src->ready_mask | BITFIELD_BIT(i));
   return result;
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
      struct blob_reader reader;
      blob_reader_init(&reader, src->nir, src->nir_size);
      nir_shader *nir = nir_deserialize(NULL, &agx_nir_options, &reader);
      if (nir) {
         src->owned_mask |= BITFIELD_BIT(i);
         result = hk_compile_fs_sample_variant(dev, NULL, nir, obj, samples);
      } else {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
      }
   }
   simple_mtx_unlock(&src->lock);
   return result;
}

/* twin_of: compile the custom-border-emulating twin of the shader that
 * saved these inputs; info then names its NIR and saved create inputs. */
static VkResult
hk_compile_shader_impl(struct hk_device *dev, struct vk_shader_compile_info *info,
                  const struct vk_graphics_pipeline_state *state,
                  const struct vk_features *vk_features,
                  const VkAllocationCallbacks *pAllocator,
                  const struct hk_border_source *twin_of,
                  struct hk_api_shader **shader_out)
{
   VkResult result;
   enum hk_feature_key features =
      twin_of ? twin_of->features : hk_make_feature_key(vk_features);
   const uint8_t static_set_mask =
      twin_of ? twin_of->static_set_mask
              : hk_static_set_mask(info->set_layout_count, info->set_layouts);

   /* Retain the draw-time guard for a fixed-count shader whose exports cannot
    * be unrolled. Dynamic sample-rate shaders use native variants below.
    */
   bool g17p_collapsed_sample_shading = false;

   /* We consume the NIR, regardless of success or failure */
   nir_shader *nir = info->nir;

   if (!nir->info.io_lowered) {
       hk_lower_nir(dev, nir, info->robustness, false, info->next_stage_mask,
                    info->set_layout_count, info->set_layouts, features);
   }

   /* G17P compiles the custom-border emulation in only once the physical
    * device has a sampler that needs it (hk_CreateSampler). Until then, drop
    * its branches and keep this NIR to compile the emulating twin from. A
    * shader whose emulation lost the shape it was built with keeps it. */
   void *border_nir = NULL;
   size_t border_nir_size = 0;
   bool border_emulating = false;
   if (agx_native_graphics(&dev->dev)) {
      struct hk_physical_device *pdev = hk_device_physical(dev);
      struct util_dynarray ifs;
      util_dynarray_init(&ifs, NULL);
      if (hk_find_border_emulation(nir, &ifs) && ifs.size) {
         if (twin_of || p_atomic_read(&pdev->border_emulation)) {
            border_emulating = true;
         } else {
            struct blob blob;
            blob_init(&blob);
            nir_serialize(&blob, nir, false);
            if (blob.out_of_memory) {
               blob_finish(&blob);
               util_dynarray_fini(&ifs);
               ralloc_free(nir);
               return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            }
            blob_finish_get_buffer(&blob, &border_nir, &border_nir_size);
            hk_drop_border_emulation(&ifs);
         }
      }
      util_dynarray_fini(&ifs);
   }

   union hk_key key_tmp = {0}, *key = NULL;
   bool has_key = false;
   if (twin_of) {
      key_tmp = twin_of->key;
      has_key = twin_of->has_key;
   } else if (info->stage == MESA_SHADER_FRAGMENT) {
      hk_populate_fs_key(&key_tmp.fs, state, dev->dev.chip);
      has_key = true;
   } else if (info->stage == MESA_SHADER_VERTEX) {
      hk_populate_vs_key(&key_tmp.vs, state);
      has_key = true;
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
      sample_variants = dev->dev.chip == AGX_CHIP_G17P &&
         key_tmp.fs.g17p_samples == 0 &&
         (nir->info.fs.uses_sample_shading || key_tmp.fs.force_sample_shading ||
          coverage_updates || agx_nir_needs_sample_count(nir));
   }

   size_t size = hk_api_shader_size(info->stage, sample_variants);
   struct hk_api_shader *obj =
      vk_shader_zalloc(&dev->vk, &hk_shader_ops, info->stage, pAllocator, size);

   if (obj == NULL) {
      free(border_nir);
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   obj->g17p_sample_variants = sample_variants;
   obj->border_emulating = border_emulating;

   if (border_nir) {
      struct hk_border_source *src = calloc(1, sizeof(*src));
      if (!src) {
         free(border_nir);
         ralloc_free(nir);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      simple_mtx_init(&src->lock, mtx_plain);
      src->nir = border_nir;
      src->nir_size = border_nir_size;
      src->key = key_tmp;
      src->has_key = has_key;
      src->flags = info->flags;
      src->next_stage_mask = info->next_stage_mask;
      src->robustness = *info->robustness;
      src->features = features;
      src->set_layout_count = info->set_layout_count;
      src->static_set_mask = static_set_mask;
      obj->border_source = src;
   }

   mesa_shader_stage sw_stage = nir->info.stage;

   if (sw_stage == MESA_SHADER_FRAGMENT) {
      key = &key_tmp;

      nir->info.fs.uses_sample_shading |= key->fs.force_sample_shading;

      /* Fixed-count fragments unroll in hk_compile_nir. Dynamic sample-rate
       * shaders retain their sample inputs until each variant is compiled.
       * Canonicalization is exact only at one sample; keep the draw-time
       * refusal for unsupported fixed-count export footprints.
       */
      if (dev->dev.chip == AGX_CHIP_G17P &&
          nir->info.fs.uses_sample_shading &&
          !sample_variants &&
          !hk_g17p_unrolls_sample_shading(nir, &key->fs)) {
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

      if (!sample_variants)
         NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics, false);
   } else if (sw_stage == MESA_SHADER_VERTEX) {
      key = &key_tmp;
   } else if (sw_stage == MESA_SHADER_TESS_CTRL) {
      NIR_PASS(_, nir, poly_nir_lower_tcs);
   }

   /* Compile all variants up front */
   if (sw_stage == MESA_SHADER_GEOMETRY) {
      struct hk_shader *main_variant = hk_main_gs_variant(obj);
      struct hk_shader *count_variant = hk_count_gs_variant(obj);

      nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;

      NIR_PASS(_, nir, poly_nir_lower_gs, &count, &rast, &pre_gs,
               &count_variant->info.gs);

      agx_preprocess_nir(count);
      agx_preprocess_nir(rast);
      agx_preprocess_nir(pre_gs);

      struct hk_shader *shader = &obj->variants[HK_GS_VARIANT_RAST];
      if (dev->dev.chip == AGX_CHIP_G17P) {
         NIR_PASS(_, rast, nir_shader_intrinsics_pass,
                  hk_g17p_saturate_layer_viewport, nir_metadata_control_flow,
                  NULL);
      }
      hk_lower_hw_vs(rast, shader, false,
                     dev->dev.chip == AGX_CHIP_G17P, false);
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
      const bool sw_variant =
         next_stage & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                       VK_SHADER_STAGE_GEOMETRY_BIT);
      const enum hk_vs_variant last_variant =
         sw_variant ? HK_VS_VARIANT_SW : HK_VS_VARIANT_HW;

      for (enum hk_vs_variant v = 0; v < HK_VS_VARIANTS; ++v) {
         if (v == HK_VS_VARIANT_SW && !sw_variant)
            continue;

         struct hk_shader *shader = &obj->variants[v];
         bool hw = v == HK_VS_VARIANT_HW;
         bool last = v == last_variant;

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
            shader->info.vs.use_prolog = !(key && key->vs.skip_prolog);
            shader->info.vs.attribs_read =
               nir->info.inputs_read >> VERT_ATTRIB_GENERIC0;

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

                  /* Correctly handling GPL + pipeline-robustness requires
                   * runtime changes, so derive the level from the enabled
                   * device features exactly as the vertex prolog does
                   * (hk_cmd_draw.c:3200-3208) rather than pessimising every
                   * pipeline to D3D.  Hardcoding D3D here made every vertex
                   * fetch emit an out-of-bounds select even when the
                   * application never asked for robustness; the two paths
                   * must agree anyway, since a monolithic VS and a prologue
                   * fetch the same attributes.
                   */
                  .level =
                     (dev->vk.enabled_features.robustBufferAccess2 ||
                      dev->vk.enabled_features.pipelineRobustness)
                        ? AGX_ROBUSTNESS_D3D
                     : dev->vk.enabled_features.robustBufferAccess
                        ? AGX_ROBUSTNESS_GL
                        : AGX_ROBUSTNESS_DISABLED,
               };

               if (dev->dev.chip == AGX_CHIP_G17P)
                  agx_nir_lower_vbo_raw(clone, attribs, agx_rs,
                                        !key->vs.static_strides);
               else
                  agx_nir_lower_vbo(clone, attribs, agx_rs,
                                    !key->vs.static_strides);

               unsigned nr = DIV_ROUND_UP(
                  BITSET_LAST_BIT(shader->info.vs.attrib_components_read), 4);
               agx_nir_lower_non_monolithic_uniforms(clone, nr);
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
         for (unsigned samples = 2; samples <= 4; samples *= 2) {
            key->fs.g17p_samples = samples;
            if (!hk_g17p_unrolls_sample_shading(nir, &key->fs)) {
               ralloc_free(nir);
               hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
               /* Same contract as above: not a legal code for any caller of
                * hk_compile_shaders(). */
               return vk_error(dev, VK_ERROR_UNKNOWN);
            }
         }
      }
      key->fs.g17p_samples = 0;

      result = hk_fs_sample_source_init(obj, nir, key, info, features,
                                        static_set_mask);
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
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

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
   return hk_compile_shader_impl(dev, info, state, features, allocator, NULL,
                                 shader_out);
}

struct hk_api_shader *
hk_border_twin(struct hk_device *dev, struct hk_api_shader *obj)
{
   struct hk_border_source *src = obj->border_source;
   struct hk_api_shader *twin = p_atomic_read(&src->twin);
   if (twin)
      return twin;

   simple_mtx_lock(&src->lock);
   if (!src->twin) {
      struct blob_reader reader;
      blob_reader_init(&reader, src->nir, src->nir_size);
      nir_shader *nir = nir_deserialize(NULL, &agx_nir_options, &reader);
      if (nir) {
         struct vk_shader_compile_info info = {
            .stage = obj->vk.stage,
            .flags = src->flags,
            .next_stage_mask = src->next_stage_mask,
            .nir = nir,
            .robustness = &src->robustness,
            .set_layout_count = src->set_layout_count,
         };
         struct hk_api_shader *built = NULL;
         if (hk_compile_shader_impl(dev, &info, NULL, NULL, NULL, src,
                                    &built) == VK_SUCCESS)
            p_atomic_set(&src->twin, built);
      }
   }
   twin = src->twin;
   simple_mtx_unlock(&src->lock);
   return twin;
}

static void
nir_opts(nir_shader *nir, void *data)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);

      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);

      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  .limit = 8,
                  .expensive_alu_ok = true,
                  .discard_ok = true,
               });

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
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

static VkResult
hk_compile_shaders(struct vk_device *vk_dev, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   nir_shader *shaders[shader_count];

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

      hk_lower_nir(dev, nir, info->robustness, is_multiview,
                   info->next_stage_mask, info->set_layout_count,
                    info->set_layouts, hk_features);

      if (dev->dev.chip == AGX_CHIP_G17P) {
         enum hk_nir_widen_16bit_varyings_mode mode = 0;

         if (nir->info.stage == MESA_SHADER_FRAGMENT) {
            mode = HK_NIR_WIDEN_16BIT_INPUTS;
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

      if (dev->dev.chip == AGX_CHIP_G17P)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, hk_widen_integer_io,
                  nir_metadata_control_flow, NULL);

      shaders[i] = nir;
   }

   /* A complete raster pipeline without a fragment shader cannot consume
    * user varyings.  Remove them before AGX assigns the unlinked UVS layout,
    * while preserving fixed-function outputs such as position and any XFB
    * writes.  Besides avoiding pointless vertex work, this keeps the G17P
    * backend on its native immediate-index UVSW form; the dynamic UVS index
    * is only needed when a later fragment shader may still choose the
    * interpolation-class ordering.
    *
    * Do not apply this to pipeline libraries: their pre-raster shader can be
    * linked with a fragment library later. */
   if (dev->dev.chip == AGX_CHIP_G17P && shader_count > 0 &&
       hk_pipeline_has_no_fragment_shader(state)) {
      nir_shader *last = shaders[shader_count - 1];
      if (last->info.stage <= MESA_SHADER_GEOMETRY)
         NIR_PASS(_, last, nir_remove_outputs, MESA_SHADER_FRAGMENT,
                  BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32), 0);
   }

   nir_opt_varyings_bulk(shaders, shader_count, true, UINT32_MAX, UINT32_MAX,
                         nir_opts, NULL);

   /* Only a complete pipeline known to have no fragment shader can fix an
    * empty interpolation contract. A pre-raster library or shader object
    * must retain draw-time UVS indices for its eventual fragment consumer. */
   if (dev->dev.chip == AGX_CHIP_G17P && shader_count > 0 &&
       hk_pipeline_has_no_fragment_shader(state)) {
      nir_shader *last = shaders[shader_count - 1];
      if (last->info.stage <= MESA_SHADER_GEOMETRY) {
         last->info.known_interpolation_qualifiers = true;
         last->info.linear_varyings = 0;
         last->info.perspective_varyings = 0;
      }
   }

   for (uint32_t i = 0; i < shader_count; i++) {
      VkResult result =
         hk_compile_shader_impl(dev, &infos[i], state, features, pAllocator,
                                NULL, (struct hk_api_shader **)&shaders_out[i]);
      if (result != VK_SUCCESS) {
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < i; j++)
            hk_api_shader_destroy(&dev->vk, shaders_out[j], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = i + 1; j < shader_count; j++)
            ralloc_free(infos[j].nir);

         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         return result;
      }
   }

   /* G17P links a fragment shader with its epilog into one program, a full
    * compile. Do it for the state a complete pipeline fixes now, rather than
    * at the first draw on the recording thread. */
   if (dev->dev.chip == AGX_CHIP_G17P && state && shader_count == 2 &&
       infos[0].stage == MESA_SHADER_VERTEX &&
       infos[1].stage == MESA_SHADER_FRAGMENT) {
      hk_prelink_pipeline_fragment(
         dev, container_of(shaders_out[0], struct hk_api_shader, vk),
         container_of(shaders_out[1], struct hk_api_shader, vk), state);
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

static VkResult
hk_deserialize_shader(struct hk_device *dev, struct blob_reader *blob,
                      struct hk_shader *shader, bool absent,
                      bool cache_candidate)
{
   struct hk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));

   struct agx_shader_info b_info;
   blob_copy_bytes(blob, &b_info, sizeof(b_info));

   struct agx_vdm_state_update_program_info agx3_vdm_state_update;
   if (!hk_agx3_vdm_program_cache_deserialize(blob,
                                               &agx3_vdm_state_update))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   const uint32_t code_size = blob_read_uint32(blob);
   const uint32_t data_size = blob_read_uint32(blob);
   if (blob->overrun)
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
      shader->agx3_vdm_state_update = agx3_vdm_state_update;
      shader->b.info.binary_size = 0;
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
   shader->agx3_vdm_state_update = agx3_vdm_state_update;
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
   src->nir = blob->overrun ? NULL : malloc(src->nir_size);
   if (!src->nir) {
      free(src);
      return blob->overrun ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT
                           : VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memcpy(src->nir, nir, src->nir_size);
   simple_mtx_init(&src->lock, mtx_plain);

   hk_foreach_variant(obj, shader) {
      if (shader->compiled)
         src->ready_mask |= BITFIELD_BIT(shader - obj->variants);
   }
   obj->sample_source = src;
   return VK_SUCCESS;
}

static VkResult
hk_border_source_deserialize(struct hk_api_shader *obj,
                             struct blob_reader *blob)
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
   const void *nir = blob_read_bytes(blob, src->nir_size);
   src->nir = blob->overrun ? NULL : malloc(src->nir_size);
   if (!src->nir) {
      free(src);
      return blob->overrun ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT
                           : VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memcpy(src->nir, nir, src->nir_size);
   simple_mtx_init(&src->lock, mtx_plain);
   obj->border_source = src;
   return VK_SUCCESS;
}

static VkResult
hk_deserialize_api_shader_impl(struct vk_device *vk_dev,
                               struct blob_reader *blob,
                               uint32_t binary_version,
                               const VkAllocationCallbacks *pAllocator,
                               bool cache_candidate,
                               struct vk_shader **shader_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);

   if (!hk_agx3_shader_binary_version_supported(binary_version))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   mesa_shader_stage stage = blob_read_uint8(blob);
   const unsigned variant_flags = blob_read_uint8(blob);
   const bool sample_variants = variant_flags & 1;
   const bool has_source = variant_flags & 2;
   const bool has_mono = variant_flags & 4;
   const bool has_border_source = variant_flags & 8;
   const bool border_emulating = variant_flags & 16;
   if (blob->overrun || stage >= MESA_SHADER_STAGES || variant_flags > 31 ||
       (has_source && !sample_variants) ||
       ((variant_flags & 7) && (stage != MESA_SHADER_FRAGMENT ||
                                dev->dev.chip != AGX_CHIP_G17P)))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* Compiled with a custom-border emulation that this GPU, with no sampler
    * needing it, leaves out: refuse it, so the caller compiles the shader
    * without it (a cache entry is replaced, not reused). */
   if (border_emulating &&
       !p_atomic_read(&hk_device_physical(dev)->border_emulation))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   size_t size = hk_api_shader_size(stage, sample_variants);

   struct hk_api_shader *obj =
      vk_shader_zalloc(&dev->vk, &hk_shader_ops, stage, pAllocator, size);

   if (obj == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   obj->g17p_sample_variants = sample_variants;
   obj->border_emulating = border_emulating;

   hk_foreach_variant(obj, shader) {
      VkResult result;
      const uint8_t marker = blob_read_uint8(blob);
      if (marker == HK_SERIALIZED_COMPILED ||
          marker == HK_SERIALIZED_ABSENT) {
         result = hk_deserialize_shader(dev, blob, shader,
                                        marker == HK_SERIALIZED_ABSENT,
                                        cache_candidate);
      } else {
         result = vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }

      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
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
         shader->g17p_mono_nir = blob->overrun ? NULL : malloc(mono_size);
         if (!shader->g17p_mono_nir) {
            const VkResult result = blob->overrun
               ? VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT
               : VK_ERROR_OUT_OF_HOST_MEMORY;
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_error(dev, result);
         }
         memcpy(shader->g17p_mono_nir, mono_nir, mono_size);
         shader->g17p_mono_nir_size = mono_size;
         memcpy(&shader->g17p_mono_key, mono_key,
                sizeof(shader->g17p_mono_key));
      }
   }

   if (has_border_source) {
      VkResult result = hk_border_source_deserialize(obj, blob);
      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }
   }

   VkResult result = hk_shader_prepare_device_for_stage(dev, stage);
   if (result != VK_SUCCESS) {
      hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
      return result;
   }

   *shader_out = &obj->vk;
   return VK_SUCCESS;
}

static struct hk_shader_binary_cache_entry *
hk_shader_binary_cache_find_locked(struct hk_device *dev,
                                   const void *binary, size_t binary_size,
                                   uint32_t binary_version)
{
   for (unsigned i = 0; i < HK_SHADER_BINARY_CACHE_MAX; ++i) {
      struct hk_shader_binary_cache_entry *entry =
         dev->shader_binary_cache.entries[i];

      if (entry && entry->binary_version == binary_version &&
          entry->binary_size == binary_size &&
          memcmp(entry->binary, binary, binary_size) == 0)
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
   obj->border_emulating = src_obj->border_emulating;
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
      const struct hk_border_source *from = src_obj->border_source;
      struct hk_border_source *src = calloc(1, sizeof(*src));
      void *nir = src ? malloc(from->nir_size) : NULL;
      if (!nir) {
         free(src);
         hk_fs_sample_source_destroy(obj->sample_source);
         vk_shader_free(&dev->vk, pAllocator, &obj->vk);
         hk_shader_binary_cache_entry_unref(dev, entry);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      *src = *from;
      memcpy(nir, from->nir, from->nir_size);
      src->nir = nir;
      src->twin = NULL;
      simple_mtx_init(&src->lock, mtx_plain);
      obj->border_source = src;
   }

   for (unsigned i = 0; i < hk_api_num_variants(src_obj); ++i) {
      struct hk_shader *dst = &obj->variants[i];
      const struct hk_shader *src = &src_obj->variants[i];

      *dst = *src;
      memset(&dst->linked, 0, sizeof(dst->linked));
      dst->only_linked = NULL;
      dst->bo = NULL;
      /* The clone owns its own copy of the inline-blend NIR. */
      dst->g17p_mono_nir = NULL;
      dst->g17p_mono_nir_size = 0;
      if (src->g17p_mono_nir) {
         dst->g17p_mono_nir = malloc(src->g17p_mono_nir_size);
         if (dst->g17p_mono_nir) {
            memcpy(dst->g17p_mono_nir, src->g17p_mono_nir,
                   src->g17p_mono_nir_size);
            dst->g17p_mono_nir_size = src->g17p_mono_nir_size;
         }
      }
      simple_mtx_init(&dst->linked.lock, mtx_plain);
      /* Every compiled variant links on demand, including one whose main
       * compiled to zero bytes. */
      dst->linked.lazy_ht = src->compiled;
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

   simple_mtx_lock(&dev->shader_binary_cache.lock);
   struct hk_shader_binary_cache_entry *entry =
      hk_shader_binary_cache_find_locked(dev, binary, binary_size,
                                         binary_version);
   if (entry)
      entry->refcount++;
   bool cache_has_room = false;
   if (!entry) {
      for (unsigned i = 0; i < HK_SHADER_BINARY_CACHE_MAX; ++i) {
         if (!dev->shader_binary_cache.entries[i]) {
            cache_has_room = true;
            break;
         }
      }
   }
   simple_mtx_unlock(&dev->shader_binary_cache.lock);

   /* Entries remain installed until device destruction. A full-cache miss
    * cannot gain a slot, so decode directly with the caller's allocator.
    * Existing hits still share their template; racing insertions below keep
    * their locked recheck when a slot was available at this first lookup. */
   if (!entry && !cache_has_room)
      return hk_deserialize_api_shader_impl(
         vk_dev, blob, binary_version, pAllocator, false, shader_out);

   VkResult result;
   if (entry) {
      blob->current = blob->end;
      result = hk_shader_binary_cache_clone(dev, entry, pAllocator, shader_out);
   } else {
      struct blob_reader template_blob = *blob;
      struct vk_shader *template_vk = NULL;
      result = hk_deserialize_api_shader_impl(
         vk_dev, &template_blob, binary_version, NULL, true, &template_vk);

      if (result == VK_NOT_READY) {
         /* The probe released its partial CPU-only object. Re-read the
          * original blob with the final allocator, including the explicit
          * device callbacks used by pipeline-cache imports. */
         return hk_deserialize_api_shader_impl(
            vk_dev, blob, binary_version, pAllocator, false, shader_out);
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
            new_entry->binary_version = binary_version;
            new_entry->shader = template_obj;
            new_entry->refcount = 2; /* cache plus the wrapper below */

            simple_mtx_lock(&dev->shader_binary_cache.lock);
            entry = hk_shader_binary_cache_find_locked(
               dev, binary, binary_size, binary_version);
            if (entry) {
               entry->refcount++;
            } else {
               for (unsigned i = 0; i < HK_SHADER_BINARY_CACHE_MAX; ++i) {
                  if (!dev->shader_binary_cache.entries[i]) {
                     dev->shader_binary_cache.entries[i] = new_entry;
                     entry = new_entry;
                     new_entry = NULL;
                     break;
                  }
               }
            }
            simple_mtx_unlock(&dev->shader_binary_cache.lock);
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
               vk_dev, blob, binary_version, pAllocator, false, shader_out);
         }
      } else if (result == VK_SUCCESS) {
         hk_api_shader_destroy(vk_dev, template_vk, NULL);
         result = hk_deserialize_api_shader_impl(
            vk_dev, blob, binary_version, pAllocator, false, shader_out);
      }
   }

   return result;
}

static void
hk_shader_serialize(struct vk_device *vk_dev, const struct hk_shader *shader,
                    struct blob *blob)
{
   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   blob_write_bytes(blob, &shader->b.info, sizeof(shader->b.info));
   if (!hk_agx3_vdm_program_cache_serialize(
          blob, &shader->agx3_vdm_state_update))
      return;

   blob_write_uint32(blob, shader->code_size);
   blob_write_uint32(blob, shader->data_size);
   blob_write_bytes(blob, shader->code_ptr, shader->code_size);
   blob_write_bytes(blob, shader->data_ptr, shader->data_size);
}

static bool
hk_api_shader_serialize(struct vk_device *vk_dev,
                        const struct vk_shader *vk_shader, struct blob *blob)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   const struct hk_fs_sample_source *src = obj->sample_source;
   bool mono = false;
   hk_foreach_variant(obj, shader)
      mono |= shader->g17p_mono_nir != NULL;
   const struct hk_border_source *border = obj->border_source;
   blob_write_uint8(blob, vk_shader->stage);
   blob_write_uint8(blob, obj->g17p_sample_variants | (src ? 2 : 0) |
                             (mono ? 4 : 0) | (border ? 8 : 0) |
                             (obj->border_emulating ? 16 : 0));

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
         }
      }
   }

   /* A shader compiled without custom-border emulation keeps what its
    * emulating twin compiles from. */
   if (border) {
      blob_write_uint8(blob, border->has_key);
      blob_write_bytes(blob, &border->key, sizeof(border->key));
      blob_write_uint32(blob, border->flags);
      blob_write_uint32(blob, border->next_stage_mask);
      blob_write_bytes(blob, &border->robustness, sizeof(border->robustness));
      blob_write_uint32(blob, border->features);
      blob_write_uint32(blob, border->set_layout_count);
      blob_write_uint8(blob, border->static_set_mask);
      blob_write_uint32(blob, border->nir_size);
      blob_write_bytes(blob, border->nir, border->nir_size);
   }

   return !blob->out_of_memory;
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

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache,
                           uint32_t createInfoCount,
                           const VkGraphicsPipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   VkResult result = vk_common_CreateGraphicsPipelines(
      device, pipelineCache, createInfoCount, pCreateInfos, pAllocator,
      pPipelines);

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
                            nr_samples_shaded);
}

struct hk_linked_shader *
hk_fast_link_part(struct hk_device *dev, bool fragment, struct hk_shader *main,
                  struct agx_shader_part *main_part,
                  struct agx_shader_part *prolog, struct agx_shader_part *epilog,
                  unsigned nr_samples_shaded)
{
   struct hk_linked_shader *s = rzalloc(NULL, struct hk_linked_shader);
   if (!s)
      return NULL;
   if (!agx_fast_link(&s->b, &dev->dev, fragment,
                      main_part ? main_part : &main->b, prolog, epilog,
                      nr_samples_shaded)) {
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
