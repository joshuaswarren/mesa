/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "poly/nir/poly_nir.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "agx_pack.h"
#include "agx_usc.h"
#include "agx_uvs.h"
#include "agx_vdm_state_update_core.h"

#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_identity_copy4.h"
#include "hk_nir_tensor_ops.h"
#include "hk_pack_loop_bound.h"
#include "hk_private.h"
#include "hk_nir_lower_mesh.h"

#include "nir_xfb_info.h"
#include "nir.h"
#include "shader_enums.h"
#include "vk_pipeline_cache.h"

#include "nir_defines.h"

#include "vk_shader.h"

static inline bool
hk_local_read_tilebuffer(enum agx_chip chip)
{
   return agx_chip_local_read_tilebuffer(chip) ||
          (agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2 &&
           agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2);
}

struct hk_physical_device;
struct hk_compute_pair_info;
struct hk_compute_pair_producer;
struct hk_pipeline_compilation_ctx;
struct vk_descriptor_set_layout;
struct vk_graphics_pipeline_state;
struct vk_pipeline_cache;
struct vk_pipeline_layout;
struct vk_pipeline_robustness_state;
struct vk_shader_module;

struct hk_tess_info {
   enum tess_primitive_mode mode : 8;
   enum gl_tess_spacing spacing  : 8;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct hk_tess_info) == 4, "packed");

static struct hk_tess_info
hk_tess_info_merge(struct hk_tess_info a, struct hk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   /* Just merge by OR'ing the raw bits */
   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));

   x |= y;

   struct hk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

struct hk_shader_info {
   union {
      struct {
         uint32_t attribs_read;
         BITSET_DECLARE(attrib_components_read, AGX_MAX_ATTRIBS * 4);
         bool use_prolog;
         /* G17P: the shader places the three vertices of a draw that starts
          * at vertex 0 and instance 0 by the vertex index alone, on a
          * triangle covering the whole clip-space square in front of the
          * viewer (hk_vs_covers_clip_square()). */
         bool covers_clip_square;
         /* Per-pipeline vertex input robustness (enum agx_robustness_level).
          * Valid only when has_vertex_robustness is true; shader objects leave
          * it false so draw-time prolog/index robustness derives from enabled
          * device features. */
         uint8_t vertex_robustness;
         bool has_vertex_robustness;
         /* The vertex shader reads neither gl_DrawID nor gl_BaseInstance or
          * gl_InstanceID separately: any instance read enters solely through
          * gl_InstanceIndex (base_instance + instance_id). Consecutive
          * indirect draws with identical vertex/index parameters and
          * contiguous firstInstance can then coalesce into one instanced draw
          * when no vertex binding uses VK_VERTEX_INPUT_RATE_INSTANCE. */
         bool instance_index_only;
         uint8_t _pad[3];
      } vs;

      struct {
         struct agx_interp_info interp;
         struct agx_fs_epilog_link_info epilog_key;

         bool reads_sample_mask;
         bool post_depth_coverage;
         bool uses_sample_shading;
         bool early_fragment_tests;
         bool writes_memory;

         /* Rasterization samples the G17P coverage updates are compiled for */
         uint8_t g17p_samples;

         /* Every colour output is provably in [0, 1]
          * (agx_nir_fs_colour_outputs_unit_range), allowing blend epilogs to
          * elide redundant UNORM/sRGB source clamps. */
         bool colour_unit_range;

         /* AGX3: the main part's depth/stencil test selector was folded to
          * "this part tests" (hk_fs_key::static_tests); its epilog must not
          * discard. */
         bool static_tests;
         /* G17P: the shader may leave pixels unwritten: it discards, demotes
          * or writes the sample mask. */
         bool may_kill;
         bool m5_inline_sample_shading;
         /* G17P: the main part applies alpha-to-coverage in the coverage
          * update that tests (agx_fs_epilog_key::a2c_in_main). */
         bool a2c_in_main;
         /* Fragment shader reads gl_Layer (VARYING_SLOT_LAYER or LAYER_ID). */
         bool reads_layer;
         /* Fragment shader declares or reads any subpass input attachment. */
         bool has_input_attachments;
      } fs;

      struct {
         uint64_t tcs_per_vertex_outputs;
         uint32_t tcs_output_stride;
         uint8_t tcs_output_patch_size;
         uint8_t tcs_nr_patch_outputs;

         struct hk_tess_info info;
      } tess;

      struct poly_gs_info gs;



      /* Used to initialize the union for other stages */
      uint8_t _pad[32];
   };

   struct hk_mesh_info mesh;
   struct agx_unlinked_uvs_layout uvs;

   /* Transform feedback buffer strides */
   uint8_t xfb_stride[MAX_XFB_BUFFERS];

   mesa_shader_stage stage : 8;
   uint8_t clip_distance_array_size;
   uint8_t cull_distance_array_size;
   uint8_t set_count;

   /* Positive proof recorded before inserting the default Layer output.
    * Only original vertex/tess/geom hardware variants qualify. False is unknown.
    */
   bool default_layer_zero;

   /* External API memory writes (stores, atomics, transform feedback). */
   bool writes_external_memory;

   /* The shader samples, loads, stores or queries texel contents of an image
    * (any texture instruction or image access, bindless included). On G17P
    * a render whose pre-rasterization shaders read no image does not order
    * its vertex half after image-only barriers (hk_sync.h, HK_SYNC_GFX_IMG).
    */
   bool reads_images;

   /* The shader may write or atomically modify image texel data (PBE stores or
    * image atomics). Read-only texture/image loads leave this false. */
   bool writes_images;

   /* The bounded G17P graphics/compute path lowers one Gen9 combined
    * image/sampler to native texture/sampler state 0. Command recording joins
    * the bound descriptor set and native sampler heap into those CProg slots.
    */
   bool agx3_combined_sampler_valid;
   bool agx3_uses_root;
   bool agx3_gen1_fragment_rq;
   /* HK_ROOT_READS_* classes of root bytes the shader may read. */
   uint8_t agx3_root_reads;
   /* Bitmask of root.dynamic_buffers[] slots statically read by this shader.
    * Non-constant dynamic-buffer indexing sets HK_ROOT_READS_DYNAMIC_BUFFERS. */
   uint64_t agx3_dynbuf_reads;
   /* Bitmask of 32-bit root.push[] dwords read by this shader (UINT64_MAX on
    * non-constant push indexing). Only meaningful when HK_ROOT_READS_PUSH is set. */
   uint64_t agx3_push_read_dwords;
   /* Actual uniform address selected after stage and resource lowering. */
   unsigned agx3_root_uniform;
   bool agx3_txf_texture_valid;
   bool agx3_storage_image_valid;
   /* G18G compute: image access left on the AGX2 bindless form, which
    * silently did nothing on G18G when tested. Refused at dispatch. */
   bool g18_unlowered_image;
   bool agx3_sampled_storage_valid;
   bool agx3_indexed_sampler_valid;
   bool agx3_indexed_storage_valid;
   struct agx_g17p_combined_sampler_binding agx3_combined_sampler;
   struct agx_g17p_txf_binding agx3_txf_texture;
   struct agx_g17p_storage_image_binding agx3_storage_image;
   /* G18G: textures + storage images through per-dispatch tables (implies
    * agx3_storage_image_valid). */
   bool agx3_g18_tables_valid;
   struct agx_g18g_table_binding agx3_g18_tables;
   struct agx_g17p_sampled_storage_binding agx3_sampled_storage;
   struct agx_g17p_indexed_storage_binding agx3_indexed_storage;

   /* XXX: is there a less goofy way to do this? I really don't want dynamic
    * allocation here.
    *
    * nir_gather_xfb_info() emits at most one output per component of a
    * captured slot, and vertex-pipeline outputs occupy the slots below
    * VARYING_SLOT_VAR31 + 1. Sixty-four entries overflowed into the next
    * variant (a CTS vertex shader captures 94 outputs).
    */
   nir_xfb_info xfb_info;
   nir_xfb_output_info xfb_outputs[4 * (VARYING_SLOT_VAR31 + 1)];
};

/*
 * Hash table keys for fast-linked shader variants. These contain the entire
 * prolog/epilog key so we only do 1 hash table lookup instead of 2 in the
 * general case where the linked shader is already ready.
 */
struct hk_fast_link_key_vs {
   /* For a relocatable UVS layout (agx_unlinked_uvs_layout::relocatable),
    * the fragment shader's flat and linear inputs among the varyings the
    * vertex shader writes, which place them. Otherwise zero. First, so the
    * key gains no padding. */
   uint64_t uvs_flat, uvs_linear;

   struct agx_vs_prolog_key prolog;
};

#define HK_MAX_LOCAL_READ_BINDINGS 8

struct hk_local_read_binding {
   uint8_t ia_idx;
   uint8_t set;
   uint16_t binding;
   uint16_t elem;
   uint8_t is_ms;
   uint8_t _pad;
};

struct hk_local_read_info {
   uint8_t ia_mask;
   uint8_t ms_mask;
   uint8_t binding_count;
   bool uses_sample_shading;
   struct hk_local_read_binding bindings[HK_MAX_LOCAL_READ_BINDINGS];
};

struct hk_local_read_shader_meta {
   struct agx_fs_epilog_link_info epilog_key;
   uint8_t set_count;
   uint8_t agx3_root_reads;
   uint64_t agx3_dynbuf_reads;
   uint64_t agx3_push_read_dwords;
   bool g17p_colour_unit_range;
   bool static_tests;
   bool may_kill;
   bool a2c_in_main;
   bool early_fragment_tests;
   bool writes_memory;
   bool writes_external_memory;
   bool reads_images;
   bool writes_images;
   bool agx3_uses_root;
   bool agx3_combined_sampler_valid;
   bool agx3_txf_texture_valid;
   bool agx3_storage_image_valid;
   bool agx3_sampled_storage_valid;
   bool agx3_indexed_sampler_valid;
   bool agx3_indexed_storage_valid;
   unsigned agx3_root_uniform;
   struct agx_g17p_combined_sampler_binding agx3_combined_sampler;
   struct agx_g17p_txf_binding agx3_txf_texture;
   struct agx_g17p_storage_image_binding agx3_storage_image;
   struct agx_g17p_sampled_storage_binding agx3_sampled_storage;
   struct agx_g17p_indexed_storage_binding agx3_indexed_storage;
};

struct hk_local_read_link_key {
   int8_t ia_to_rt[HK_MAX_RTS];
   uint8_t enabled;
   uint8_t _pad[3];
};

struct hk_fast_link_key_fs {
   unsigned nr_samples_shaded;
   struct agx_fs_prolog_key prolog;
   struct agx_fs_epilog_key epilog;
   struct hk_local_read_link_key local_read;
};

/* Bounded lock-free cache of drawn immutable fast-linked variants on
 * shader->linked. Sixteen slots cover dynamic state / vertex-input prolog
 * fan-out in uber shaders (e.g. Unity/Unreal vertex shaders with >4 input
 * layouts) without falling back to shader->linked.lock and ht. Slots fill
 * monotonically under shader->linked.lock only when a variant is drawn
 * (prelinks stay in ht until drawn), after linked->fast_key,
 * linked->fast_key_hash, fast_hash[slot], and fast[slot] are initialized, and
 * are published via a release-store to fast_count. Lock-free readers
 * acquire-load fast_count once, check slot 0 directly to avoid hashing the
 * common single-variant hit, and otherwise compute the 32-bit key hash once to
 * filter slots 1..count-1 via fast_hash[] before dereferencing fast[i] and
 * comparing fast_key. Entries remain live until hk_shader_destroy(). */
#define HK_SHADER_FAST_LINK_SLOTS 16

struct hk_shader {
   struct agx_shader_part b;

   struct hk_shader_info info;
   /* Optional single-sample depth-only main with the test selector folded. */
   struct hk_shader *static_tests_variant;
   /* Root table prefix a compute shader (or native HAL200 graphics shader)
    * reads (whole table for other stages, zero when unmeasured); serialized
    * after hk_shader_info. */
   uint32_t root_descriptor_size;
   /* G17P mesh: 32-bit words each varying slot takes in the per-primitive
    * record (agx_gen1_mesh_record_layout()), serialized like the root prefix.
    * A fragment shader compiled without this mesh shader reads its
    * per-primitive inputs through hk_mesh_fs_twin(). */
   uint8_t g17p_mesh_primitive_comps[64];
   struct agx_fragment_face_2_packed frag_face;
   struct agx_counts_packed counts;

   /* Native AGX3 VertexProgramVariant state.  G17P hardware vertex shaders
    * with position and up to two ordinary varying slots populate the exact
    * no-preamble fields; other AGX3 layouts remain zero. */
   struct agx_vdm_state_update_program_info agx3_vdm_state_update;
   /* Matching VertexProgramVariant state with its per-draw constant program
    * stripped, used when the vertex preamble is hoisted into a PREGFX compute
    * dispatch for multi-draw batches. */
   struct agx_vdm_state_update_program_info agx3_vdm_state_update_no_cprog;

   struct hk_pack_loop_bound pack_loop_bound;

   const void *code_ptr;
   uint32_t code_size;
   bool code_is_bo_mapped;

   const void *data_ptr;
   uint32_t data_size;
   /* Process-unique identity of the immutable payload, shared by cache clones. */
   uint64_t constant_data_id;

   /* BO for any uploaded shader part */
   /* Code heap chunk holding the binary, at bo_offset. */
   struct agx_bo *bo;
   uint32_t bo_offset;

   /* Cache of fast linked variants */
   struct {
      simple_mtx_t lock;
      uint8_t fast_count;
      bool lazy_ht;
      struct hk_linked_shader *fast[HK_SHADER_FAST_LINK_SLOTS];
      uint32_t fast_hash[HK_SHADER_FAST_LINK_SLOTS];
      struct hash_table *ht;
   } linked;

   /* The variant was compiled (hk_compile_nir) or deserialized from a
    * compiled variant.  False only for a variant that was never compiled,
    * e.g. the software vertex variant of a shader without a tessellation or
    * geometry successor.  A compiled variant may have zero bytes of code: a
    * G17P fragment shader with no work (an empty main) is all prolog and
    * epilog, so code_size == 0 does not mean "never compiled".
    */
   bool compiled;

   /* If there's only a single possibly linked variant, direct pointer. TODO:
    * Union with the cache to save some space?
    */
   struct hk_linked_shader *only_linked;

   /* For a relocatable UVS layout linked without a prolog, the only_linked
    * program linked for each fragment layout (hk_only_linked_for_fs()),
    * keyed by struct hk_uvs_fs_key under linked.lock. */
   struct hash_table *uvs_linked;

   /* Address to the uploaded preamble section. Preambles are uploaded
    * separately from fast-linked main shaders.
    */
   uint64_t preamble_addr;

   /* Address of the start of the shader data section */
   uint64_t data_addr;

   /* The fragment main's NIR (serialized just before its backend compile or
    * right before preamble formation when g17p_mono_preoptimized is set)
    * and that compile's key, so fast-link can build one program with the
    * draw's colour epilog inlined. NULL when the shape is not eligible. */
   void *g17p_mono_nir;
   size_t g17p_mono_nir_size;
   struct nir_shader *g17p_mono_postopt_nir;
   struct agx_shader_key g17p_mono_key;
   bool g17p_mono_preoptimized;

   /* Fragment NIR with eligible color subpass input attachments lowered to
    * fb_fetch_output load_output intrinsics, so fast-link can inline the
    * colour epilog and read on-chip tile memory directly. NULL if ineligible. */
   void *local_read_nir;
   size_t local_read_nir_size;
   struct agx_shader_key local_read_key;
   struct hk_local_read_info local_read;
   struct hk_local_read_shader_meta local_read_meta;

   /* Extracted 1-thread compute NIR for a hoistable AGX3 vertex preamble, and
    * the lazily compiled compute shader built from it under linked.lock. */
   void *preamble_nir;
   size_t preamble_nir_size;
   struct hk_shader *preamble_cs;
   bool preamble_cs_attempted;
};

static inline uint64_t
hk_shader_code_va(const struct hk_shader *s)
{
   return s->bo->va->addr + s->bo_offset;
}

enum hk_vs_variant {
   /* Hardware vertex shader, when next stage is fragment */
   HK_VS_VARIANT_HW,

   /* Hardware compute shader, when next is geometry/tessellation */
   HK_VS_VARIANT_SW,

   HK_VS_VARIANTS,
};

enum hk_gs_variant {
   /* Hardware vertex shader used for rasterization */
   HK_GS_VARIANT_RAST,

   /* Main compute shader */
   HK_GS_VARIANT_MAIN,

   /* Count compute shader */
   HK_GS_VARIANT_COUNT,

   /* Pre-GS compute shader */
   HK_GS_VARIANT_PRE,

   HK_GS_VARIANTS,
};

/* clang-format off */
static const char *hk_gs_variant_name[] = {
   [HK_GS_VARIANT_RAST] = "Rasterization",
   [HK_GS_VARIANT_MAIN] = "Main",
   [HK_GS_VARIANT_COUNT] = "Count",
   [HK_GS_VARIANT_PRE] = "Pre-GS",
};
/* clang-format on */

enum hk_mesh_variant {
   /* Main compute kernel writing vertex/primitive/index records */
   HK_MESH_VARIANT_MAIN,

   /* Hardware vertex shader rasterizing those records */
   HK_MESH_VARIANT_RAST,

   /* Native object predicate/count kernel; selected only when required. */
   HK_MESH_VARIANT_PREDICATED_OBJECT,

   HK_MESH_VARIANTS,
};

/* clang-format off */
static const char *hk_mesh_variant_name[] = {
   [HK_MESH_VARIANT_MAIN] = "Main",
   [HK_MESH_VARIANT_RAST] = "Passthrough object",
   [HK_MESH_VARIANT_PREDICATED_OBJECT] = "Predicated object",
};
/* clang-format on */

static inline unsigned
hk_num_variants(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_EVAL:
      return HK_VS_VARIANTS;

   case MESA_SHADER_GEOMETRY:
      return HK_GS_VARIANTS;

   case MESA_SHADER_MESH:
      return HK_MESH_VARIANTS;

   default:
      return 1;
   }
}

/*
 * A G17P hardware vertex program whose UVS layout does not start at component
 * zero with a four-component position group. The AGX3 packer admits a dense
 * terminal output run only from five outputs up, a floor every position-
 * writing shader clears through its four position components alone, so every
 * shape below needs the sparse component-addressed staging protocol instead.
 *
 * `info` is the hardware shader being compiled and `sw_stage` the API stage it
 * serves; `xfb_outputs` says whether the pipeline records transform feedback.
 */
static inline bool
hk_g17p_sparse_vertex_outputs(const struct shader_info *info,
                              mesa_shader_stage sw_stage, bool xfb_outputs)
{
   if (info->stage != MESA_SHADER_VERTEX)
      return false;

   return info->has_transform_feedback_varyings || xfb_outputs ||
          sw_stage == MESA_SHADER_GEOMETRY ||
          /* A raster-discard TES may write only point size, leaving the
           * four position components absent just like an XFB raster VS. */
          sw_stage == MESA_SHADER_TESS_EVAL ||
          info->next_stage == MESA_SHADER_GEOMETRY ||
          /* The hardware variant of a control-point vertex shader is never
           * bound -- the software variant runs in compute -- but it is still
           * compiled, and its UVS layout is as sparse as the geometry case
           * above. Without this the AGX3 packer refuses it at st_vary #4 and
           * takes every G17P tessellation pipeline with it. */
          info->next_stage == MESA_SHADER_TESS_CTRL ||
          /* A vertex shader may legally write no gl_Position at all. The
           * four-entry UVS position group stays reserved, so its user
           * varyings are a dense run based at AGX3_UVS_POSITION_ENTRIES --
           * the same shape as the XFB and geometry cases -- but there are
           * fewer than five of them, so the dense-run admission refuses the
           * store at st_vary #4. That is the whole
           * dEQP-VK.pipeline.*.no_position.basic.*.v0* family. */
          !(info->outputs_written & VARYING_BIT_POS);
}

/*
 * An hk_api shader maps 1:1 to a VkShader object. An hk_api_shader may contain
 * multiple hardware hk_shader's, built at shader compile time. This complexity
 * implements the legacy geometry pipeline and native sample-count variants.
 */
#include "hk_2d_stencil.h"
#include "hk_byte_stencil.h"
#include "hk_compute_opt.h"

struct hk_byte_stencil_variant {
   struct hk_byte_stencil_plan plan;
   struct hk_shader shader;
};

struct hk_2d_stencil_variant {
   struct hk_2d_stencil_plan plan;
   struct hk_shader shader;
   /* For a Sobel plan, the fused Sobel + Canny NMS kernel
    * (hk_nir_build_sobel_nms()) the queue may run in place of this Sobel
    * and the NMS after it. */
   struct hk_compute_pair_producer *sobel_nms;
};

struct hk_compute_opt_variant {
   struct hk_compute_opt_plan plan;
   struct hk_shader shader;
};

struct hk_api_shader {
   struct vk_shader vk;

   /* Non-NULL only for a fresh API wrapper borrowing immutable deserialized
    * code/data from the device's bounded binary cache. */
   struct hk_shader_binary_cache_entry *binary_cache_entry;

   /* Optional compile-time packed vec4 alternates and lazy compute-pair fusion
    * state for eligible AGX3/M5 compute shaders. */
   struct hk_compute_pair_info *compute_pair;
   struct hk_compute_pair_producer *compute_pair_producer;
   struct hk_shader *identity_copy4;
   struct hk_shader *im2col_vec4;
   struct hk_shader *depthwise_vec4;
   struct hk_shader *gemm_cmat16;
   struct hk_shader *gemm_cmat32;
   struct hk_shader *gemm_cmat64;
   struct hk_identity_copy4 identity_copy4_info;

   /* Is this an internal passthrough geometry shader? */
   bool is_passthrough;

   /* Native sample-count variants: three slots on G17P, four on M5. */
   uint8_t g17p_sample_variants;

   /* Monotonic flag set whenever any published variant of this API shader
    * uses CPU-decoded combined samplers (agx3_combined_sampler_valid). */
   bool any_variant_combined_sampler;

   /* The one-sample binary compiles with the shader; the multisample ones
    * compile from this source on first use (hk_fs_build_sample_variant). */
   struct hk_fs_sample_source *sample_source;

   /* Non-NULL for a shader compiled without custom-border emulation because
    * the device had created no sampler that needs it: what its emulating
    * twin compiles from, and the twin once built (hk_border_twin). */
   struct hk_border_source *border_source;

   /* Compiled with a custom-border emulation that a device without a sampler
    * needing it would have left out (serialized; such a binary is refused
    * there, so a cache never hands it out unneeded). */
   bool border_emulating;

   /* Non-NULL for a shader compiled without image-view minLod emulation
    * because the device had created no view with minLod > baseMipLevel: what
    * its emulating twin compiles from, and the twin once built
    * (hk_min_lod_twin). */
   struct hk_border_source *min_lod_source;

   /* Compiled with image-view minLod emulation that a device without a
    * non-zero minLod view would have left out (serialized; refused there). */
   bool min_lod_emulating;

   /* In-memory only: set on a freshly compiled emulation twin produced during
    * pipeline-cache deserialization so hk_CreateGraphicsPipelines() prelinks
    * its G17P/M5 inline-blend / vertex-prolog program on the pipeline-creation
    * thread. */
   uint32_t prelink_pending;

   /* Non-NULL for an M5 shader compiled without sparse-buffer guards because
    * no sparse-residency buffer had been created yet: what its guarded twin
    * compiles from, and the twin once built (hk_sparse_bda_twin). */
   struct hk_border_source *sparse_bda_source;

   /* Compiled with sparse-buffer guards that an M5 device without any
    * sparse-residency buffer would have left out (serialized; refused there so
    * a cache never hands out a guarded binary unneeded). */
   bool sparse_bda_guarded;

   /* In-memory only: set on a minLod twin cloned from a shader whose
    * sparse_bda_source was captured before image-view minLod lowering, so a
    * later sparse_bda twin applies minLod lowering too. */
   bool sparse_bda_deferred_min_lod;

   /* Compiled with agx_nir_lower_clip_m1_1 where it rasterizes; a mesh shader
    * sets it when its device enabled depthClipControl (serialized: a binary
    * without it is refused by a device that enabled the feature). */
   bool clip_m1_1;

   /* G17P: non-NULL for a fragment shader compiled without its mesh shader
    * that reads per-primitive inputs, gl_PrimitiveID, gl_Layer or
    * gl_ViewportIndex. A mesh shader stores those in per-primitive records
    * whose layout it alone knows, so mesh draws use a twin compiled for that
    * layout from this source (same inputs as a border source); mesh_twins
    * holds the twins built so far, under mesh_source->lock. */
   struct hk_border_source *mesh_source;
   struct hk_mesh_fs_twin *mesh_twins;

   /* Non-NULL for a fragment shader whose depth/stencil feedback loop is only
    * known at draw time: what its zs_self_dep twin compiles from. */
   struct hk_border_source *fbl_source;

   /* Non-NULL for a compute shader matched as a separable 1D byte-image
    * stencil: holds the dispatch validation plan and compiled tiled variant. */
   struct hk_byte_stencil_variant *byte_stencil;

   /* Non-NULL for a compute shader matched as a 2D neighborhood / block
    * stencil: holds the dispatch validation plan and compiled tiled variant. */
   struct hk_2d_stencil_variant *stencil_2d;

   /* Non-NULL for a compute shader matched by hk_compute_opt: holds the
    * dispatch validation plan and compiled vectorized/tiled variant. */
   struct hk_compute_opt_variant *compute_opt;

   /* Non-NULL for a compute shader matched as a 3D tensor concat or
    * nearest-neighbor resample: holds zero-division vectorized alternate(s). */
   struct hk_shader *tensor_op_primary;
   struct hk_shader *tensor_op_secondary;
   struct hk_tensor_op_info tensor_op_info;

   struct hk_shader variants[];
};

/* Serialize NIR that a shader keeps in a blob of its own, compressing when
 * smaller. Caller owns *out_data (free()). */
bool hk_serialize_nested_nir(const nir_shader *nir, void **out_data,
                             size_t *out_size);

/* Deserialize NIR that a shader keeps in a blob of its own (from the shader
 * binary or the cache) to build from later. NULL unless the blob holds exactly
 * one shader of `stage` with an entrypoint. */
nir_shader *hk_deserialize_nested_nir(void *mem_ctx, const void *data,
                                      size_t size, mesa_shader_stage stage);

/* The custom-border-emulating twin of a shader with a border source, built
 * on first use. Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_border_twin(struct hk_device *dev,
                                     struct hk_api_shader *obj);

/* The image-view-minLod-emulating twin of a shader with a min_lod source,
 * built on first use. Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_min_lod_twin(struct hk_device *dev,
                                      struct hk_api_shader *obj);

/* The sparse-buffer-guarded twin of an M5 shader with a sparse_bda source,
 * built on first use once a sparse-residency buffer exists. Thread-safe; NULL
 * if it cannot be built. */
struct hk_api_shader *hk_sparse_bda_twin(struct hk_device *dev,
                                         struct hk_api_shader *obj);

/* The twin of a fragment shader with a feedback-loop source, compiled for a
 * depth/stencil feedback loop and built on first use. Thread-safe; NULL if it
 * cannot be built. */
struct hk_api_shader *hk_fbl_twin(struct hk_device *dev,
                                  struct hk_api_shader *obj);

/* The twin of a fragment shader with a mesh source that reads per-primitive
 * inputs from the records of this G17P mesh variant, built on first use.
 * Thread-safe; *out is NULL if it cannot be built. */
VkResult hk_mesh_fs_twin(struct hk_device *dev, struct hk_api_shader *obj,
                         const struct hk_shader *mesh,
                         struct hk_api_shader **out);

/* Make the `samples` variant of a dynamic-sample-count G17P fragment shader
 * available to hk_fs_variant(). Thread-safe; a no-op for other shaders. */
VkResult hk_fs_build_sample_variant(struct hk_device *dev,
                                    struct hk_api_shader *obj,
                                    unsigned samples);

/* Whether variant `idx` of a fragment shader has been completely published
 * and is safe to read locklessly (acquire-loads sample_source->ready_mask
 * when lazy sample variants are present). */
bool hk_fs_sample_variant_ready(const struct hk_api_shader *obj, unsigned idx);

void hk_shader_binary_cache_finish(struct hk_device *dev);
bool hk_shader_ensure_link_ht_locked(struct hk_shader *shader);

static inline unsigned
hk_api_num_variants(const struct hk_api_shader *obj)
{
   return obj->g17p_sample_variants ? obj->g17p_sample_variants
                                    : hk_num_variants(obj->vk.stage);
}

static inline size_t
hk_api_shader_size(mesa_shader_stage stage, unsigned samples)
{
   unsigned count = samples ? samples : hk_num_variants(stage);
   return sizeof(struct hk_api_shader) + count * sizeof(struct hk_shader);
}

#define hk_foreach_variant(api_shader, var)                                    \
   for (struct hk_shader *var = api_shader->variants;                          \
        var < api_shader->variants + hk_api_num_variants(api_shader);          \
        ++var)

static const char *
hk_variant_name(struct hk_api_shader *obj, struct hk_shader *variant)
{
   unsigned i = variant - obj->variants;
   assert(i < hk_api_num_variants(obj));

   if (obj->g17p_sample_variants) {
      static const char *names[] = {"1 sample", "2 samples", "4 samples", "8 samples"};
      return names[i];
   } else if (hk_api_num_variants(obj) == 1) {
      return NULL;
   } else if (obj->vk.stage == MESA_SHADER_GEOMETRY) {
      assert(i < ARRAY_SIZE(hk_gs_variant_name));
      return hk_gs_variant_name[i];
   } else if (obj->vk.stage == MESA_SHADER_MESH) {
      assert(i < ARRAY_SIZE(hk_mesh_variant_name));
      return hk_mesh_variant_name[i];
   } else {
      assert(i < 2);
      return i == HK_VS_VARIANT_SW ? "Software" : "Hardware";
   }
}

static struct hk_shader *
hk_only_variant(struct hk_api_shader *obj)
{
   if (!obj)
      return NULL;

   assert(hk_api_num_variants(obj) == 1);
   return &obj->variants[0];
}

static struct hk_shader *
hk_any_variant(struct hk_api_shader *obj)
{
   if (!obj)
      return NULL;

   return &obj->variants[0];
}

/* Link a complete pipeline's fragment shader for the state the pipeline
 * fixes, so its first draw finds the linked program. */
void hk_prelink_pipeline_fragment(struct hk_device *dev,
                                  const struct hk_shader *hw_vs,
                                  struct hk_api_shader *fs,
                                  const struct vk_graphics_pipeline_state *state);
void hk_prelink_object_fragment(struct hk_device *dev,
                                struct hk_api_shader *fs);
void hk_prelink_vertex(struct hk_device *dev, struct hk_api_shader *vs,
                       const struct hk_api_shader *fs,
                       const struct vk_graphics_pipeline_state *state,
                       bool hw_program, bool sw_program);

static inline struct hk_shader *
hk_fs_variant(struct hk_api_shader *obj, unsigned samples)
{
   if (!obj)
      return NULL;

   assert(obj->vk.stage == MESA_SHADER_FRAGMENT);
   if (obj->g17p_sample_variants)
      assert(samples == 0 || samples == 1 || samples == 2 || samples == 4 ||
             (samples == 8 && obj->g17p_sample_variants == 4));
   if (!obj->g17p_sample_variants)
      return hk_only_variant(obj);

   return &obj->variants[samples > 1 ? util_logbase2(samples) : 0];
}

static struct hk_shader *
hk_main_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_MAIN];
}

static struct hk_shader *
hk_count_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_COUNT];
}

static struct hk_shader *
hk_pre_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_PRE];
}

static struct hk_shader *
hk_main_mesh_variant(struct hk_api_shader *obj)
{
   assert(obj->vk.stage == MESA_SHADER_MESH);
   return &obj->variants[HK_MESH_VARIANT_MAIN];
}

#define HK_MAX_LINKED_USC_SIZE                                                 \
   (AGX_USC_PRESHADER_LENGTH + AGX_USC_FRAGMENT_PROPERTIES_LENGTH +            \
    AGX_USC_REGISTERS_LENGTH + AGX_USC_SHADER_LENGTH + AGX_USC_SHARED_LENGTH + \
    AGX_USC_SAMPLER_LENGTH + (AGX_USC_UNIFORM_LENGTH * 9))

struct hk_linked_shader {
   struct agx_linked_shader b;

   /* A specialized fragment executable may own a different constant program
    * and uniform layout. Its launch source lives as long as this executable. */
   struct hk_shader *variant_source;

   /* Immutable G17P compute-program templates keyed by uniform-range shape.
    * Entries are published lock-free while command buffers record in
    * parallel and are released with this linked executable. */
   void *g17p_compute_templates;

   /* M5 compute loaders retain their exact native load schedule. */
   void *m5_compute_templates;

   /* G17P stage programs of this executable, one per uniform-range layout,
    * patched with each draw's range addresses (struct hk_g17p_gfx_loader). */
   void *g17p_gfx_loaders;

   /* Inline-immediate vertex Ioto programs for push-only vertex shaders
    * (struct hk_g17p_inline_push_loader), published lock-free. */
   void *g17p_inline_push_loaders;

   /* True if the VS prolog uses software indexing, either for geom/tess or
    * adjacency primitives.
    */
   bool sw_indexing;

   /* True when sw_indexing is set purely because the topology carries
    * adjacency, i.e. the bound program is still the hardware vertex shader
    * and only fetches its own indices. The geometry/tessellation case, where
    * the software vertex shader runs as a compute kernel, is a different
    * shape and keeps sw_indexing with this clear. */
   bool sw_indexing_hw_vs;

   /* Absolute uniform-half base selected by the fragment epilog key for its
    * dynamic blend constants. Zero means the standard half4 ABI. */
   uint16_t g17p_blend_constant_base;
   uint16_t g17p_emrt_heap_base;

   /* The pipeline-statistics fragment prolog loads its counter address from
    * the descriptor root even when the application fragment shader does not. */
   bool g17p_prolog_uses_root;

   /* The fragment program is an inline-blend program on the API shader's
    * layout that reads uniforms the API shader's compile does not record as
    * read (hk_g17p_inline_blend_reads_recorded()), so the API shader's
    * root-uniform usage does not describe it. */
   bool g17p_unrecorded_reads;

   /* Linked fragment executable reads color input attachments directly from
    * on-chip tile memory instead of texture descriptors. */
   bool uses_local_read_tile;

   /* Linked fragment executable is translucent solely because it writes a
    * proper non-empty subset of the bound colour attachments without reading
    * the tilebuffer, blending, logic ops, partial channel/sample masks, or
    * spilling. Eligible for per-stream opaque/punch-through HSR promotion. */
   bool partial_mrt_opaque_eligible;
   bool m5_cf_general_varyings_ok;
   uint8_t partial_mrt_written_mask;

   /* An inline-blend fragment program that forms its own constant program
    * (hk_g17p_inline_epilog_part()) has its own uniform layout: this shader
    * describes it, and the draw takes the program's launch (uniform ranges,
    * constant program, scratch) from it instead of the API shader. Owned by
    * this linked shader; NULL when the API shader's layout applies. */
   struct hk_shader *g17p_layout;

   /* Distinct from hk_shader::counts due to addition of cf_binding_count, which
    * is delayed since it depends on cull distance.
    */
   struct agx_fragment_shader_word_0_packed fs_counts;

   /* Baked USC words to bind this linked shader */
   struct {
      uint8_t data[HK_MAX_LINKED_USC_SIZE];
      size_t size;
   } usc;

   /* Colour attachments written by a fast-linked fragment program
    * (hk_fs_color_written()), cached once at link time. */
   uint8_t fs_color_written;

   /* Cached 32-bit hash of fast_key (identical to shader->linked.ht's hash),
    * initialized before publishing into shader->linked.fast[]. */
   uint32_t fast_key_hash;

   /* Immutable fast-link key for lock-free lookups on shader->linked.
    * Initialized before publishing into shader->linked.fast[]. */
   union {
      struct hk_fast_link_key_vs vs;
      struct hk_fast_link_key_fs fs;
   } fast_key;
};

static inline size_t
hk_fast_link_key_size(mesa_shader_stage stage)
{
   if (stage == MESA_SHADER_VERTEX)
      return sizeof(struct hk_fast_link_key_vs);
   assert(stage == MESA_SHADER_FRAGMENT);
   return sizeof(struct hk_fast_link_key_fs);
}

static inline uint32_t
hk_shader_fast_link_key_hash(const void *key, size_t key_size)
{
   return _mesa_hash_data(key, key_size);
}

static inline struct hk_linked_shader *
hk_shader_fast_link_lookup_lockfree_hashed(const struct hk_shader *shader,
                                           const void *key, size_t key_size,
                                           uint32_t *hash_out,
                                           bool *hash_valid_out)
{
   if (hash_valid_out)
      *hash_valid_out = false;

   const uint8_t count =
      __atomic_load_n(&shader->linked.fast_count, __ATOMIC_ACQUIRE);
   if (!count)
      return NULL;

   /* Fast path for slot 0: avoids computing a full-key hash for single-variant
    * shaders and dominant variants. */
   struct hk_linked_shader *cand0 = shader->linked.fast[0];
   if (memcmp(&cand0->fast_key, key, key_size) == 0)
      return cand0;

   if (count == 1)
      return NULL;

   const uint32_t key_hash = hk_shader_fast_link_key_hash(key, key_size);
   if (hash_out && hash_valid_out) {
      *hash_out = key_hash;
      *hash_valid_out = true;
   }

   for (unsigned i = 1; i < count; ++i) {
      if (shader->linked.fast_hash[i] != key_hash)
         continue;
      struct hk_linked_shader *cand = shader->linked.fast[i];
      if (memcmp(&cand->fast_key, key, key_size) == 0)
         return cand;
   }
   return NULL;
}

static inline struct hk_linked_shader *
hk_shader_fast_link_lookup_lockfree(const struct hk_shader *shader,
                                    const void *key, size_t key_size)
{
   return hk_shader_fast_link_lookup_lockfree_hashed(shader, key, key_size,
                                                     NULL, NULL);
}

static inline void
hk_shader_fast_link_promote_locked(struct hk_shader *shader,
                                   struct hk_linked_shader *linked)
{
   simple_mtx_assert_locked(&shader->linked.lock);
   const uint8_t count = shader->linked.fast_count;
   if (count >= HK_SHADER_FAST_LINK_SLOTS)
      return;
   for (unsigned i = 0; i < count; ++i) {
      if (shader->linked.fast[i] == linked)
         return;
   }
   shader->linked.fast_hash[count] = linked->fast_key_hash;
   shader->linked.fast[count] = linked;
   /* Release-store fast_count LAST so lock-free readers acquire-loading
    * fast_count observe fast_hash[0..count], fast[0..count], and each
    * linked->fast_key on weakly ordered architectures (ARM64). */
   __atomic_store_n(&shader->linked.fast_count, (uint8_t)(count + 1),
                    __ATOMIC_RELEASE);
}

static inline void
hk_shader_fast_link_publish_locked_hashed(struct hk_shader *shader,
                                          struct hk_linked_shader *linked,
                                          const void *key, size_t key_size,
                                          uint32_t key_hash, bool promote_fast)
{
   simple_mtx_assert_locked(&shader->linked.lock);
   memcpy(&linked->fast_key, key, key_size);
   linked->fast_key_hash = key_hash;
   if (_mesa_hash_table_insert_pre_hashed(shader->linked.ht, key_hash,
                                          &linked->fast_key, linked) &&
       promote_fast) {
      hk_shader_fast_link_promote_locked(shader, linked);
   }
}

static inline void
hk_shader_fast_link_publish_locked(struct hk_shader *shader,
                                   struct hk_linked_shader *linked,
                                   const void *key, size_t key_size,
                                   bool promote_fast)
{
   const uint32_t key_hash = hk_shader_fast_link_key_hash(key, key_size);
   hk_shader_fast_link_publish_locked_hashed(shader, linked, key, key_size,
                                             key_hash, promote_fast);
}

struct hk_linked_shader *hk_get_fast_linked(struct hk_device *dev,
                                            struct hk_shader *shader,
                                            void *key);

/* Executable resource requirements may differ from the API shader's after
 * specialization. Use this for both loader and surrounding launch records. */
static inline struct hk_shader *
hk_linked_shader_source(struct hk_shader *source,
                        const struct hk_linked_shader *linked)
{
   if (linked && linked->variant_source)
      return linked->variant_source;
   if (linked && linked->g17p_layout)
      return linked->g17p_layout;
   return source;
}

/* `main_part`, when non-NULL, replaces main->b as the linked main part
 * (the inline-blend monolithic fragment program); main still supplies the
 * API shader's uniform and resource layout. */
struct hk_linked_shader *hk_fast_link_part(struct hk_device *dev, bool fragment,
                                           struct hk_shader *main,
                                           struct agx_shader_part *main_part,
                                           struct agx_shader_part *prolog,
                                           struct agx_shader_part *epilog,
                                           unsigned nr_samples_shaded,
                                           const uint8_t *uvs_map);
/* A copy of `api` whose code, uniform layout and constant program are
 * `part`'s (an inline-blend program with its own constant program); takes
 * ownership of part->binary. */
struct hk_shader *hk_g17p_layout_shader_create(struct hk_device *dev,
                                               const struct hk_shader *api,
                                               struct agx_shader_part *part);
/* Like hk_g17p_layout_shader_create(), and replaces fragment resource metadata
 * with api->local_read_meta for a monolithic tile-memory local_read program. */
struct hk_shader *
hk_g17p_layout_shader_create_local_read(struct hk_device *dev,
                                        const struct hk_shader *api,
                                        struct agx_shader_part *part);
void hk_g17p_layout_shader_destroy(struct hk_device *dev,
                                   struct hk_shader *layout);

struct hk_linked_shader *hk_fast_link(struct hk_device *dev, bool fragment,
                                      struct hk_shader *main,
                                      struct agx_shader_part *prolog,
                                      struct agx_shader_part *epilog,
                                      unsigned nr_samples_shaded);

/* Link a non-fragment program. A hardware vertex program with a relocatable
 * UVS layout (agx_unlinked_uvs_layout::relocatable) places its varyings for
 * a fragment shader with these flat and linear inputs. */
struct hk_linked_shader *hk_fast_link_vertex(struct hk_device *dev,
                                             struct hk_shader *main,
                                             struct agx_shader_part *prolog,
                                             uint64_t flat, uint64_t linear);

/* A relocatable hardware vertex program that links without a prolog (the
 * post-tessellation or geometry raster program) linked for a fragment shader
 * with these flat and linear inputs, cached on the shader. Otherwise
 * shader->only_linked. */
struct hk_linked_shader *hk_only_linked_for_fs(struct hk_device *dev,
                                               struct hk_shader *shader,
                                               uint64_t flat, uint64_t linear);

struct hk_linked_shader *
hk_fast_link_fragment_variant(struct hk_device *dev,
                              const struct hk_shader *source,
                              const struct agx_shader_part *part,
                              const struct agx_fs_epilog_key *key);

extern const struct vk_device_shader_ops hk_device_shader_ops;

uint64_t
hk_physical_device_compiler_flags(const struct hk_physical_device *pdev);

bool hk_vertex_scratch_needs_compute(const struct agx_device *dev,
                                     const struct hk_shader *shader);

uint32_t
hk_graphics_max_scratch_B(const struct agx_device *dev, mesa_shader_stage stage);

/* The bounded native CProg shape both graphics stages admit: imported
 * uniform inputs stored in, and exactly filling, the preamble's TPS frame,
 * with a known staging footprint. */
static inline bool
hk_g17p_native_cprog_qualified(const struct agx_shader_info *info)
{
   return info->has_preamble && info->preamble_size &&
          info->agx3_preamble_staging_known && info->nr_preamble_gprs &&
          info->nr_preamble_gprs <= 256 &&
          (info->preamble_scratch_size ==
              info->agx3_preamble_inputs.storage_bytes ||
           agx3_cprog_static_spill_info_valid(info)) &&
          (!!info->agx3_preamble_inputs.count ==
           info->agx3_preamble_tps_inputs);
}

/* Whether a compiled compute shader's constant program (preamble) satisfies
 * the CDM launch contract on G17P or M5. Shared between compile-time fallback
 * (hk_compile_nir()) and record-time validation
 * (hk_g17p_compute_shader_supported()) so any kernel whose preamble dispatch
 * would refuse (including texture/sampler state promotion, scratch/local-size
 * caps, or staging metadata) falls back cleanly to compiling without a
 * preamble. */
static inline bool
hk_agx3_compute_cprog_supported(enum agx_chip chip, bool native_preamble,
                                mesa_shader_stage stage,
                                const struct hk_shader_info *hk_info,
                                const struct agx_shader_info *info,
                                unsigned max_spill_B)
{
   if (!info->has_preamble && info->preamble_scratch_size == 0)
      return true;

   const bool tex_sampler_ok =
      info->texture_state_count == 0 && !info->uses_sampler_heap &&
      (info->sampler_state_count == 0 ||
       ((hk_info->agx3_txf_texture_valid ||
         hk_info->agx3_storage_image_valid ||
         hk_info->agx3_sampled_storage_valid ||
         hk_info->agx3_indexed_storage_valid ||
         hk_info->agx3_indexed_sampler_valid) &&
        info->sampler_state_count == 1));

   return (agx_chip_g17_m5(chip) || native_preamble) &&
          stage == MESA_SHADER_COMPUTE &&
          info->agx3_staging_known &&
          info->agx3_preamble_staging_known &&
          info->scratch_size <= max_spill_B &&
          info->local_size <= 32768 &&
          info->preamble_scratch_size <= max_spill_B &&
          info->preamble_scratch_size >=
             info->agx3_preamble_inputs.storage_bytes &&
          tex_sampler_ok &&
          (agx_chip_g17_m5(chip) || hk_g17p_native_cprog_qualified(info));
}

/* Whether a hardware vertex shader should attempt a native vertex constant
 * program (preamble).
 *
 * A native vertex constant program imports its inputs through thread-private
 * storage (preamble_scratch_size > 0). On M5, any vertex-stage TPS allocation
 * sets cs->m5_vertex_tps and forces the vertex half to keep the full
 * render-subqueue prefix instead of overlapping earlier fragment work through
 * stage prefixes. When the kernel advertises stage-prefix overlap on M5 (both
 * DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS and either
 * DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES or
 * DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2, matching queue submission
 * admission in hk_queue.c), omit the vertex constant program so non-spilling
 * hardware vertex shaders stay free of TPS and stage-prefix overlap can engage
 * (vertex shaders whose main body spills still set cs->m5_vertex_tps). API
 * vertex shaders receive driver-resolvable descriptors and push data through
 * uniform DMA (vs_dma), while GS raster and native TES variants keep their
 * root and descriptor pointers for direct loads. When the kernel lacks the
 * full stage-prefix submission capability on M5, preserve the existing vertex
 * constant program. */
static inline bool
hk_m5_stage_prefixes(enum agx_chip chip, uint64_t features)
{
   return agx_chip_g17_m5(chip) &&
          (features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) &&
          (features & (DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES |
                       DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2));
}

static inline bool
hk_allow_vs_cprog(enum agx_chip chip, bool native_preamble, uint64_t features,
                  bool hw,
                  mesa_shader_stage stage, bool agx3_gen1_fragment_rq)
{
   const bool m5_cprog = agx_chip_g17_m5(chip) &&
                         !hk_m5_stage_prefixes(chip, features);
   return (native_preamble || m5_cprog) && hw &&
          stage == MESA_SHADER_VERTEX && !agx3_gen1_fragment_rq;
}

/* Whether a hardware vertex shader that hk_allow_vs_cprog() refuses because
 * the M5 kernel advertises stage prefixes may still take its native vertex
 * constant program when its main body uses TPS.
 *
 * The constant program costs a render its vertex-over-fragment overlap only
 * through the vertex TPS it adds. A vertex shader whose main body spills or
 * uses scratch already has vertex TPS of its own, which sets
 * cs->m5_vertex_tps for every render that draws with it, so the constant
 * program costs it no overlap. hk_compile_nir() compiles such a shader
 * without the constant program first, and compiles it again with one only
 * when that compile uses TPS. */
static inline bool
hk_m5_vs_cprog_beside_main_tps(enum agx_chip chip, uint64_t features, bool hw,
                               mesa_shader_stage stage,
                               bool agx3_gen1_fragment_rq)
{
   return hk_m5_stage_prefixes(chip, features) && hw &&
          stage == MESA_SHADER_VERTEX && !agx3_gen1_fragment_rq;
}

static inline enum agx_robustness_level
hk_vertex_robustness_from_vk(VkPipelineRobustnessBufferBehaviorEXT behavior)
{
   switch (behavior) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
      return AGX_ROBUSTNESS_DISABLED;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
      return AGX_ROBUSTNESS_GL;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
      return AGX_ROBUSTNESS_D3D;
   default:
      UNREACHABLE("Invalid VkPipelineRobustnessBufferBehaviorEXT");
   }
}

static inline enum agx_robustness_level
hk_vertex_robustness_level(const struct hk_device *dev,
                           const struct hk_shader *vs,
                           VkPipelineRobustnessBufferBehaviorEXT vi_robustness)
{
   if (vs && vs->info.vs.has_vertex_robustness) {
      if (vi_robustness !=
          VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT)
         return hk_vertex_robustness_from_vk(vi_robustness);
      return (enum agx_robustness_level)vs->info.vs.vertex_robustness;
   }

   if (dev->vk.enabled_features.robustBufferAccess2)
      return AGX_ROBUSTNESS_D3D;
   if (dev->vk.enabled_features.robustBufferAccess)
      return AGX_ROBUSTNESS_GL;
   return AGX_ROBUSTNESS_DISABLED;
}

/* A null uniform buffer is based at the zero page, which spans
 * maxUniformBufferRange, so null descriptors need no bounds when uniform
 * buffer robustness is disabled. Null storage buffers still need them to
 * discard stores. */
static inline nir_address_format
hk_ubo_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   return robustness == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
             ? nir_address_format_64bit_global_32bit_offset
             : nir_address_format_64bit_bounded_global;
}

/* G17P and Gen10 descriptor sets carry the 5-component SSBO address format
 * with the sparse residency map slot (matching hk_nir_lower_descriptors_ex()). */
static inline bool
hk_ssbo_addr_has_map(enum agx_chip chip)
{
   return agx_chip_g17p_or_m5(chip) ||
          agx_chip_descriptor_generation(chip) == AGX_DESCRIPTOR_GENERATION_10;
}

static inline bool
hk_cmat_robust_ssbo(bool feature_enabled,
                    const struct vk_pipeline_robustness_state *rs)
{
   return feature_enabled &&
          (rs->storage_buffers !=
              VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
           rs->null_storage_buffer_descriptor);
}

static inline nir_address_format
hk_buffer_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness,
                      bool null_descriptor, bool map_metadata)
{
   /* A null buffer descriptor has a zero range.  Preserve that range through
    * explicit-I/O lowering even when ordinary robustness is disabled so null
    * loads return zero and null stores are discarded before touching the
    * read-only zero page. */
   if (null_descriptor)
      return map_metadata ? nir_address_format_64bit_bounded_global_map
                          : nir_address_format_64bit_bounded_global;

   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
      return map_metadata ? nir_address_format_64bit_global_32bit_offset_map
                          : nir_address_format_64bit_global_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
      return map_metadata ? nir_address_format_64bit_bounded_global_map
                          : nir_address_format_64bit_bounded_global;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

bool hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage,
                        unsigned nr_vbos, unsigned uniform_base);

bool hk_nir_version_aligned_robust_loops(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust, bool soft_fault);

bool hk_nir_g16_version_aligned_robust_loops(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust);

bool hk_nir_layout_has_descriptors(
   const nir_shader *nir, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts);

bool
hk_nir_lower_descriptors_ex(nir_shader *nir,
                            const struct vk_pipeline_robustness_state *rs,
                            uint32_t set_layout_count,
                            struct vk_descriptor_set_layout *const *set_layouts,
                            bool sparse_buffer_residency,
                            bool sparse_soft_unmapped,
                            bool defer_sparse_ssbo,
                            bool ssbo_addr_has_map,
                            uint64_t sparse_ro_offset, bool scaled_sampling,
                            bool sampler_has_lod_bias, bool d3d_nearest_mip,
                            bool coherent_images_in_memory,
                            bool m5_store_window,
                            bool lower_array_cube_lod_query,
                            bool gen5_shadow_gather_border);

/* Whether hk_nir_lower_descriptors() clamps descriptor array indices to their
 * binding. Code that relies on a handle staying inside its binding checks
 * this. */
bool hk_desc_index_clamped(const struct vk_pipeline_robustness_state *rs);

bool
hk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool sparse_buffer_residency,
                         bool sparse_soft_unmapped,
                         uint64_t sparse_ro_offset, bool scaled_sampling,
                         bool sampler_has_lod_bias, bool d3d_nearest_mip,
                         bool coherent_images_in_memory,
                         bool m5_store_window,
                         bool lower_array_cube_lod_query,
                         bool gen5_shadow_gather_border);

/* Whether a sparse-residency soft-fault device guards any storage-buffer
 * store of this shader before its descriptors are lowered: a store whose
 * binding the shader can read back (hk_nir_lower_descriptors_ex()). */
bool hk_nir_has_sparse_guarded_ssbo_stores(nir_shader *nir);

bool
hk_nir_lower_sparse_ssbo_derefs(nir_shader *nir,
                                nir_address_format ssbo_addr_format,
                                bool sparse_soft_unmapped,
                                uint64_t sparse_ro_offset);

VkResult hk_compile_shader(struct hk_device *dev,
                           struct vk_shader_compile_info *info,
                           const struct vk_graphics_pipeline_state *state,
                           const struct vk_features *features,
                           const VkAllocationCallbacks *pAllocator,
                           struct hk_api_shader **shader_out);

void hk_preprocess_nir_internal(struct vk_physical_device *vk_pdev,
                                nir_shader *nir);

void hk_api_shader_destroy(struct vk_device *vk_dev,
                           struct vk_shader *vk_shader,
                           const VkAllocationCallbacks *pAllocator);

const nir_shader_compiler_options *
hk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs);

struct hk_api_shader *hk_meta_shader(struct hk_device *dev,
                                     hk_internal_builder_t builder, void *data,
                                     size_t data_size, VkResult *result);
struct spirv_to_nir_options
hk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs);

/* True when a native TES ray query runs in Poly's compute variant. */
bool hk_tes_ray_queries_in_compute(const struct hk_device *dev);

/* Lower a G17P task shader, after hk_lower_nir(), to the compute kernel of
 * the software task stage. */
void hk_g17p_lower_task_kernel(nir_shader *nir);
nir_shader *hk_build_predicated_mesh_object(enum agx_chip chip);
nir_shader *hk_build_task_mesh_object(enum agx_chip chip);

/* Lower provably non-overflowing 32-bit scalar uadd_sat(term, k) to iadd.nuw. */
bool hk_nir_lower_aligned_uadd_sat(nir_shader *nir);
bool hk_nir_merge_bounded_scalar_stores(nir_shader *nir);

/* Lower naturally aligned robust2 UBO loads via 64-byte record (or vec4
 * element) bounds checks. */
bool hk_lower_aligned_ubo_nir(nir_shader *nir, uint8_t static_set_mask);

/* Pre-explicit-IO SSBO/UBO load/store vectorization. Preserves SSBO element
 * bit size when robustness is active so explicit IO keeps exact bounds-check
 * granularity, and guards sparse SSBO stores against crossing page boundaries. */
bool hk_nir_pre_lower_vectorize(nir_shader *nir, nir_variable_mode modes,
                                nir_variable_mode robust_modes,
                                bool defer_sparse_store_guard,
                                bool preserve_ssbo_bit_size);

/* Lower bounded SSBO stores directly to vector store_global before
 * nir_lower_explicit_io scalarizes them into per-component branches. */
bool hk_nir_lower_bounded_ssbo_vector_stores(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   nir_address_format addr_format);

/* Drop mem/PBE-to-texture fences with no later consumer in the shader, where
 * the command stream orders image writes between dispatches and passes. */
bool hk_nir_opt_dead_tex_fences(nir_shader *nir, const struct hk_device *dev);

/* Merge adjacent reorderable 32-bit buffer word reads into vector loads. */
bool hk_nir_merge_buffer_words(nir_shader *nir);

/* Canonicalize usub_sat(bound, 3) limits and rewrite sibling main-program
 * bounds checks to reuse them so the raw descriptor size can die. */
bool hk_nir_share_bound_limits(nir_shader *nir);

/* Merge adjacent buffer loads on G16G without soft faults. */
bool hk_nir_g16_merge_bounded_loads(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust);

/* Lazily compile and cache the 1-thread compute shader for a hoistable AGX3
 * vertex preamble. Returns NULL if the vertex shader has no hoistable preamble
 * or compilation fails. */
struct hk_shader *hk_shader_get_preamble_cs(struct hk_device *dev,
                                            struct hk_shader *vs);

struct blob;
struct blob_reader;

void hk_shader_serialize(struct vk_device *vk_dev,
                         const struct hk_shader *shader, struct blob *blob);
VkResult hk_deserialize_shader(struct hk_device *dev, struct blob_reader *blob,
                               struct hk_shader *shader, bool absent,
                               bool cache_candidate);

struct hk_descriptor_set_layout;
struct vk_descriptor_set_layout;
bool hk_sampler_deref_known_no_custom_border(
   const nir_deref_instr *deref,
   const struct hk_descriptor_set_layout *const *hk_layouts,
   struct vk_descriptor_set_layout *const *vk_layouts,
   uint32_t set_layout_count);
