/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/macros.h"

#include "util/list.h"
#include "agx_abi.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_pack.h"
#include "agx_tilebuffer.h"
#include "agx_uvs.h"
#include "libagx_dgc.h"
#include "pool.h"
#include "shader_enums.h"

#include "asahi/compiler/agx3_ioto_uniform_program.h"
#include "asahi/compiler/agx_mesh_abi.h"
#include "hk_agx3_ioto_program_core.h"
#include "asahi/genxml/agx3_cmdstream.h"
#include "asahi/lib/agx3_compute_program_core.h"
#include "asahi/lib/agx_ppp_hal200_graphics_core.h"
#include "asahi/lib/agx_ppp_hal300_graphics_core.h"
#include "asahi/lib/agx_ppp_viewport_payload_core.h"
#include "asahi/lib/agx_vdm_hal200_bind_tail_core.h"
#include "asahi/lib/agx_vdm_mesh_core.h"
#include "asahi/lib/agx_va_runtime_hole.h"
#include "asahi/libagx/query.h"
#include "hk_query_oq.h"

#include "hk_private.h"
#include "hk_barrier.h"
#include "hk_conditional_render_core.h"
#include "hk_early_reject.h"
#include "hk_fragment_main_tests.h"
#include "hk_shader.h"
#include "hk_compute_pair.h"
#include "hk_sync.h"
#include "hk_render_pack.h"
#include "hk_tess_batch.h"

#include "hk_cmd_pool.h"
#include "hk_cs_root_size.h"
#include "hk_descriptor_set.h"
#include "hk_drm_render_core.h"
#include "hk_g17p_patch.h"
#include "hk_ioto_arena_core.h"
#include "hk_nir_root_size.h"
#include "hk_pipeline_statistics_core.h"

#include "asahi/lib/agx_nir_lower_vbo.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

#include "vk_command_buffer.h"

#include <stdio.h>

/* Largest per-thread scratch frame of a kernel that may overlap the
 * application dispatches around it. 64 unordered dispatches of 4096 threads
 * take as long as ordered ones with 512 bytes per thread and five times as
 * long with 1 KB. */
#define HK_M5_OVERLAP_MAX_SCRATCH_B 512

void *hk_cmd_buffer_emit_cdm_terminate(struct hk_cmd_buffer *cmd,
                                       void *current);
void *hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd,
                                       void *current);

struct set;
struct hk_buffer;
struct hk_cmd_bo;
struct hk_cmd_pool;
struct hk_image_view;
struct hk_push_descriptor_set;
struct hk_ray_tracing_pipeline;
struct hk_api_shader;
struct hk_shader;
struct hk_linked_shader;
struct agx_usc_builder;
struct vk_shader;

/* Dynamic graphics state subset consumed by hk_g17p_build_native_bind_tail().
 * Kept separate from dyn->generation so unrelated dynamic state changes
 * (blend constants, vertex input, color write masks, etc.) never thrash the
 * HAL200 bind tail or its memo. */
struct hk_g17p_bind_tail_dyn_state {
   VkViewport viewports[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS];
   VkRect2D scissors[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS];
   struct vk_stencil_test_face_state stencil_front;
   struct vk_stencil_test_face_state stencil_back;
   uint32_t rasterization_stream;
   uint32_t line_width_raw;
   uint32_t depth_bias_constant_raw;
   uint32_t depth_bias_clamp_raw;
   uint32_t depth_bias_slope_raw;
   VkDepthClampRangeEXT depth_clamp_range;
   VkDepthClampModeEXT depth_clamp_mode;
   uint8_t depth_bias_representation;
   uint8_t viewport_count;
   uint8_t scissor_count;
   uint8_t depth_clip_enable;
   uint8_t polygon_mode;
   uint8_t cull_mode;
   uint8_t front_face;
   uint8_t line_mode;
   uint8_t depth_compare_op;
   uint8_t domain_origin;
   uint8_t rasterization_samples;
   bool depth_clip_negative_one_to_one;
   bool rasterizer_discard_enable;
   bool depth_clamp_enable;
   bool depth_bias_enable;
   bool depth_bias_exact;
   bool depth_test_enable;
   bool depth_write_enable;
   bool depth_bounds_test_enable;
   bool stencil_test_enable;
};

/* A complete but unpublished HAL200 state update.  The referenced VDM state
 * is command-buffer-owned.  The scissor/depth records stay inline until the
 * draw chooses its live stream, so preparation cannot perturb stream-local
 * indices or make firmware-visible bytes reachable early. */
struct hk_g17p_prepared_bind_tail {
   /* Hot per-draw validation fields grouped at the front so
    * hk_g17p_flush_dynamic_state_fast() and hk_g17p_emit_native_bind_tail()
    * stay in adjacent hot fields on the steady-state draw path. */
   uint64_t dynamic_generation;
   uint64_t descriptor_generation;
   uint64_t non_push_descriptor_generation;
   uint64_t non_dynbuf_descriptor_generation;
   uint64_t vertex_buffer_generation;
   uint64_t root;
   /* The fragment shader variant the tail launches, its published stage
    * program address, and the uniform-DMA set base its program was built
    * with (hk_g17p_dma_set_base()). */
   const struct hk_shader *fragment_shader;
   uint64_t fragment_program;
   uint64_t fragment_dma_set_base;
   struct hk_linked_shader *linked_vs;
   struct hk_linked_shader *linked_fs;
   uint32_t cull_word;
   uint32_t render_view_mask;
   uint16_t stencil_ref;
   uint8_t render_color_count;
   uint8_t render_active_color_mask;
   uint8_t render_samples;
   uint8_t viewport_count;
   /* Cached set index returned by hk_g17p_dma_set_index(fragment_shader), or
    * -1 when the fragment shader has no set-sourced uniform DMA span. */
   int8_t fragment_dma_set_index;
   bool in_meta;
   /* Metadata fields above (including fragment_program and cull_word) match
    * the active state. */
   bool valid;
   /* prepared->tail's embedded FS and CULL records still match
    * fragment_program and cull_word (false after an incremental standalone
    * PPP update until a full bind tail is rebuilt). */
   bool fs_record_in_tail_valid;

   /* Cold state compared only on full bind-tail checks or rebuilds. */
   struct hk_image_view *render_color0;
   struct hk_image_view *render_depth;
   struct hk_image_view *render_stencil;
   VkRect2D render_area;
   VkFormat render_depth_format;
   VkFormat render_stencil_format;
   uint32_t render_width;
   uint32_t render_height;
   uint32_t render_layer_count;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];
   uint64_t varyings;
   uint32_t varying_counts_32;
   uint32_t varying_counts_16;
   uint32_t occlusion_index;
   uint8_t topology;
   uint8_t object_type;
   uint8_t provoking;
   uint8_t occlusion_mode;
   uint8_t effective_fragment_pass_type;
   bool generate_primitive_id;
   bool force_never_in_shader;
   bool rasterizer_discard;
   struct agx_vdm_hal200_bind_tail tail;
   uint8_t scissors[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS]
                   [AGX_SCISSOR_LENGTH];
   uint8_t depth_bias[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS]
                    [AGX_DEPTH_BIAS_LENGTH];
};

/** Root descriptor table. */
struct hk_root_descriptor_table {
   /* Address of this descriptor itself. Must be first for reflection. */
   uint64_t root_desc_addr;

   /* Descriptor set base addresses. Must follow root_desc_addr to match our
    * push layout.
    */
   uint64_t sets[HK_MAX_SETS];

   union {
      struct {
         uint32_t view_index;
         uint32_t ppp_multisamplectl;

         /* Vertex input state, indexed by compacted attribute slot. The
          * bases live at the end of this arm (attrib_base below): the clamp
          * and stride tables at 32 entries exactly fill the 256 bytes the
          * three 16-entry tables used to, which keeps every later field --
          * notably the pinned pipeline_stats offsets -- where it was.
          */
         uint32_t attrib_clamps[AGX_MAX_VBUFS];
         uint32_t attrib_strides[AGX_MAX_VBUFS];

         /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
         uint64_t vertex_outputs;

         /* Address of vertex param buffer if geom/tess is used, else 0 */
         uint64_t vertex_params;

         /* Address of tessellation param buffer if tessellation used, else 0 */
         uint64_t tess_params;

         /* Address of geometry param buffer if GS is used, else 0 */
         uint64_t geometry_params;

         /* Pipeline statistics queries. This is a base address with flags. */
         uint64_t pipeline_stats;
         VkQueryPipelineStatisticFlags pipeline_stats_flags;

         float blend_constant[4];
         uint16_t no_epilog_discard;
         uint16_t _pad1;
         uint16_t api_sample_mask;
         uint16_t _pad2;
         uint16_t force_never_in_shader;
         uint16_t _pad3;
         uint16_t provoking;
         uint16_t _pad4;

         /* True if there is an API geometry shader. If false, there may still
          * be a geometry shader in use (notably for transform feedback) but it
          * should not contribute to pipeline statistics.
          */
         uint16_t api_gs;
         uint16_t _pad5;

         uint16_t rasterization_stream;
         uint16_t _pad6;

         /* Alpha-to-coverage enable for fragment shaders that write the
          * sample mask; they apply it before their own coverage update.
          * Sysval fields must sit at 4-byte offsets (root table loads). */
         uint16_t alpha_to_coverage;

         /* The pass has no attachments, so no storage backs its layers: the
          * hardware sees layer zero, while a fragment shader reading the layer
          * still gets what the vertex stage wrote. */
         uint16_t no_attachments;

         /* Mapping from varying slots written by the last vertex stage to UVS
          * indices. This mapping must be compatible with the fragment shader.
          */
         uint8_t uvs_index[VARYING_SLOT_MAX];

         /* GPU addresses of the immutable NIR constant-data blobs of the
          * bound vertex and fragment shaders, or zero if they have none. */
         uint64_t vs_constant_data_addr;
         uint64_t fs_constant_data_addr;

         /* Vertex attribute base addresses, indexed by compacted slot. */
         uint64_t attrib_base[AGX_MAX_VBUFS];
      } draw;
      struct {
         /* GPU address of the immutable NIR constant-data blob for the
          * currently bound compute shader. */
         uint64_t constant_data_addr;
         uint64_t group_count_addr;
         uint32_t base_group[3];

         /* Native G17P indirect dispatch only.  The grid helper reads the
          * threadgroup counts at group_count_addr, multiplies them by
          * grid_helper_local_size, and publishes the six-u32 launch geometry
          * at grid_helper_geometry_addr for the main record to consume.  For
          * an indirect-local grid, group_count_addr instead holds a launch
          * geometry, which the geometry copy helper publishes as it is.  Both
          * are zero for every direct dispatch and for every other chip. */
         uint64_t grid_helper_geometry_addr;

         /* Native G17P indirect dispatch whose argument buffer is a sparse
          * residency buffer: the base of that buffer's residency bitmap (a
          * struct hk_sparse_buffer_map_header followed by one bit per page),
          * and zero otherwise.  When it is set, group_count_addr names the
          * PRIMARY mapping rather than the read-only shadow, and the grid
          * helper reads the bitmap to decide whether the arguments are
          * resident, publishing a zero grid when they are not.  See
          * hk_CmdDispatchIndirect() for why the shadow cannot be read
          * directly here. */
         uint64_t grid_helper_sparse_map_addr;

         uint32_t grid_helper_local_size[3];
         uint32_t _pad_grid_helper;

         /* VK_KHR_ray_tracing_pipeline: device address of the
          * VkTraceRaysIndirectCommand2KHR record the megakernel reads its
          * shader binding tables and launch size from.  Zero for every
          * ordinary compute dispatch; the ray-tracing megakernel is the only
          * shader that loads it. */
         uint64_t trace_rays_addr;
      } cs;
   };

   /* Client push constants */
   uint8_t push[HK_MAX_PUSH_SIZE];

   /* Dynamic buffer bindings */
   struct hk_buffer_address dynamic_buffers[HK_MAX_DYNAMIC_BUFFERS];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[HK_MAX_SETS];

   /* Process-local on G17P; loaded through the root instead of cached code. */
   uint64_t printf_buffer_address;
   uint32_t mesh_draw_id;
   uint64_t mesh_grid_addr;
   uint64_t mesh_prims_query;
   uint64_t sampler_heap_address;
   uint64_t physical_sparse_map;
   uint64_t physical_sparse_base;
   uint64_t physical_sparse_size;

   /* Upper four sample positions on M5. It follows every agx3b root field,
    * so the draw arm, and with it every field after the union, keeps the
    * agx3b layout. */
   uint32_t ppp_multisamplectl_hi;

   /* M5 task draws whose grid, count or predicate live in GPU memory:
    * address of the word libagx_m5_task_dispatch writes (nonzero = execute);
    * zero for every other draw. Appended after every agx3b field. */
   uint64_t mesh_task_flag;

   /* VK_EXT_depth_clip_control: 1/2 maps clip z from [-w, w] to [0, w] in the
    * last pre-rasterization stage, 0 leaves it (agx_nir_lower_clip_m1_1). */
   float clip_z_coeff;

   /* Reserved slot (formerly G17P mesh_launch, now read from dev->rodata);
    * kept in place so AGX2 root offsets for following fields stay unchanged. */
   uint32_t _mesh_launch_reserved;

   /* G17P and M5 mesh lines: 1/64 pixel along +y in NDC for viewport 0,
    * signed by its y direction (agx_nir_lower_gen1_mesh, m5_mesh_line_bias). */
   float line_y_bias;

   /* G17P mesh-only draw: nonzero when the draw's grid is known at recording
    * and fits one launch as it is (hk_mesh_launch_whole()), so the mesh
    * workgroup IDs are the API's without reading the grid. */
   uint32_t mesh_whole;

   /* [min, max] for a depth value the fragment shader writes
    * (hk_nir_clamp_frag_depth). The viewport z bounds clamp only the
    * interpolated depth, so with depth clamp on this is the API clamp range
    * (hk_depth_clamp_bounds, the union over all viewports when there are
    * several), and [0, 1] with it off. */
   float fs_depth_clamp[2];

   /* G17P and M5 mesh draws whose shader spills its outputs
    * (hk_mesh_info::spill_B): the command buffer's slot pool. */
   struct agx_mesh_spill_root mesh_spill;

   /* Device-private overflow spinlock table for 64-bit shared atomics when
    * user shared memory leaves < 4 B below the 32 KiB threadgroup limit. */
   uint64_t shared_atomic64_locks;
};

/* The graphics arm is the larger of the two, so everything after the union --
 * push constants, dynamic buffers, the printf address -- keeps its offset when
 * a compute field is added. Growing the compute arm past it would move all of
 * them at once, which no single change should do silently. */
static_assert(sizeof(((struct hk_root_descriptor_table *)0)->cs) <=
                 sizeof(((struct hk_root_descriptor_table *)0)->draw),
              "compute root fields must not grow the root descriptor table");

/* helper macro for computing root descriptor byte offsets */
#define hk_root_descriptor_offset(member)                                      \
   offsetof(struct hk_root_descriptor_table, member)

/* Counts only these CPU upload paths, enabled by ASAHI_MESA_DEBUG=perf. */
struct hk_upload_stats {
   uint64_t draws, descriptor_binds, descriptor_noops;
   uint64_t root_uploads, root_bytes, root_reuses;
   uint64_t draw_param_uploads, draw_param_bytes, draw_param_reuses;
   uint64_t draw_id_uploads, draw_id_bytes, draw_id_reuses;
   uint64_t constant_uploads, constant_bytes, constant_reuses;
   uint64_t xfer_desc_walks;
};

#define hk_upload_stat(cmd, field, value)                                      \
   do {                                                                       \
      if (unlikely(hk_cmd_buffer_device(cmd)->dev.debug & AGX_DBG_PERF))         \
         (cmd)->state.upload_stats.field += (value);                            \
   } while (0)

/* Root bytes the fragment stage reads only through these classes of access,
 * recorded per shader in hk_shader_info::agx3_root_reads. */
enum hk_root_reads {
   /* The root's own address: the shader can then reach any root byte. */
   HK_ROOT_READS_ADDRESS = BITFIELD_BIT(0),
   /* Vertex attribute bases, clamps and strides, and the vertex shader's
    * constant data. */
   HK_ROOT_READS_VERTEX_INPUT = BITFIELD_BIT(1),
   HK_ROOT_READS_DYNAMIC_BUFFERS = BITFIELD_BIT(2),
   /* Push constants: vertex-only push updates leave fragment-visible root
    * bytes unchanged unless the fragment shader reads push constants. */
   HK_ROOT_READS_PUSH = BITFIELD_BIT(3),
   /* Compute-only positive proof (inverted polarity so older cached binaries
    * default to 0 = conservative): API workgroup has <= 256 invocations (a
    * multiple of 32), depends only on global invocation ID / zero base_group
    * (no shared/tile/scratch/ray/matrix/barrier/subgroup/local/workgroup
    * builtins, and never observes group_count_addr), so direct zero-base
    * dispatches may launch in coalesced hardware workgroups up to 256/512
    * threads that evenly divide the thread grid. */
   HK_ROOT_PROVEN_WG_COALESCE_SAFE = BITFIELD_BIT(4),
   /* Compute-only positive proof (inverted polarity so older cached binaries
    * default to 0 = conservative): no root load can reach cs.group_count_addr
    * (and HK_ROOT_READS_ADDRESS is clear), so direct zero-base dispatches need
    * not upload or dirty cs.group_count_addr when the grid changes. */
   HK_ROOT_PROVEN_CS_NO_GROUP_COUNT = BITFIELD_BIT(5),
};

/* Every root byte a draw may republish without the fragment stage observing
 * it unless the fragment shader reads that class (hk_agx3_fragment_root()), as
 * X(from, to, class) spans in ascending order. The vertex-input spans hold
 * just their fields: the clamp and stride tables are adjacent and followed by
 * vertex_outputs, and attrib_base ends the graphics arm. */
#define HK_ROOT_FRAGMENT_HIDDEN_SPANS(X)                                       \
   X(root_desc_addr, sets, HK_ROOT_READS_ADDRESS)                              \
   X(draw.attrib_clamps, draw.vertex_outputs, HK_ROOT_READS_VERTEX_INPUT)      \
   X(draw.vs_constant_data_addr, draw.fs_constant_data_addr,                   \
     HK_ROOT_READS_VERTEX_INPUT)                                               \
   X(draw.attrib_base, push, HK_ROOT_READS_VERTEX_INPUT)                       \
   X(push, dynamic_buffers, HK_ROOT_READS_PUSH)                                \
   X(dynamic_buffers, set_dynamic_buffer_start, HK_ROOT_READS_DYNAMIC_BUFFERS)

/* The HK_ROOT_READS_* classes a read of root bytes [start_B, end_B) falls
 * in. */
static inline uint8_t
hk_root_reads_of(uint64_t start_B, uint64_t end_B)
{
   uint8_t reads = 0;
#define HK_ROOT_CLASSIFY(from, to, class)                                      \
   if (start_B < hk_root_descriptor_offset(to) &&                              \
       end_B > hk_root_descriptor_offset(from))                                \
      reads |= (class);
   HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_CLASSIFY)
#undef HK_ROOT_CLASSIFY
   return reads;
}

/* Compare root bytes [start, end) without reading past either published size;
 * bytes beyond a trimmed HAL200 root's size are treated as zero. */
static inline bool
hk_root_span_matches(const uint8_t *a, size_t a_size, const uint8_t *b,
                     size_t b_size, size_t start, size_t end)
{
   const size_t a_end = start < a_size ? MIN2(end, a_size) : start;
   const size_t b_end = start < b_size ? MIN2(end, b_size) : start;
   const size_t common = MIN2(a_end, b_end);
   if (common > start && memcmp(a + start, b + start, common - start))
      return false;
   for (size_t i = common; i < a_end; ++i) {
      if (a[i] != 0)
         return false;
   }
   for (size_t i = common; i < b_end; ++i) {
      if (b[i] != 0)
         return false;
   }
   return true;
}

/* Whether two roots agree on every byte outside the hidden spans. */
static inline bool
hk_root_matches_for_fragment(const struct hk_root_descriptor_table *a,
                             size_t a_size,
                             const struct hk_root_descriptor_table *b,
                             size_t b_size)
{
   const uint8_t *ab = (const uint8_t *)a;
   const uint8_t *bb = (const uint8_t *)b;
   const size_t a_lim = MIN2(a_size, sizeof(*a));
   const size_t b_lim = MIN2(b_size, sizeof(*b));
   size_t at = 0;
#define HK_ROOT_COMPARE_BEFORE(from, to, class)                                \
   if (!hk_root_span_matches(ab, a_lim, bb, b_lim, at,                         \
                             hk_root_descriptor_offset(from)))                 \
      return false;                                                            \
   at = hk_root_descriptor_offset(to);
   HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_COMPARE_BEFORE)
#undef HK_ROOT_COMPARE_BEFORE
   return hk_root_span_matches(ab, a_lim, bb, b_lim, at, sizeof(*a));
}

/* Whether two roots agree on their push-constant bytes. */
static inline bool
hk_root_matches_push(const struct hk_root_descriptor_table *a, size_t a_size,
                     const struct hk_root_descriptor_table *b, size_t b_size)
{
   return hk_root_span_matches((const uint8_t *)a, MIN2(a_size, sizeof(*a)),
                               (const uint8_t *)b, MIN2(b_size, sizeof(*b)),
                               hk_root_descriptor_offset(push),
                               hk_root_descriptor_offset(dynamic_buffers));
}

/* Whether two roots agree on every dynamic_buffers[] slot named in mask. */
static inline bool
hk_root_matches_dynbuf_mask(const struct hk_root_descriptor_table *a,
                            size_t a_size,
                            const struct hk_root_descriptor_table *b,
                            size_t b_size, uint64_t mask)
{
   const uint8_t *ab = (const uint8_t *)a;
   const uint8_t *bb = (const uint8_t *)b;
   const size_t a_lim = MIN2(a_size, sizeof(*a));
   const size_t b_lim = MIN2(b_size, sizeof(*b));
   const size_t base = hk_root_descriptor_offset(dynamic_buffers);
   const size_t stride = sizeof(a->dynamic_buffers[0]);
   u_foreach_bit64(slot, mask) {
      const size_t start = base + slot * stride;
      if (!hk_root_span_matches(ab, a_lim, bb, b_lim, start, start + stride))
         return false;
   }
   return true;
}

/* Build the same visible-byte sequence as hk_root_matches_for_fragment().
 * Keeping this derived from the shared span list includes future root fields
 * and padding without duplicating the root ABI. Push constants sit alongside
 * bytes so shaders without HK_ROOT_READS_PUSH skip them while push-reading
 * shaders still reuse roots across vertex-input and dynamic-buffer updates. */
#define HK_ROOT_FRAGMENT_SUBTRACT(from, to, class)                             \
   -(hk_root_descriptor_offset(to) - hk_root_descriptor_offset(from))
enum {
   HK_ROOT_FRAGMENT_VISIBLE_SIZE = sizeof(struct hk_root_descriptor_table)
      HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_FRAGMENT_SUBTRACT),
};
#undef HK_ROOT_FRAGMENT_SUBTRACT

struct hk_root_fragment_snapshot {
   uint8_t bytes[HK_ROOT_FRAGMENT_VISIBLE_SIZE];
   uint8_t push[HK_MAX_PUSH_SIZE];
};

static inline void
hk_root_fragment_snapshot_store(struct hk_root_fragment_snapshot *snapshot,
                                const struct hk_root_descriptor_table *root,
                                uint32_t root_size)
{
   const size_t limit = MIN2((size_t)root_size, sizeof(*root));
   size_t at = 0, out = 0;
#define HK_ROOT_FRAGMENT_COPY(from, to, class)                                 \
   do {                                                                        \
      const size_t end = hk_root_descriptor_offset(from);                      \
      const size_t size = end - at;                                            \
      const size_t copy = at < limit ? MIN2(end, limit) - at : 0;              \
      if (copy)                                                                \
         memcpy(snapshot->bytes + out, (const uint8_t *)root + at, copy);      \
      if (copy < size)                                                         \
         memset(snapshot->bytes + out + copy, 0, size - copy);                 \
      out += size;                                                             \
      at = hk_root_descriptor_offset(to);                                      \
   } while (0);
   HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_FRAGMENT_COPY)
#undef HK_ROOT_FRAGMENT_COPY
   const size_t tail_size = sizeof(*root) - at;
   const size_t tail_copy = at < limit ? limit - at : 0;
   if (tail_copy)
      memcpy(snapshot->bytes + out, (const uint8_t *)root + at, tail_copy);
   if (tail_copy < tail_size)
      memset(snapshot->bytes + out + tail_copy, 0, tail_size - tail_copy);
   assert(out + tail_size == sizeof(snapshot->bytes));

   const size_t push_off = hk_root_descriptor_offset(push);
   const size_t push_copy =
      push_off < limit ? MIN2(sizeof(snapshot->push), limit - push_off) : 0;
   if (push_copy)
      memcpy(snapshot->push, (const uint8_t *)root + push_off, push_copy);
   if (push_copy < sizeof(snapshot->push))
      memset(snapshot->push + push_copy, 0, sizeof(snapshot->push) - push_copy);
}

static_assert(hk_root_descriptor_offset(draw.attrib_strides) ==
                    hk_root_descriptor_offset(draw.attrib_clamps) +
                       sizeof(((struct hk_root_descriptor_table *)0)
                                 ->draw.attrib_clamps) &&
                 hk_root_descriptor_offset(draw.vertex_outputs) ==
                    hk_root_descriptor_offset(draw.attrib_strides) +
                       sizeof(((struct hk_root_descriptor_table *)0)
                                 ->draw.attrib_strides),
              "only the clamp and stride tables precede vertex_outputs");
static_assert(hk_root_descriptor_offset(draw.fs_constant_data_addr) ==
                 hk_root_descriptor_offset(draw.vs_constant_data_addr) +
                    sizeof(uint64_t),
              "the fragment constant data follows the vertex constant data");
static_assert(hk_root_descriptor_offset(push) ==
                 hk_root_descriptor_offset(draw.attrib_base) +
                    sizeof(((struct hk_root_descriptor_table *)0)
                              ->draw.attrib_base),
              "attrib_base ends the graphics arm");
static_assert(hk_root_descriptor_offset(dynamic_buffers) ==
                 hk_root_descriptor_offset(push) +
                    sizeof(((struct hk_root_descriptor_table *)0)->push),
              "push constants are followed by dynamic buffers");
static_assert(hk_root_descriptor_offset(set_dynamic_buffer_start) ==
                 hk_root_descriptor_offset(dynamic_buffers) +
                    sizeof(((struct hk_root_descriptor_table *)0)
                              ->dynamic_buffers),
              "the dynamic buffer table is followed by its set starts");

/* Categories of root-table mutations since the last hk_cmd_buffer_upload_root().
 * When only PUSH, DYNBUF (within dynbuf_dirty_mask), and/or VB_{BASE,CLAMP}
 * changed and neither the fragment shader nor a general root load in the
 * vertex shader observes those bytes, the vertex launch can upload only the
 * narrow dirty slices (or patch dynamic-buffer VAs directly in Ioto) and keep
 * gfx->root and the HAL200 bind tail intact. */
enum hk_root_dirty_bits {
   HK_ROOT_DIRTY_PUSH = BITFIELD_BIT(0),
   HK_ROOT_DIRTY_DYNBUF = BITFIELD_BIT(1),
   HK_ROOT_DIRTY_VB_BASE = BITFIELD_BIT(2),
   HK_ROOT_DIRTY_VB_CLAMP = BITFIELD_BIT(3),
   HK_ROOT_DIRTY_OTHER = BITFIELD_BIT(4),
   HK_ROOT_DIRTY_BLEND_CONST = BITFIELD_BIT(5),
};

struct hk_descriptor_state {
   /* How root differs from the last uploaded root: read and written only
    * through hk_root_dirty() and the other hk_root_*() helpers below. */
   struct {
      uint8_t dirty_mask;
      bool bypass_launched;
      bool blend_const_launched;
      bool desc_rebind_launched;
      bool other_non_sets_dirty;
      uint64_t dynbuf_dirty_mask;
      uint64_t push_dirty_dwords;
   } root_change;
   uint64_t generation;
   /* Advances on every descriptor state change except hk_push_constants()
    * (set binds, dynamic offsets, push descriptors, descriptor buffers, meta
    * restores), so push-only launches and xfer_clean can track descriptor
    * resource mutations in O(1). */
   uint64_t non_push_generation;
   /* Advances on every descriptor state change except hk_push_constants() and
    * pure dynamic-offset updates (unchanged sets, layout offsets, buffer end,
    * and set contents), so root-bypass launches can prove in O(1) that no
    * non-dynbuf descriptor state visible to the fragment stage moved. */
   uint64_t non_dynbuf_generation;
   uint64_t identity_copy4_push_mask;
   struct hk_root_descriptor_table root;
   /* Immutable command-buffer storage; reset with descriptor state. Only the
    * uploaded head and tail are compared, excluding unused dynamic slots. */
   struct agx_ptr uploaded_root;
   uint32_t uploaded_root_size;
   uint64_t uploaded_root_generation;
   uint8_t uploaded_dynamic_buffer_end;
   bool uploaded_root_cpu_cached;

   /* One past the highest root.dynamic_buffers entry any bind wrote. Later
    * entries are unread by every bound layout and stay out of uploads. */
   uint8_t dynamic_buffer_end;

   uint32_t set_sizes[HK_MAX_SETS];
   struct hk_descriptor_set *sets[HK_MAX_SETS];
   uint32_t set_update_seq[HK_MAX_SETS];
   uint32_t sets_dirty;
   uint16_t fast_sets_dirty;

   /* Bitmasks of currently bound descriptor sets (sets[s] != NULL), those
    * whose layout allows update-after-bind, and those whose dynamic buffer
    * descriptors are current in root.dynamic_buffers[]. */
   uint16_t bound_sets_mask;
   uint16_t uab_sets_mask;
   uint16_t dynbuf_valid_mask;

   struct hk_push_descriptor_set *push[HK_MAX_SETS];
   uint32_t push_dirty;
   uint32_t push_active;

   /* Sets bound from a descriptor buffer (or embedded immutable samplers):
    * root.sets[] holds their address, and their contents may change until
    * the commands execute, so recording never reads them. */
   uint32_t buffer_active;

   /* Bitmask of 32-bit push-constant DWORDs written in this command buffer. */
   uint64_t push_written_dwords;
};

/* Reset a descriptor state whose unwritten regions are still zero:
 * - root.dynamic_buffers[dynamic_buffer_end..] (dynamic_buffer_end is monotonic)
 * - root.push[] when push_written_dwords == 0
 * - the root.draw union tail past root.cs for compute / ray-tracing bind points. */
static inline void
hk_descriptor_state_reset(struct hk_descriptor_state *desc, bool compute_only)
{
   static_assert(sizeof(desc->root.push) == 64 * sizeof(uint32_t),
                 "push_written_dwords must cover every dword of root.push");
   static_assert(offsetof(struct hk_descriptor_state, root.cs) +
                    sizeof(desc->root.cs) <=
                 offsetof(struct hk_descriptor_state, root.push),
                 "root.cs must precede root.push");
   static_assert(offsetof(struct hk_descriptor_state, root.push) +
                    sizeof(desc->root.push) ==
                 offsetof(struct hk_descriptor_state, root.dynamic_buffers),
                 "root.dynamic_buffers must immediately follow root.push");
   static_assert(offsetof(struct hk_descriptor_state, root.dynamic_buffers) +
                    sizeof(desc->root.dynamic_buffers) ==
                 offsetof(struct hk_descriptor_state,
                          root.set_dynamic_buffer_start),
                 "root.set_dynamic_buffer_start must follow root.dynamic_buffers");

   const bool has_push = desc->push_written_dwords != 0;
   const size_t dyn_bytes =
      (size_t)desc->dynamic_buffer_end * sizeof(desc->root.dynamic_buffers[0]);
   const size_t tail_off =
      offsetof(struct hk_descriptor_state, root.set_dynamic_buffer_start);

   if (compute_only) {
      const size_t cs_end =
         offsetof(struct hk_descriptor_state, root.cs) + sizeof(desc->root.cs);
      memset(desc, 0, cs_end);
      if (has_push)
         memset(desc->root.push, 0, sizeof(desc->root.push));
      if (dyn_bytes)
         memset(desc->root.dynamic_buffers, 0, dyn_bytes);
   } else {
      const size_t head_end =
         has_push
            ? offsetof(struct hk_descriptor_state, root.dynamic_buffers) +
                 dyn_bytes
            : offsetof(struct hk_descriptor_state, root.push);
      memset(desc, 0, head_end);
      if (!has_push && dyn_bytes)
         memset(desc->root.dynamic_buffers, 0, dyn_bytes);
   }
   memset((char *)desc + tail_off, 0, sizeof(*desc) - tail_off);
}

/* Whether root differs from the last uploaded root. */
static inline bool
hk_root_dirty(const struct hk_descriptor_state *desc)
{
   return desc->root_change.dirty_mask != 0;
}

/* Whether root differs from the last uploaded root in push constants alone. */
static inline bool
hk_root_push_only_dirty(const struct hk_descriptor_state *desc)
{
   return desc->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH;
}

/* Whether root differs from the last uploaded root only in bypassable
 * categories (push constants, dynamic buffer offsets, and/or VB attrib
 * bases/clamps). */
static inline bool
hk_root_bypass_dirty(const struct hk_descriptor_state *desc)
{
   const uint8_t dm = desc->root_change.dirty_mask;
   return dm != 0 && !(dm & (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_BLEND_CONST));
}

/* Whether root differs from the last uploaded root in blend constants alone. */
static inline bool
hk_root_blend_const_only_dirty(const struct hk_descriptor_state *desc)
{
   return desc->root_change.dirty_mask == HK_ROOT_DIRTY_BLEND_CONST;
}

/* Whether the vertex launch last published reads every root byte a draw
 * needs: the root is as uploaded, or only bypassable categories changed since
 * and that launch reads them directly without a root upload
 * (hk_root_mark_bypass_launched()). bypass_launch_fits says whether the draw
 * could take such a launch (hk_agx3_try_push_only_vs_program()). The root
 * itself stays dirty either way, so every path that reads it from the uploaded
 * copy uploads it first. */
static inline bool
hk_root_launch_current(const struct hk_descriptor_state *desc,
                       bool bypass_launch_fits)
{
   return !desc->root_change.dirty_mask ||
          (bypass_launch_fits && desc->root_change.bypass_launched);
}

/* Root changed in anything outside the bypassable categories, or in unknown
 * bytes. */
static inline void
hk_root_mark_dirty(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_OTHER;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
   desc->root_change.other_non_sets_dirty = true;
}

/* Root changed only in descriptor set pointers/tables (root.sets[],
 * root.dynamic_buffers[], and/or root.set_dynamic_buffer_start[]), leaving
 * push constants, vertex attributes, and blend constants untouched. */
static inline void
hk_root_mark_sets_dirty(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_OTHER;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Root changed only in draw.blend_constant[4]. */
static inline void
hk_root_mark_blend_const_dirty(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_BLEND_CONST;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Keep the changed push dwords alongside changes from earlier pushes. */
static inline void
hk_root_mark_push_dirty_mask(struct hk_descriptor_state *desc, uint64_t mask)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_PUSH;
   desc->root_change.push_dirty_dwords |= mask;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Root changed in its push constants at [offset, offset + size). */
static inline void
hk_root_mark_push_dirty_range(struct hk_descriptor_state *desc, uint32_t offset,
                              uint32_t size)
{
   const uint32_t first_dw = MIN2(offset >> 2, 64);
   const uint32_t end_dw = MIN2(DIV_ROUND_UP(offset + size, 4), 64);
   hk_root_mark_push_dirty_mask(
      desc, size > 0 ? BITFIELD64_RANGE(first_dw, end_dw - first_dw) : UINT64_MAX);
}

/* Root changed in its push constants (unknown range). */
static inline void
hk_root_mark_push_dirty(struct hk_descriptor_state *desc)
{
   hk_root_mark_push_dirty_mask(desc, UINT64_MAX);
}

/* Root changed only in the dynamic_buffers[] slots named by slot_mask. */
static inline void
hk_root_mark_dynbuf_dirty(struct hk_descriptor_state *desc, uint64_t slot_mask)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_DYNBUF;
   desc->root_change.dynbuf_dirty_mask |= slot_mask;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Root changed only in draw.attrib_base[] and/or draw.attrib_clamps[]
 * (with draw.attrib_strides[] unchanged). */
static inline void
hk_root_mark_vb_dirty(struct hk_descriptor_state *desc, bool base_changed,
                      bool clamp_changed)
{
   if (base_changed)
      desc->root_change.dirty_mask |= HK_ROOT_DIRTY_VB_BASE;
   if (clamp_changed)
      desc->root_change.dirty_mask |= HK_ROOT_DIRTY_VB_CLAMP;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* The vertex program was launched bypassing a root upload, and the uploaded
 * root, which still holds older values for the dirty categories, was kept. */
static inline void
hk_root_mark_bypass_launched(struct hk_descriptor_state *desc)
{
   assert(hk_root_bypass_dirty(desc));
   desc->root_change.bypass_launched = true;
}

static inline void
hk_root_mark_push_launched(struct hk_descriptor_state *desc)
{
   assert(hk_root_push_only_dirty(desc));
   hk_root_mark_bypass_launched(desc);
}

/* Root was uploaded as it is. */
static inline void
hk_root_mark_clean(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask = 0;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
   desc->root_change.other_non_sets_dirty = false;
   desc->root_change.dynbuf_dirty_mask = 0;
   desc->root_change.push_dirty_dwords = 0;
}

/* Whether a root byte span [start, end) overlaps any of the four regions that
 * may be dirty while hk_root_bypass_dirty() holds (push constants, dynamic
 * buffers, or vertex attribute bases/clamps). Any other root field (such as
 * draw.attrib_strides[]) marks HK_ROOT_DIRTY_OTHER when mutated, so a disjoint
 * span stays current in gfx->root across root-bypass launches. */
static inline bool
hk_root_span_overlaps_bypassable(uint64_t start, uint64_t end)
{
   if (end <= start)
      return false;
   const uint64_t push_lo = hk_root_descriptor_offset(push);
   const uint64_t push_hi = push_lo + HK_MAX_PUSH_SIZE;
   const uint64_t dyn_lo = hk_root_descriptor_offset(dynamic_buffers);
   const uint64_t dyn_hi =
      dyn_lo + sizeof(((struct hk_root_descriptor_table *)0)->dynamic_buffers);
   const uint64_t vb_base_lo = hk_root_descriptor_offset(draw.attrib_base);
   const uint64_t vb_base_hi =
      vb_base_lo +
      sizeof(((struct hk_root_descriptor_table *)0)->draw.attrib_base);
   const uint64_t vb_clamp_lo = hk_root_descriptor_offset(draw.attrib_clamps);
   const uint64_t vb_clamp_hi =
      vb_clamp_lo +
      sizeof(((struct hk_root_descriptor_table *)0)->draw.attrib_clamps);
   return (start < push_hi && end > push_lo) ||
          (start < dyn_hi && end > dyn_lo) ||
          (start < vb_base_hi && end > vb_base_lo) ||
          (start < vb_clamp_hi && end > vb_clamp_lo);
}

/* Whether a shader reading root_reads / dynbuf_reads / push_reads cannot
 * observe any of the root bytes currently dirty in desc. */
static inline bool
hk_root_reads_ignore_dirty(uint8_t root_reads, uint64_t dynbuf_reads,
                           uint64_t push_reads,
                           const struct hk_descriptor_state *desc)
{
   const uint8_t dm = desc->root_change.dirty_mask;
   if (!dm)
      return true;
   if (dm & (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_BLEND_CONST))
      return false;
   if (root_reads & HK_ROOT_READS_ADDRESS)
      return false;
   if ((dm & HK_ROOT_DIRTY_PUSH) && (root_reads & HK_ROOT_READS_PUSH) &&
       (!push_reads || (push_reads & desc->root_change.push_dirty_dwords)))
      return false;
   if ((dm & (HK_ROOT_DIRTY_VB_BASE | HK_ROOT_DIRTY_VB_CLAMP)) &&
       (root_reads & HK_ROOT_READS_VERTEX_INPUT))
      return false;
   if ((dm & HK_ROOT_DIRTY_DYNBUF) &&
       ((root_reads & HK_ROOT_READS_DYNAMIC_BUFFERS) ||
        (dynbuf_reads & desc->root_change.dynbuf_dirty_mask)))
      return false;
   return true;
}

struct hk_attachment {
   VkRenderingAttachmentFlagBitsKHR flags;

   VkFormat vk_format;
   struct hk_image_view *iview;

   /* The API load and store operations and the layout the pass was begun
    * with. */
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkImageLayout layout;

   VkResolveModeFlagBits resolve_mode;
   struct hk_image_view *resolve_iview;

   bool clear;
   uint32_t clear_colour[4];
};

struct hk_bg_eot {
   uint64_t usc;
   uint32_t primary_storage_B;
   uint32_t staging_storage_B;
   union {
      struct agx_counts_packed counts;
      uint64_t rsrc_spec;
   };
   /* Frame anatomy profiler (hk_frame_anatomy.h): per-RT op summary of the
    * program. Written only while HK_FRAME_ANATOMY is set; otherwise zero and
    * never read. Not part of any hardware or kernel structure. */
   uint8_t anatomy_ops[HK_MAX_RTS];
};

/* BG/EOT programs are self-addressed and may reference command-buffer pool
 * uploads, so reuse them only inside the command buffer which owns both. One
 * exact render-pass key owns its main/partial BG/EOT variants; hash collisions
 * remain harmless misses. */
#define HK_G17P_BG_EOT_CACHE_ENTRIES 16
#define HK_G17P_BG_EOT_CACHE_KEY_MAX 768
struct hk_g17p_bg_eot_dev_entry;

struct hk_g17p_bg_eot_cache_entry {
   uint8_t key[HK_G17P_BG_EOT_CACHE_KEY_MAX];
   struct hk_bg_eot program[4];
   /* frg-codegen v4: the device-lifetime entry this pass fills or reuses,
    * or NULL. */
   struct hk_g17p_bg_eot_dev_entry *dev_entry;
   uint64_t hash;
   uint16_t key_size;
   uint8_t valid_variants;
   uint8_t direct_color_resolve_variants;
   bool valid;
};

struct hk_g17p_bg_eot_cache_entry *
hk_g17p_bg_eot_cache_get(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                         bool incomplete_render_area);

struct hk_render_registers {
   uint32_t width, height, layers;
   uint32_t zls_width, zls_height;
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   struct agx_zls_control_packed zls_control, zls_control_partial;
   uint32_t depth_dimensions;
   bool process_empty_tiles;
   /* The render area is every attachment's full extent: the tile stores
    * write no pixel outside it. */
   bool whole_attachments;
   enum u_tristate dbias_is_int;

   struct {
      uint32_t dimensions;
      uint64_t buffer, meta;
      uint32_t stride, meta_stride;
   } depth;

   struct {
      uint64_t buffer, meta;
      uint32_t stride, meta_stride;
   } stencil;

   struct {
      struct hk_bg_eot main;
      struct hk_bg_eot partial;
   } bg;

   struct {
      struct hk_bg_eot main;
      struct hk_bg_eot partial;
   } eot;

   /* Frame anatomy profiler only: bit i set when colour attachment i's image
    * layout is compressed. Zero unless HK_FRAME_ANATOMY is set. */
   uint8_t color_compressed_mask;
};

struct hk_rendering_state {
   VkRenderingFlagBits flags;

   /* Reopened in-CB from a suspended instance (hk_agx3_resume_suspended_pass).
    * Begin-time direct-resolve setup was skipped while suspended, so late EOT
    * rebuilds must not switch into g17p_direct_color_resolve. */
   bool resumed_in_cb;

   /* May have written storage memory/XFB anywhere in this API pass, including
    * before a physical render split. Used only for conservative barriers. */
   bool barrier_shader_writes;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   /* Attachmentless rendering pass with no multiview. */
   bool no_attachments;

   /* The main G17P EOT writes the single-sample resolve target directly. */
   bool g17p_direct_color_resolve;
   uint8_t agx2_resolve_mask;

   /* Exact admission result for the current physical tilebuffer layout.
    * The layout is immutable after BeginRendering except for the one
    * attachmentless late-sample transition, which refreshes this value. */
   bool g17p_rt0_layout_supported;

   uint32_t color_att_count;
   /* Active attachment subset for the current API render pass instance.
    * Normally equals all bound resident attachments; during an intra-CB
    * subset continuation (hk_m5_pass_merge_begin()), inactive resident
    * attachments remain in tile memory for EOT/ZLS while draws, clears, and
    * depth/stencil tests treat them as unbound. */
   uint8_t active_color_mask;
   bool active_depth;
   bool active_stencil;
   struct hk_attachment color_att[HK_MAX_RTS];
   struct hk_attachment depth_att;
   struct hk_attachment stencil_att;

   struct agx_tilebuffer_layout tilebuffer;
   struct hk_render_registers cr;

   /* G17P precise depth store: the ZLS words for the
    * stream that ends the pass, when it is also the first stream (only) or
    * a later one (last). Depth honours storeOp there; stencil keeps the
    * forced store. zls_first_cs is the stream BeginRendering created. */
   bool zls_precise;
   struct agx_zls_control_packed zls_control_only, zls_control_last;
   const void *zls_first_cs;

   /* Track depth and stencil independently: an untouched aspect can be
    * removed from every stream even when the other aspect is cleared or
    * used. NONE/NONE aspects must retain their memory contents; eliding
    * untouched LOAD/STORE aspects also avoids redundant traffic.
    */
   VkImageAspectFlags g17p_zls_elide_mask;
   VkImageAspectFlags g17p_zls_touched;

   /* Of the touched aspects, those a draw or clear may have changed. A pass
    * that only tests an elidable aspect leaves its memory contents as they
    * were, so it keeps the load and drops the store
    * (hk_g17p_zls_elide_store()).
    */
   VkImageAspectFlags g17p_zls_written;

   /* M5: an attachment of the pass can alias a buffer or external/linear
    * resource, so its stores count as memory writes for dependency tracking
    * (HK_SYNC_GFX_MEM). */
   bool m5_attachments_reach_memory;
   /* Bloom filter of plane GPU VAs of all pass/resolve attachments. */
   uint64_t att_bloom;
   /* M5: an optimal VK_IMAGE_CREATE_ALIAS_BIT attachment was exempted from
    * m5_attachments_reach_memory because its memory had no buffer binding at
    * record time; checked against hk_device::buffer_alias_mem_gen at submit. */
   bool m5_attachments_alias_image;

   /* AGX3 dead depth/stencil store: aspects stored in this single-stream pass
    * that may become dead if overwritten before read (hk_take_pending_z_store),
    * plus empty-tile attribution split across color/resolve vs Z vs S clears. */
   VkImageAspectFlags pending_zs_store_mask;
   bool empty_tiles_other;
   bool empty_tiles_z;
   bool empty_tiles_s;

   /* G17P: colour attachments a draw or clear of the pass may write, and
    * whether a fragment shader reads the tilebuffer. See
    * hk_g17p_elide_untouched_color(). */
   uint8_t color_written;
   bool color_read;

   /* G17P: the pass's first draw was seen, and the colour attachments it
    * overwrote at every sample before anything could read them. See
    * hk_g17p_note_first_draw(). */
   bool first_draw_seen;
   uint8_t color_covered;

   /* An in-pass BY_REGION barrier with INPUT_ATTACHMENT_READ_BIT was kept in
    * this physical stream assuming tile-memory reads. Any subsequent draw that
    * falls back to texture-backed input attachment reads must split first. */
   bool kept_local_read_barrier;

   /* Partial-MRT HSR background liveness for the first stream of the pass:
    * bg_live_mask marks bound colour attachments whose initial BG contents
    * must be preserved (LOAD_OP_LOAD or LOAD_OP_CLEAR), and bg_clear_fill_rt
    * encodes 2-bit agx_epilog_clear_fill codes for LOAD_OP_CLEAR attachments
    * whose clear value can be materialized directly in the fragment epilog. */
   uint8_t bg_live_mask;
   uint16_t bg_clear_fill_rt;
};

static inline bool
hk_render_has_active_depth(const struct hk_rendering_state *render)
{
   return render->active_depth &&
          render->depth_att.vk_format != VK_FORMAT_UNDEFINED;
}

static inline bool
hk_render_has_active_stencil(const struct hk_rendering_state *render)
{
   return render->active_stencil &&
          render->stencil_att.vk_format != VK_FORMAT_UNDEFINED;
}

struct hk_index_buffer_state {
   struct hk_addr_range buffer;
   enum agx_index_size size;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum hk_dirty {
   HK_DIRTY_VB = BITFIELD_BIT(0),
   HK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
   HK_DIRTY_PROVOKING = BITFIELD_BIT(2),
   HK_DIRTY_VARYINGS = BITFIELD_BIT(3),
   HK_DIRTY_MESH_LAUNCH = BITFIELD_BIT(4),
};

/* Where a G17P graphics uniform range's source address comes from. */
enum hk_g17p_range_source {
   /* Fixed for the shader and device (heap pointers, promoted constants). */
   HK_G17P_RANGE_SOURCE_CONSTANT = 0,
   /* The graphics root plus a fixed offset. */
   HK_G17P_RANGE_SOURCE_ROOT = 1,
   HK_G17P_RANGE_SOURCE_DRAW_PARAMS = 2,
   HK_G17P_RANGE_SOURCE_DRAW_ID = 3,
   /* A bound descriptor set's address plus a fixed offset, or the zero page
    * when the set is not bound (uniform DMA spans). */
   HK_G17P_RANGE_SOURCE_SET = 4,
   /* A whole uniform DMA buffer span: the buffer whose descriptor the root
    * (dynamic buffers) or a static descriptor set holds at a fixed byte, plus
    * a fixed offset, while that buffer covers the span. */
   HK_G17P_RANGE_SOURCE_BUFFER = 5,
   /* Hoisted AGX3 vertex preamble output buffer (computed once in PREGFX). */
   HK_G17P_RANGE_SOURCE_PREAMBLE_OUT = 6,
   /* Push-constant slice inside the graphics root (uniform DMA span inside
    * root.push[]). Replays from root + offset in full-root mode, or from a
    * narrow uploaded push slice when root-bypass is active. */
   HK_G17P_RANGE_SOURCE_PUSH = 7,
   /* Vertex attribute bases (root.draw.attrib_base[]) and clamps
    * (root.draw.attrib_clamps[]). Replay from root + offset when clean, or
    * from narrow uploaded slices when only VB state moved. */
   HK_G17P_RANGE_SOURCE_ATTRIB_BASE = 8,
   HK_G17P_RANGE_SOURCE_ATTRIB_CLAMP = 9,
   /* Fragment blend constants (root.draw.blend_constant[4]). Replays from
    * root + offset in full-root mode, or from a narrow 16-byte upload when
    * only blend constants changed. */
   HK_G17P_RANGE_SOURCE_BLEND_CONST = 10,
   /* Uploaded while collecting the ranges (combined-sampler pointers,
    * spilled render-target descriptors), or a buffer span the buffer does
    * not wholly cover: not re-derivable. */
   HK_G17P_RANGE_SOURCE_UPLOADED,
};

struct hk_g17p_gfx_loader;
struct hk_g17p_inline_push_loader;

/* How a stage's uniform ranges derive from the draw state, recorded from a
 * collection by hk_g17p_graphics_uniform_ranges(), and the loader they were
 * published with. A draw with the same shader, linked executable, imageblock,
 * range-selecting state (hk_g17p_launch_flags()) and, for a fragment shader,
 * admission inputs derives its ranges from it. Every BO the loader names was
 * retained when it was recorded. */
#define HK_G17P_LAUNCH_SLOTS 32
#define HK_G17P_LAUNCH_ROOT_SET 0xff

static inline unsigned
hk_g17p_launch_slot_index(const struct hk_linked_shader *linked,
                          const struct hk_shader *hw_vs)
{
   static_assert((HK_G17P_LAUNCH_SLOTS & (HK_G17P_LAUNCH_SLOTS - 1)) == 0,
                 "HK_G17P_LAUNCH_SLOTS must be a power of two");
   uint64_t h =
      ((uint64_t)(uintptr_t)linked * UINT64_C(0x9e3779b97f4a7c15)) ^
      ((uint64_t)(uintptr_t)hw_vs * UINT64_C(0xbf58476d1ce4e5b9));
   h ^= h >> 29;
   h *= UINT64_C(0x94d049bb133111eb);
   return (unsigned)(h >> 59) & (HK_G17P_LAUNCH_SLOTS - 1);
}

struct hk_g17p_launch {
   const struct hk_shader *s;
   const struct hk_linked_shader *linked;
   const struct hk_g17p_gfx_loader *loader;
   /* Cached loader whose patch plan separates narrow bypass uploads (push or
    * VB slices) from gfx->root so steady-state bypass draws patch in O(1). */
   const struct hk_g17p_gfx_loader *bypass_loader;
   /* Cached inline-immediate vertex loader when every uniform range is a push
    * constant slice totaling 1..AGX3_INLINE_IMM_MAX_DWORDS dwords. */
   const struct hk_g17p_inline_push_loader *inline_push_loader;
   const struct hk_shader *hw_vs;
   uint16_t tile_size_px;
   uint8_t sample_size_B;
   uint8_t nr_samples;
   uint8_t topology;
   uint8_t provoking;
   uint8_t flags;
   uint8_t count;
   /* Vertex launch eligible for root-upload bypass (push constants, dynamic
    * buffer offsets, and/or VB attrib bases/clamps). */
   bool root_bypass_ok;
   /* True when the launch carries an opaque HK_G17P_RANGE_SOURCE_ROOT range
    * (gated by s->info.agx3_root_reads / agx3_dynbuf_reads on bypass). */
   bool has_general_root;
   /* Bitmask of hk_root_dirty_bits that invalidate a root-backed range in this
    * launch (0 when every range comes from sets/buffers/constants rather than
    * gfx->root), bitmask of descriptor sets referenced by SET/BUFFER/sets-only
    * ROOT ranges, and whether any BUFFER range reads root.dynamic_buffers[]. */
   uint16_t set_mask;
   uint8_t root_dirty_deps;
   /* Non-zero (8 * (1 + set_count)) when the launch's only ROOT range is the
    * offset-0 [root_desc_addr, sets[]] header and neither the shader, its
    * preamble, nor its prolog reads root_desc_addr; then a narrow sets-only
    * slice can feed that range without republishing gfx->root. */
   uint8_t root_sets_only_bytes;
   bool reads_dynbuf;
   bool root_sets_only;
   /* Fragment launch eligible for narrow 16-byte blend-constant upload bypass. */
   bool blend_const_bypass_ok;
   bool simple_sources;
   uint32_t root_src_mask;
   uint16_t push_min_B;
   uint16_t push_size_B;
   uint8_t source[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   /* Descriptor set of a SET or BUFFER range; HK_G17P_LAUNCH_ROOT_SET for a
    * BUFFER range whose descriptor is in the root. */
   uint8_t set[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint16_t start_halfs[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint16_t size_halfs[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   /* Byte of a BUFFER range's descriptor in its root or set. */
   uint16_t descriptor_B[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   /* Root/set/buffer offset, or the address of a constant range. */
   uint64_t offset[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
};

struct hk_g17p_graphics_ioto_cache_entry {
   /* The loader of the last draw, the program published from it and the
    * range addresses written into it (hk_g17p_publish_gfx_loader()). */
   const struct hk_g17p_gfx_loader *loader;
   const struct hk_g17p_gfx_loader *arm_loader;
   const struct hk_g17p_inline_push_loader *inline_push_loader;
   const struct hk_linked_shader *loader_linked;
   uint64_t loader_program;
   struct agx3_ioto_uniform_range
      loader_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint32_t inline_push_values[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t inline_draw_params[2];

   /* Inputs of the last admitted program (hk_upload_usc_words_internal()). */
   struct {
      const struct hk_shader *s;
      const struct hk_linked_shader *linked;
      const struct hk_shader *hw_vs;
      bool spills;
      uint8_t topology;
      uint8_t provoking;
   } admit;
};

/* The inputs of a G17P VertexProgramVariant state update other than the
 * pipeline address (hk_agx3_publish_vertex_state()). */
struct hk_g17p_vdm_update_key {
   const struct hk_shader *hw_vs;
   uint32_t selector;
   uint8_t draw_path;
   uint8_t provoking;
   bool rasterization_enabled;
   bool primitive_id;
   bool ordinary;
   bool selector_valid;
   bool hoisted_preamble;
};

/* A push-constant relocation in a pre-baked AGX3 vertex-stage Ioto template
 * (hk_agx3_direct_draw_fast). Every static relocation is already applied to
 * the template bytes; each push-dirty draw patches these LDIMM pairs. */
struct hk_agx3_push_ioto_reloc {
   uint64_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t short_mask;
};

struct hk_agx3_push_range_sync {
   uint8_t range;
   uint16_t rel_offset;
};

/* A root dynamic-buffer relocation in a pre-baked AGX3 vertex-stage Ioto
 * template (hk_agx3_direct_draw_fast). Patches an LDIMM pair from
 * dynbuf_ranges[dynbuf_idx] when HK_ROOT_DIRTY_DYNBUF is set. */
struct hk_agx3_dynbuf_ioto_reloc {
   uint64_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t dynbuf_idx;
   uint8_t short_mask;
};

struct hk_agx3_dynbuf_range_sync {
   uint64_t offset;
   uint16_t descriptor_B;
   uint16_t size_halfs;
   uint8_t range;
};

/* Cached steady-state direct-draw emitter for native AGX3 and M5. It checks
 * command-buffer generations in O(1) on each hk_CmdDraw() / hk_CmdDrawIndexed()
 * call so consecutive draws with
 * unchanged non-bypass state skip state-flush bookkeeping and emit identical
 * push slices, patched Ioto loaders (push constants and/or dynamic UBO
 * offsets), VDM state updates, and draw packets directly into the open
 * control stream. */
struct hk_agx3_vb_slot {
   uint32_t offset;
   uint32_t subtracted_B;
   uint16_t stride;
   uint8_t binding;
   int8_t stride_shift;
   bool valid;
};

struct hk_agx3_direct_draw_fast {
   struct hk_cs *cs;
   uint64_t cs_chunk_gpu;
   uint64_t dyn_generation;
   uint64_t non_dynbuf_generation;
   uint64_t vertex_buffer_generation;
   uint64_t root;
   uint32_t sync_epoch;
   uint32_t border_free_stages;
   uint32_t min_lod_free_stages;
   uint32_t sparse_bda_free_stages;
   uint32_t bind_tail_compact;
   uint32_t draw_state_offset;
   const struct hk_g17p_gfx_loader *loader;
   const struct hk_g17p_gfx_loader *arm_loader;
   const struct hk_g17p_inline_push_loader *inline_push_loader;
   struct hk_shader *hw_vs;
   struct hk_shader *fs;
   struct hk_linked_shader *linked_vs;
   struct hk_linked_shader *linked_fs;
   uint64_t last_vs_program;

   /* Fragment and vertex general-root read masks snapshotted at arm time so
    * bypass draws re-verify hk_root_reads_ignore_dirty() in O(1). */
   uint64_t fs_dynbuf_reads;
   uint64_t fs_push_read_dwords;
   uint64_t vs_dynbuf_reads;
   uint64_t vs_push_read_dwords;
   uint8_t fs_root_reads;
   uint8_t vs_root_reads;

   /* The linked vertex program whose bound shaders can never take this path
    * (hk_agx3_direct_draw_fast_shaders_supported()), so draws with it skip
    * re-arming. The verdict depends only on the bound shaders and this linked
    * program: cleared when a shader is bound and by hk_cmd_buffer_dirty_all(). */
   const struct hk_linked_shader *unsupported_linked_vs;

   /* Pre-packed 28-byte AGX3 VDM State Update and its pipeline template word
    * (raw_state_load_count_18 << 3). */
   uint32_t vdm_words[7];
   uint32_t vdm_raw_template;

   /* Pre-packed HAL200 direct draw header word (or indexed base header word). */
   uint32_t draw_header_word;

   /* Indexed draw keys (active when indexed == true). */
   struct hk_addr_range index_buffer;
   enum agx_index_size index_size;
   uint32_t restart_index;
   uint32_t vb_attribs_read;
   uint32_t vb_unaligned_slots;
   uint32_t last_base_vertex;
   uint32_t last_base_instance;
   uint16_t ioto_length;
   uint16_t push_min_B;
   uint16_t push_size_B;
   uint16_t vb_base_size_B;
   uint16_t vb_clamp_size_B;
   uint8_t push_reloc_count;
   uint8_t push_range_count;
   uint8_t push_inline_count;
   uint8_t draw_params_reloc_count;
   uint8_t draw_params_range;
   uint8_t dynbuf_reloc_count;
   uint8_t dynbuf_range_count;
   uint8_t vb_base_reloc_count;
   uint8_t vb_clamp_reloc_count;
   uint8_t vb_base_range;
   uint8_t vb_clamp_range;
   uint8_t vb_slot_count;
   uint8_t topology;
   bool valid;
   bool indexed;
   bool restart_enable;
   bool emit_restart_record;
   bool is_native_agx3;
   bool desc_rebind_ready;
   bool vs_template_stale;
   bool needs_bind_tail_on_vdm_update;
   bool cached_cmd_mem;
   bool vs_has_general_root;
   bool push_bypass_ready;
   bool push_inline_imm;
   bool draw_params_inline_imm;
   bool draw_params_ready;
   bool uses_base_param;
   bool dynbuf_bypass_ready;
   bool vb_has_base_source;
   bool vb_has_clamp_source;
   bool vb_base_bypass_ready;
   bool vb_clamp_bypass_ready;
   bool vb_needs_unaligned_check;
   bool root_growth_ok;
   bool uses_blend_constant;

   /* Cold template and relocation tables placed after hot scalar guards. */
   struct hk_agx3_push_ioto_reloc push_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_push_range_sync push_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint64_t push_inline_dest[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint16_t push_inline_offset[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint16_t push_inline_byte_off[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t inline_push_values[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint64_t draw_params_inline_dest[2];
   uint16_t draw_params_inline_offset[2];
   struct hk_agx3_push_ioto_reloc draw_params_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_dynbuf_ioto_reloc dynbuf_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_dynbuf_range_sync dynbuf_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   struct hk_agx3_push_ioto_reloc vb_base_relocs[4];
   struct hk_agx3_push_ioto_reloc vb_clamp_relocs[4];
   struct hk_agx3_vb_slot vb_slots[AGX_MAX_VBUFS];
   /* Pre-baked vertex-stage Ioto program with all static relocations applied. */
   uint8_t ioto_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
};
/* shortcut: more active occlusion queries fail the command buffer; grow the
 * set if a workload nests deeper. */
#define HK_MAX_ACTIVE_OCCLUSION_QUERIES 16

struct hk_graphics_state {
   /* The slot pool of mesh shaders that spill their outputs, as the root
    * gives it to them (hk_cmd_bind_mesh_spill()); zero until one is bound. */
   struct agx_mesh_spill_root mesh_spill;

   /* A bound graphics program writes external memory. */
   bool shaders_write_memory;

   struct hk_rendering_state render;
   struct hk_descriptor_state descriptors;

   enum hk_dirty dirty;
   /* CmdBindVertexBuffers is not vk_dynamic_graphics_state and therefore does
    * not advance its generation.  Prepared G17P roots snapshot this separate
    * identity so a post-BeginRendering bind cannot publish stale attrib VAs. */
   uint64_t vertex_buffer_generation;
   /* The vertex_buffer_generation that descriptors.root.draw.attrib_* were
    * last derived from (hk_flush_dynamic_state_slow()'s vertex-buffer
    * block).  A prepared bind tail records this, not the live generation:
    * a tail rebuilt outside a full flush (vkCmdBindIndexBuffer) must not
    * vouch for a root whose attrib VAs predate the latest vertex binding. */
   uint64_t root_vertex_buffer_generation;

   uint64_t root;
   /* CPU copy and published byte size of the root uploaded at root
    * (hk_cmd_buffer_upload_root()). */
   const struct hk_root_descriptor_table *root_cpu;
   uint32_t root_size;
   /* The root the fragment program was last published with, its CPU copy,
    * and its published byte size (hk_agx3_fragment_root()). */
   uint64_t fs_root;
   const struct hk_root_descriptor_table *fs_root_cpu;
   uint32_t fs_root_size;

   /* A successful equality check between the immutable root snapshots at
    * fs_root and this address. Cleared whenever fs_root is replaced.
    * fs_root_checked_push_match is true only when push[] was also proven
    * equal for this root pair. */
   uint64_t fs_root_checked_root;
   bool fs_root_checked_push_match;

   /* CPU-cached copies of the fragment-visible published bytes live in the
    * skipped cache region below; these pointer keys guard them and stay in the
    * zeroed prefix. */
   const struct hk_root_descriptor_table *root_fragment_snapshot_cpu;
   const struct hk_root_descriptor_table *fs_root_fragment_snapshot_cpu;
   /* Whether root_cpu / fs_root_cpu point into CPU write-back (AGX_BO_WRITEBACK)
    * command-pool BOs that can be compared directly without shadow snapshots. */
   bool root_cpu_cached;
   bool fs_root_cpu_cached;

   uint64_t draw_params;
   uint64_t draw_id_ptr;
   /* Hoisted AGX3 vertex preamble output VA active for the current multi-draw
    * batch, and whether the current multi-draw requested hoisting. */
   uint64_t g17p_hoisted_preamble_va;
   bool g17p_hoist_preamble_requested;
   uint32_t g17p_draw_params_value[2];
   uint32_t g17p_draw_id_value;
   bool g17p_draw_params_host_valid;
   bool g17p_draw_id_host_valid;

   uint32_t shaders_dirty;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];

   /* Stages bound to a shader compiled without custom-border emulation that
    * has an emulating twin to switch to once the device needs it. */
   uint32_t border_free_stages;

   /* Stages bound to a shader compiled without image-view minLod emulation
    * that has an emulating twin to switch to once the device needs it. */
   uint32_t min_lod_free_stages;

   /* Stages bound to an M5 shader compiled without sparse-buffer guards
    * that has a guarded twin to switch to once a sparse buffer exists. */
   uint32_t sparse_bda_free_stages;

   /* G17P: the twin of the bound fragment shader that reads its per-primitive
    * inputs from the bound mesh shader's records (hk_mesh_fs_twin()), or
    * NULL to draw with the bound fragment shader itself. */
   struct hk_api_shader *mesh_fs;

   /* The zs_self_dep twin of the bound fragment shader while a dynamic
    * depth/stencil feedback loop is enabled (hk_fbl_twin()), or NULL. */
   struct hk_api_shader *fbl_fs;

   /* Vertex buffers */
   struct hk_addr_range vb[AGX_MAX_VBUFS];
   /* Bitmask of vb[] slots with a non-zero range currently bound. */
   uint32_t bound_vb_mask;

   /* Transform feedback buffers */
   struct hk_addr_range xfb[4];

   /* Is transform feedback enabled? */
   bool xfb_enabled;

   /* Internal transform feedback offset vec4.
    *
    * TODO: Strictly could be global.
    */
   uint64_t xfb_offsets;

   /* Pointer to the GPU memory backing active transform feedback queries,
    * per-stream. Zero if no query is bound.
    */
   uint64_t xfb_query[4];
   /* Active VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT reports, per stream. */
   uint64_t prims_generated_query[4];

   struct hk_index_buffer_state index;
   enum agx_primitive topology;
   enum agx_object_type object_type;

   /* Provoking vertex 0, 1, or 2. Usually 0 or 2 for FIRST/LAST. 1 can only be
    * set for tri fans.
    */
   uint8_t provoking;

   struct {
      enum agx_visibility_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware contraint).
       */
      uint16_t index;

      /* On M5, an empty query needs only its logical availability word.
       * Assign its physical counter when the first draw needs it. */
      struct hk_query_pool *pending_pool;
      uint32_t pending_query;

      /* Recording order (hk_sync_stream::seq) of the render the active query
       * began in, 0 if none: only a query that also ends there may become
       * available with that render's retirement. */
      uint32_t begin_render_seq;

      /* D3D12 lets occlusion queries overlap and a draw counts into one
       * index, so overlapping queries share a segment counter that is added
       * to each of them once the set of active queries changes. */
      struct {
         /* The counter is assigned lazily, as for pending_pool. */
         struct hk_query_pool *pool;
         uint32_t query;
         bool precise;
         bool overlapped;
      } active[HK_MAX_ACTIVE_OCCLUSION_QUERIES];
      uint8_t active_count;
      bool in_segment;
      uint16_t segment;
   } occlusion;

   /* Fast linked shader data structures */
   uint64_t varyings;
   struct agx_varyings_vs linked_varyings;
   /* hk_g17p_smooth_varyings_supported() of the last (linked FS, hardware
    * VS, topology, provoking) it evaluated against the linked_varyings
    * above. Cleared whenever linked_varyings is reassigned. */
   struct {
      const void *linked;
      const void *vs;
      uint32_t topology;
      uint32_t provoking;
      bool valid;
      bool result;
   } g17p_smooth_memo;

   uint32_t linked_dirty;
   struct hk_linked_shader *linked[MESA_SHADER_STAGES];

   /* Effective AGX_PASS_TYPE_* selected for the active draw (hk_partial_mrt_hsr). */
   uint8_t effective_fragment_pass_type;

   /* Keep these guarded graphics caches contiguous (g17p_ioto through
    * g17p_spilled_rt_descs): hk_reset_cmd_buffer_quiesced() skips zeroing the
    * entire block and clears only the validity/identity tags of populated
    * entries (vb_format_memo is a pure function of VkFormat and stays warm).
    *
    * Exact last VS/mesh, FS, and native mesh object loader identities. These
    * are recording-only selectors; the published programs and every referenced
    * BO remain command-buffer-owned. Submission never mutates or consults this
    * cache. */
   struct hk_g17p_graphics_ioto_cache_entry g17p_ioto[3];
   uint32_t g17p_launch_valid_mask[2];
   uint32_t g17p_combined_sampler_valid_mask;
   struct hk_g17p_launch g17p_launch[2][HK_G17P_LAUNCH_SLOTS];
   /* Exact command-buffer-owned uploads for combined texture/sampler pointer
    * pairs.  Shader/material switches may revisit the same pair thousands of
    * times; a fresh upload address would otherwise force a fresh Ioto program
    * even though the GPU-visible values are identical. */
   struct {
      /* Key: descriptor-set texture word address and sampler state address. */
      uint64_t pointers[2];
      /* The uploaded pair; its texture pointer is 32-byte aligned
       * (hk_g17p_texture_state_pointer). */
      uint64_t published[2];
      uint64_t address;
   } g17p_combined_sampler_pointers[32];

   /* Dynamic graphics state snapshot for g17p_bind_tail (kept out of
    * struct hk_g17p_prepared_bind_tail so hot graphics fields stay dense).
    * Read only when g17p_bind_tail.valid or g17p_bind_tail_memo.valid /
    * viewport_valid is true. */
   struct hk_g17p_bind_tail_dyn_state g17p_bind_tail_dyn;

   /* CPU-cached copies of exactly the fragment-visible published bytes. Guarded
    * by root_fragment_snapshot_cpu / fs_root_fragment_snapshot_cpu above. */
   struct hk_root_fragment_snapshot root_fragment_snapshot;
   struct hk_root_fragment_snapshot fs_root_fragment_snapshot;

   struct hk_g17p_prepared_bind_tail g17p_bind_tail;
   /* The last complete build of g17p_bind_tail, whose other fields still
    * describe its inputs. A rebuild whose only changed inputs are the root,
    * descriptor or vertex-buffer identity (a descriptor push or vertex-buffer
    * bind) reads exactly the same state for every record except the fragment
    * record's stage program, which is recomputed from fs_fields; see
    * hk_g17p_build_native_bind_tail(). */
   struct {
      struct agx_ppp_hal200_fragment_fields fs_fields;
      /* The state block of the last build or memo rebuild: CPU copy, its
       * compact address and size. */
      const uint8_t *state_cpu;
      uint32_t state_compact;
      uint32_t state_size;
      uint32_t primary_face_words[6];
      uint32_t cull_word;
      uint32_t raster_fragment_control;
      uint16_t stencil_ref;
      uint16_t viewport_length;
      const struct hk_shader *fs;
      const struct hk_shader *hw_vs;
      bool valid;
      /* Cached viewport payload (at state_cpu + AGX_G17P_BIND_GROUP_BYTES),
       * raster_fragment_control, and prepared->scissors/depth_bias are valid
       * for reuse across material switches when viewport/scissor/depth-bias
       * state is unchanged. */
      bool viewport_valid;
   } g17p_bind_tail_memo;

   /* Per vertex-attribute slot: the last API format seen and the pipe format
    * and interchange block size hk_flush_dynamic_state_slow() derives from
    * it, which are pure functions of the format. Initialized once by vk_zalloc
    * and retained warm across command-buffer resets. */
   struct {
      VkFormat vk_format;
      enum pipe_format format;
      unsigned interchange_align;
   } vb_format_memo[AGX_MAX_VBUFS];

   /* The last VertexProgramVariant state update this command buffer encoded,
    * keyed by every encoder input except the pipeline address; see
    * hk_agx3_publish_vertex_state(). */
   struct {
      struct hk_g17p_vdm_update_key key;
      struct agx_vdm_state_update encoded;
      uint64_t pipeline_program;
      bool valid;
   } g17p_vdm_update_memo;

   /* Last complete fast-link selection for this command buffer. The shader
    * identity is part of the cache key: identical bytes owned by a different
    * shader may have a different lifetime. Guarded by .valid (cleared on reset). */
   struct {
      struct hk_shader *shader;
      struct hk_fast_link_key_vs key;
      bool valid;
   } fast_link_vs;
   struct {
      struct hk_shader *shader;
      struct hk_fast_link_key_fs key;
      uint64_t desc_gen;
      bool valid;
      /* Colour attachments the linked fragment program writes (including any
       * epilog clear-fill targets), those written by the application shader
       * itself, the stream clear-fill code snapshot used to build `key`, and
       * whether the linked program reads the tilebuffer. */
      uint8_t color_written;
      uint8_t app_color_written;
      uint16_t bg_clear_fill_rt;
      bool reads_tib;
   } fast_link_fs;

   /* Exact immutable eMRT descriptor-table upload used by every fragment
    * program in one spilled render configuration. */
   struct {
      uint8_t entries[HK_MAX_RTS][AGX_G17P_EMRT_DESCRIPTOR_SIZE];
      uint64_t address;
      uint64_t pointer;
      uint8_t color_att_count;
      bool valid;
   } g17p_spilled_rt_descs;

   bool generate_primitive_id;

   /* Tessellation state */
   struct {
      uint64_t out_draws;
      uint64_t grids;
      /* Direct thread count bounding the TES-before-GS kernel of this draw,
       * or 0 to use the indirect grid (hk_tes_direct_query_threads()). */
      uint32_t tes_direct_threads;
      struct hk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Native mesh draw state (VK_EXT_mesh_shader, native TA path). */
   struct {
      struct agx_ptr params;
      uint64_t grid, object_program, object_params;
      /* G17P multi-launch mesh draw index (0..HK_MESH_LAUNCHES_MAX-1). */
      uint32_t launch;
      /* Last uploaded G17P predicated object parameter block and the 8-byte
       * uniform0 pointer slot referencing object_params/grid. Cleared with
       * gfx->mesh on command-buffer and graphics-state resets. */
      struct {
         uint64_t grid, count, predicate;
         uint32_t draw_id, inverted, launch;
         uint64_t va;
      } last_g17p_params;
      uint64_t last_object_ptr_src;
      uint64_t last_object_ptr_va;
      /* Direct-draw API task grid, used for the object dispatch when an
       * task shader is bound. */
      uint32_t task_grid[3];
   } mesh;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;

   /* Last: its ~7 KiB Ioto template would otherwise push every hot graphics
    * field above it out of the cache lines and load offsets it had. */
   struct hk_agx3_direct_draw_fast direct_draw_fast;
};

static inline bool
hk_g17p_launch_slot_valid(const struct hk_graphics_state *gfx, unsigned stage,
                          unsigned slot)
{
   static_assert(HK_G17P_LAUNCH_SLOTS <= 32,
                 "g17p_launch_valid_mask requires <= 32 slots");
   return (gfx->g17p_launch_valid_mask[stage] & BITFIELD_BIT(slot)) != 0;
}

static inline void
hk_g17p_launch_slot_set_valid(struct hk_graphics_state *gfx, unsigned stage,
                              unsigned slot, bool valid)
{
   if (valid)
      gfx->g17p_launch_valid_mask[stage] |= BITFIELD_BIT(slot);
   else
      gfx->g17p_launch_valid_mask[stage] &= ~BITFIELD_BIT(slot);
}

static inline bool
hk_g17p_combined_sampler_valid(const struct hk_graphics_state *gfx,
                               unsigned slot)
{
   return (gfx->g17p_combined_sampler_valid_mask & BITFIELD_BIT(slot)) != 0;
}

static inline void
hk_g17p_combined_sampler_set_valid(struct hk_graphics_state *gfx, unsigned slot,
                                   bool valid)
{
   if (valid)
      gfx->g17p_combined_sampler_valid_mask |= BITFIELD_BIT(slot);
   else
      gfx->g17p_combined_sampler_valid_mask &= ~BITFIELD_BIT(slot);
}

/* The CPU source is mutable. Snapshot its visible bytes at publication,
 * before copying into the immutable GPU-mapped root. */
static inline void
hk_root_fragment_snapshot_publish(struct hk_graphics_state *gfx,
                                  const struct hk_root_descriptor_table *cpu,
                                  const struct hk_root_descriptor_table *source,
                                  uint32_t root_size)
{
   hk_root_fragment_snapshot_store(&gfx->root_fragment_snapshot, source,
                                   root_size);
   gfx->root_fragment_snapshot_cpu = cpu;
}

/* Select the same immutable root as the fresh byte comparison. Hidden reads
 * always use the current root; snapshots and the positive identity memo only
 * accelerate the equality check for shaders that cannot observe those bytes.
 *
 * dynbuf_reads names the dynamic_buffers[] slots the shader reads at constant
 * offsets (hk_shader_info::agx3_dynbuf_reads). Those slots are compared
 * directly in the CPU mappings, so that only happens when the caller compares
 * roots there (!use_shadow, CPU-cached roots): the snapshots leave the
 * dynamic buffers out, and there such a shader keeps following the current
 * root. The slots are checked on every call, ahead of the identity memo,
 * because the memo does not cover them. */
static inline uint64_t
hk_agx3_fragment_root_select(struct hk_graphics_state *gfx, uint8_t root_reads,
                             uint64_t dynbuf_reads, uint32_t required_size,
                             bool use_memo, bool use_shadow)
{
   const uint8_t hidden = HK_ROOT_READS_ADDRESS | HK_ROOT_READS_VERTEX_INPUT |
                          HK_ROOT_READS_DYNAMIC_BUFFERS;
   const bool reads_push = (root_reads & HK_ROOT_READS_PUSH) != 0;
   const uint32_t full = sizeof(struct hk_root_descriptor_table);
   const uint32_t req = required_size ? MIN2(required_size, full) : full;
   const uint32_t cur_size = gfx->root_size ? MIN2(gfx->root_size, full) : full;
   const uint32_t prev_size =
      gfx->fs_root_size ? MIN2(gfx->fs_root_size, full) : full;

   const bool shadow = use_shadow &&
                       gfx->root_fragment_snapshot_cpu == gfx->root_cpu &&
                       gfx->fs_root_fragment_snapshot_cpu == gfx->fs_root_cpu;

   if (gfx->fs_root && gfx->fs_root != gfx->root && gfx->root_cpu &&
       prev_size >= req && !(root_reads & hidden) &&
       (!dynbuf_reads ||
        (!use_shadow &&
         hk_root_matches_dynbuf_mask(gfx->fs_root_cpu, prev_size,
                                     gfx->root_cpu, cur_size,
                                     dynbuf_reads)))) {
      const bool memo_bytes = use_memo && gfx->fs_root_checked_root &&
                              gfx->fs_root_checked_root == gfx->root;
      if (memo_bytes && (!reads_push || gfx->fs_root_checked_push_match))
         return gfx->fs_root;

      const bool bytes_match =
         memo_bytes ||
         (shadow
             ? !memcmp(gfx->fs_root_fragment_snapshot.bytes,
                       gfx->root_fragment_snapshot.bytes,
                       sizeof(gfx->root_fragment_snapshot.bytes))
             : hk_root_matches_for_fragment(gfx->fs_root_cpu, prev_size,
                                            gfx->root_cpu, cur_size));
      if (bytes_match) {
         const bool push_match =
            !reads_push ||
            (shadow
                ? !memcmp(gfx->fs_root_fragment_snapshot.push,
                          gfx->root_fragment_snapshot.push,
                          sizeof(gfx->root_fragment_snapshot.push))
                : hk_root_matches_push(gfx->fs_root_cpu, prev_size,
                                       gfx->root_cpu, cur_size));
         if (push_match) {
            if (use_memo) {
               if (gfx->fs_root_checked_root != gfx->root)
                  gfx->fs_root_checked_push_match = false;
               gfx->fs_root_checked_root = gfx->root;
               if (reads_push)
                  gfx->fs_root_checked_push_match = true;
            }
            return gfx->fs_root;
         }
      }
   }

   if (use_shadow && gfx->root_cpu &&
       gfx->root_fragment_snapshot_cpu == gfx->root_cpu) {
      gfx->fs_root_fragment_snapshot = gfx->root_fragment_snapshot;
      gfx->fs_root_fragment_snapshot_cpu = gfx->root_cpu;
   } else {
      gfx->fs_root_fragment_snapshot_cpu = NULL;
   }

   gfx->fs_root_checked_root = 0;
   gfx->fs_root_checked_push_match = false;
   gfx->fs_root = gfx->root;
   gfx->fs_root_cpu = gfx->root_cpu;
   gfx->fs_root_size = gfx->root_size;
   gfx->fs_root_cpu_cached = gfx->root_cpu_cached;
   return gfx->root;
}

struct hk_compute_state {
   struct hk_descriptor_state descriptors;
   struct hk_api_shader *shader;
   /* vkCmdPipelineBarrier2 dependency not yet consumed by a CDM launch.
    * Lives on the command buffer so it survives CS splits and
    * merge_control_streams. */
   bool cdm_barrier_pending;
   /* True when the pending barrier requires the full default CDM barrier word
    * (0x1ff, with USC/PBE/texture maintenance) rather than the pure compute
    * SSBO word (0x170). */
   bool cdm_barrier_full_needed;
   /* True if any launch in the open CDM stream used images, textures, or
    * samplers (including bindless), so Vulkan 1.0 SHADER_READ/WRITE barriers
    * keep the default word. */
   bool cdm_stream_has_images;
};

/*
 * VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR state.  Descriptor sets and push
 * constants bound to the ray-tracing bind point are separate from the compute
 * ones, even though the pipeline executes as a compute shader: an application
 * may bind a compute pipeline's sets between vkCmdBindPipeline and
 * vkCmdTraceRaysKHR and neither may disturb the other.
 */
struct hk_ray_tracing_state {
   struct hk_descriptor_state descriptors;
   struct hk_ray_tracing_pipeline *pipeline;
};

#define HK_RT_SHADER_STAGES                                                    \
   (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |         \
    VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |       \
    VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)

struct hk_cmd_push {
   void *map;
   uint64_t addr;
   uint32_t range;
   bool no_prefetch;
};

struct hk_scratch_req {
   bool main;
   bool preamble;
};

/* struct agx_timestamp_req lives in hk_sync.h. */

/*
 * hk_cs represents a single control stream, to be enqueued either to the
 * CDM or VDM for compute/3D respectively.
 */
enum hk_cs_type {
   HK_CS_CDM,
   HK_CS_VDM,
};

/* Fragment programs a control stream records for the frame anatomy
 * profiler (hk_frame_anatomy.h). */
#define HK_FA_FS_MAX 4

struct hk_compute_pair_dispatch;


struct hk_cs {
   struct list_head node;

   struct hk_compute_pair_dispatch *compute_pair;

   /* Parent command buffer. Convenience. */
   struct hk_cmd_buffer *cmd;

   /* The command buffer whose recording holds the control stream at addr,
    * when that is not cmd: a submission's render packet runs the first
    * member's stream (hk_render_pack_init()). */
   struct hk_cmd_buffer *stream_owner;

   /* Data master */
   enum hk_cs_type type;

   /* Address of the root control stream for the job */
   uint64_t addr;

   /* Fat pointer to the start of the current chunk of the control stream */
   struct agx_ptr chunk;

   /* Start pointer of the root control stream */
   void *start;

   /* Size of the root control stream allocation */
   uint32_t root_size;

   /* Current pointer within the control stream */
   void *current;

   /* End pointer of the current chunk of the control stream */
   void *end;

   /* AGX3 CDM: the value of current just after a strong cache flush, so a
    * flush requested with nothing recorded since it can be elided. */
   void *strong_flush_end;

   /* AGX2 CDM (AGX_CAP_CDM_DEFER_FLUSH): post-launch flush deferred. */
   bool cdm_flush_pending;

   /* Likewise for the weak ordering barrier attached to a native launch. A
    * later cache-flush request upgrades this record in place instead of
    * emitting two adjacent barriers. */
   void *weak_barrier_end;

   /* AGX3 CDM: weak_barrier_end kept in place for a pure compute SSBO barrier.
    * Upgraded in place to a strong flush if the immediately following launch
    * accesses images, textures, samplers, indirect args, or meta shaders. */
   void *pending_ssbo_barrier_end;

   /* AGX3 CDM: sticky deferred visibility obligation from a narrowed pure SSBO
    * barrier. Retained across unrelated SSBO-only dispatches so a later
    * storage-texel/image, indirect, or meta consumer in the same stream (or
    * stream close) still emits a strong flush. */
   bool pending_ssbo_image_flush;

   /* AGX3 CDM: the value of current just after a strong flush that also has
    * memory scope (AGX3_CDM_BARRIER_FLUSH_MEMORY): on G17P and M5 the
    * flushes hk_cdm_visibility_flush() asks for, and on M5 also the driver's
    * own (hk_cdm_cache_flush()). A patch site written later
    * (struct hk_alias_site) does not move it. */
   void *memory_flush_end;

   /* The vertex stages read the hoisted preamble after this stream. */
   bool pre_gfx_writes_preamble;

   /* Patch sites recorded in this stream (hk_cmd_buffer::alias_sites),
    * which a merge moves with its bytes. */
   uint32_t alias_sites;

   /* current just after a barrier record that is a patch site: a later
    * launch must not drop it (hk_tess_batch_stage()). */
   void *alias_pin;
   /* AGX2: sparse patch sites recorded in this stream
    * (hk_cmd_buffer::sparse_sites), which a merge moves with its bytes. */
   uint32_t sparse_sites;

   /* AGX3 CDM: the value of current just after a standalone barrier that is
    * the stream's *first* record. Apple's emitter only opens a stream with a
    * barrier (the strong flush that makes a preceding render visible), so a
    * stream is canonical on its own; but concatenating it after a stream that
    * already ends in a barrier leaves two adjacent barriers with no launch
    * between them, which Apple never emits. hk_cs_merge_cdm() uses this to
    * fold the leading record into the destination's trailing one. */
   void *leading_barrier_end;

   /* AGX3 CDM: weak_barrier_end when that barrier ends an application
    * dispatch. Where agx_chip_elide_app_dispatch_barrier() holds, a following
    * application dispatch overwrites it, so consecutive application dispatches
    * carry no barrier between them; any other record still follows it. */
   void *app_dispatch_end;
   /* AGX3 CDM: weak_barrier_end when that barrier ends a disjoint
    * AGX_BARRIER_OVERLAP precompiled launch, allowing consecutive disjoint
    * launches (such as batched query resets) to overlap. */
   void *overlap_precomp_end;

   /* Whether there is more than just the root chunk */
   bool stream_linked;

   /* Active-context selector consumed by AGX3 VertexProgramVariant. */
   bool agx3_active_context_selector_valid;
   uint32_t agx3_raw_active_context_selector;
   /* G18G: a terminated M5 dispatch owns this stream; no record may follow
    * it, and the submission carries the stream's compute resources. */
   bool g18_dispatch_sealed;
   /* Mandatory CDM stream boundary from a HOST-access barrier or
    * FULLCDMBARRIER; do not merge a following CDM stream into this one at
    * EndCommandBuffer or pack across it at submit time. */
   bool cdm_barrier_split;
   struct drm_asahi_g18_compute_resources g18_compute_resources;

   /* Whether the sampler heap is required. Although we always must maintain the
    * heap for correctness, it's often not necessary since we can push lots of
    * samplers (especially for GL/DX11-era engines).
    */
   bool uses_sampler_heap;
   bool gen1_native_rq;
   bool gen1_native_fragment_rq;
   bool gen1_native_vertex_rq;
   /* A dispatch drives the M5 intersector (hk_m5_rt). */
   bool m5_native_rq;
   bool m5_matrix_ops;
   /* Threads of the largest workgroup an M5 launch of this stream runs
    * (hk_m5_compute_resources()). With m5_native_rq it stays within the SCS
    * window (hk_m5_rt_window_holds()). */
   uint32_t m5_max_workgroup_threads;

   /* Threads of the application's direct dispatches in this stream, and
    * whether it holds an indirect one (hk_queue::sib only takes streams with
    * enough work to overlap). */
   uint64_t sib_threads;
   bool sib_indirect;

   /* Submit packing (hk_pack_runs()): how many of the stream's launches are
    * direct application dispatches, their threads, and the sum over them of
    * threads times static native instructions. These bound the work one
    * packed command may hold. The sums saturate at UINT64_MAX. */
   uint32_t pack_dispatches;
   uint64_t pack_threads;
   uint64_t pack_static_work;
   /* A dispatch in this stream runs a program with global atomics. */
   bool uses_global_atomics;
   /* A dispatch in this stream runs a program with a loop: pack_static_work
    * does not bound its run time. */
   bool pack_loops;
   /* The stream calls another stream through a link with return; its bytes
    * must stay where they were recorded. */
   bool calls_stream;

   /* At least one AS-build dispatch or compute transfer is in this stream. */
   bool as_build;
   /* M5: a pre-rasterization program recorded in this CS keeps state in
    * thread-private storage (a spill frame or constant-program inputs), so
    * its tiling must not overlap earlier renders' fragment work
    * (hk_sync_resolve_submit()). */
   bool m5_vertex_tps;

   /* M5: a later render pass instance continues in this stream
    * (hk_m5_pass_merge_begin()); its draws may not share the stream's
    * committed sample locations (hk_flush_gfx_state()). */
   bool m5_continued_pass;

   /* A graphics program recorded in this stream writes external memory. */
   bool m5_shader_writes_memory;
   /* A fragment shader recorded in this stream reads textures, images, input
    * attachments, or external memory. */
   bool fs_reads_images;

   /* M5: the continued instance was ordered after this stream's earlier work
    * by a dependency that is not framebuffer-local (hk_m5_pass_merge_begin()).
    * While this is the open render stream, every draw recorded into it must
    * leave the merge memory-equivalent to the two separate instances, or the
    * stream ends first (hk_m5_ordered_draw_hazard()). */
   bool m5_ordered;

   /* M5: an earlier continuation of this stream crossed a barrier whose first
    * scope covers graphics work outside the attachment stages
    * (hk_m5_pass_merge_non_local_src()). A later instance may not terminate
    * this stream with a final-pass resolve, since earlier fragment shaders in
    * the stream may have read or written the resolve target. */
   bool m5_non_local_src;

   /* M5: an earlier continuation of this stream crossed a barrier that made
    * attachment writes available (hk_m5_barrier_makes_att_visible()). A later
    * ordered barrier with srcAccessMask == 0 chains visibility onto it. */
   bool m5_att_available;

   /* M5: every attachment of the continued instances is in an
    * attachment-only layout, so no descriptor can access one of them and
    * descriptor sets bound for graphics need not end an ordered continuation
    * (hk_m5_attachments_exclude_descriptors()). */
   bool m5_layout_proof;

   /* A draw recorded into this stream could break the memory equivalence of
    * an ordered continuation (hk_m5_ordered_draw_hazard()): transform
    * feedback, conditional rendering, software or mesh stages, or adjacency.
    * Submit-time render packing (hk_render_pack.h) continues across an
    * ordered dependency only into and out of streams without one. */
   bool render_pack_unsafe;

   /* A submit-time render packet: how many command buffers it runs. */
   uint16_t render_pack_members;

   /* Colour attachments whose load and store hk_g17p_elide_untouched_color()
    * dropped from this stream's tile programs. Two streams' programs are the
    * same programs, recorded in two command buffers, when their passes have
    * the same attachments and operations and this mask is the same
    * (hk_render_pack_streams_match()). */
   uint8_t render_pack_elided;

   /* Full (unelided) tile programs saved before hk_g17p_elide_untouched_color()
    * rewrites cr.{bg,eot}, so submit-time render packing can combine members
    * whose untouched-attachment elision masks differ (stored in the guarded
    * tail section below). */
   bool render_pack_has_full_programs;

   /* Depth/stencil aspects whose store hk_g17p_zls_elide_store() dropped from
    * cr.zls_control, so render packing can union z_store/s_store across members. */
   uint8_t render_pack_zls_elided_store;

   /* CDM stream: set if a meta or non-pre/post-graphics internal helper
    * dispatch ran in this stream. */
   bool render_pack_compute_internal;

   /* Scratch requirements */
   struct {
      union {
         struct hk_scratch_req vs;
         struct hk_scratch_req cs;
      };

      struct hk_scratch_req fs;
   } scratch;

   /* True if any queued entry in imm_writes requires a preceding CDM cache
    * flush for system-wide visibility (e.g. query availability writes). */
   bool imm_writes_need_flush;
   /* True if queued imm_writes must execute in strict submission order
    * (e.g. VK_AMD_buffer_marker writes across distinct addresses). */
   bool imm_writes_ordered;
   bool imm_write_query_untracked;

   /* Guards for the latched PPP / VDM / render-resource / OQ-pending caches
    * stored in the unzeroed guarded tail section below. */
   bool m5_ppp_emitted_valid;
   uint8_t agx3_vdm_vs_emitted_len;
   bool agx3_vdm_vs_emitted_valid;
   bool agx2_vdm_vs_emitted_valid;
   size_t m5_render_resources_last_size;
   bool oq_avail_deferred;
   uint8_t oq_pending_count;

   /* Number of successfully emitted draws whose last raster producer is
    * positively known to target only hardware Layer=0, without multiview.
    * Compare with stats.cmds: untracked emitters conservatively disqualify.
    * The wider proof count does not wrap with stats.cmds.
    */
   uint64_t layer_zero_draws;
   bool layer_zero_unknown;

   /* Number of successfully emitted draws whose active hardware viewport and
    * scissor bounds were recorded into attachmentless_max_{x,y}. Compare with
    * stats.cmds: untracked emitters conservatively fall back to cs->cr size.
    */
   uint64_t attachmentless_bounded_draws;
   uint32_t attachmentless_max_x;
   uint32_t attachmentless_max_y;

   /* An upper bound of the primitives every draw recorded into this G17P
    * render stream submits (hk_draw_primitive_bound()), saturating at
    * UINT64_MAX, which also stands for "not bounded when recorded". Secondary
    * command buffers replay into the primary's stream and add to it there. */
   uint64_t g17p_primitive_bound;

   /* This stream begins (vkCmdBeginRendering without RESUMING) and ends
    * (vkCmdEndRendering without SUSPENDING) its render pass: it is the whole
    * pass, not a part split off or continued. */
   bool g17p_pass_begins, g17p_pass_ends;

   /* Partial-MRT HSR per-stream tracking:
    * - bg_live_mask: bound colour attachments whose stream BG shader (bg.main
    *   or bg.partial) holds live contents that ISP HSR must not skip.
    * - bg_clear_fill_rt: 2-bit agx_epilog_clear_fill codes for LOAD_OP_CLEAR
    *   attachments on the first stream of a non-resuming pass (0 on later
    *   streams where bg.main reloads partial results).
    * - user_color_written_mask: colour attachments written by application
    *   draws or mid-pass vkCmdClearAttachments in this stream.
    * - opaque_color_written: colour attachments written by pending
    *   opaque/punch-through draws in the current HSR batch. */
   uint8_t bg_live_mask;
   uint16_t bg_clear_fill_rt;
   uint8_t user_color_written_mask;
   uint8_t opaque_color_written;

   /* A G17P mesh launch is recorded into this render stream. The A18 Pro
    * loses the vertex output of the mesh workgroup in flight whenever the
    * tiler heap runs out mid-draw, so the submission asks the kernel to size
    * the heap for mesh output first (DRM_ASAHI_RENDER_MESH_OUTPUT). */
   bool g17p_mesh_output;

   /* Consecutive GPU query resets share one strong flush, at the first
    * consumer or the end of the stream. G13 never sets this. */
   bool query_reset_pending;

   /* Pre-graphics stream: robust-index repairs of consecutive indirect draws
    * that are recorded and not launched yet (hk_emit_robust_index()). One
    * launch repairs them all, before any other work enters the stream and
    * before the stream ends (hk_flush_robust_index_pending()), so the stream
    * holds the same work in the same order as with a launch per draw. The
    * records share the restart state, topology and index size. */
   struct {
      struct agx_ptr jobs;
      uint64_t heap;
      uint32_t count;
      uint32_t capacity;
      uint32_t restart_index;
      uint16_t restart;
      uint8_t topology;
      uint8_t index_size;
   } robust_index_pending;

   /* Pre-graphics stream: G17P indirect mesh tail-skip patch jobs queued
    * across consecutive indirect mesh draws (hk_draw_mesh_g17p()). One
    * libagx_g17p_patch_mesh_skip launch patches them all before any other
    * pre-graphics work or stream end. */
   struct {
      struct agx_ptr jobs;
      uint32_t count;
      uint32_t capacity;
   } g17p_mesh_skip_pending;

   /* A query copy or reset was recorded into this stream. */
   bool query_access;

   /* Query words in kernel-bound timestamp buffers this stream reads or
    * writes (struct hk_query_access_range, stored in query_access_ranges at
    * the tail): copies, resets, availability stores, acceleration-structure
    * properties and timestamp copies. These decide
    * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS (hk_query_stamps_conflict());
    * query_access above does not. untracked: a word could not be recorded,
    * so the flag is omitted. */
   bool query_access_untracked;

   /* The stream ends with a strong, memory-scoped flush
    * (DRM_ASAHI_COMPUTE_VISIBLE_COMPLETION).
    */
   bool visible_completion;

   /* Statistics */
   struct {
      uint32_t calls, cmds, flushes, merged;
      uint64_t query_copy_dispatches, query_copy_queries, query_copy_counters;
      uint64_t query_reset_dispatches, query_reset_queries, query_reset_flushes;
      uint32_t robust_index_draws, robust_index_dispatches,
         robust_index_batches;
   } stats;

   /* Frame anatomy profiler only: the first fragment programs this stream
    * draws with and their draw counts; later programs are only counted.
    * Zero unless HK_FRAME_ANATOMY is set. */
   struct {
      const struct hk_shader *fs;
      uint32_t draws;
      /* Compute streams: total threads and workgroups of the direct
       * dispatches, and how many were indirect. */
      uint64_t threads, groups;
      uint32_t indirect;
   } anatomy_fs[HK_FA_FS_MAX];
   uint32_t anatomy_fs_other;

   /* Likewise for the hardware vertex programs. */
   struct {
      const struct hk_shader *vs;
      uint32_t draws;
   } anatomy_vs[HK_FA_FS_MAX];
   uint32_t anatomy_vs_other;

   /* Frame anatomy profiler only: driver-internal (precompiled) kernels this
    * stream dispatches, with counts and total threads (UINT64_MAX once any
    * dispatch is indirect). */
   struct {
      uint16_t program;
      uint16_t dispatches;
      uint64_t threads;
   } anatomy_precomp[HK_FA_FS_MAX];
   uint32_t anatomy_precomp_other;

   /* Frame anatomy profiler only: the API pipeline barriers recorded between
    * the previous stream's creation and this one's (count, and the union of
    * their source and destination stage masks). */
   uint32_t anatomy_api_barriers;
   uint16_t anatomy_api_mem, anatomy_api_buf, anatomy_api_img;
   /* Frame anatomy profiler only: draws that republished render state,
    * vertex-program state updates and how many named a program other than
    * the stream's previous one, and PPP state records emitted. */
   uint32_t anatomy_republish, anatomy_vdm, anatomy_vdm_new, anatomy_ppp;
   /* Colour attachments whose load the first draw made unnecessary. */
   uint8_t anatomy_covered;
   /* Frame anatomy profiler only, M5: draws by the latched fragment pass type
    * (opaque, translucent, punch-through, translucent punch-through), and
    * draws with triangle merging disabled, with depth writes, and with a
    * depth mode other than UNCHANGED (shader depth or side effects). */
   uint32_t anatomy_pass[4], anatomy_nomerge, anatomy_zwrite, anatomy_late_z;
   /* Frame anatomy profiler only: the render area of a pass that does not
    * cover its whole framebuffer (zero extent otherwise). */
   VkRect2D anatomy_area;
   uint64_t anatomy_last_program;
   uint64_t anatomy_api_src, anatomy_api_dst;
   uint64_t anatomy_api_src_access, anatomy_api_dst_access;

   /* Timestamp writes: the start of the command (compute start, render
    * vertex start) and its end (compute end, render fragment end). The
    * kernel writes both from the firmware's native pass record.
    *
    * vtx_end, render only: the vertex end, for a command buffer's leading
    * top-of-pipe timestamp (hk_sync_write_timestamp()). Like every end stamp
    * it is latched after the command's barriers resolve, here those of the
    * vertex half.
    */
   struct {
      struct agx_timestamp_req start;
      struct agx_timestamp_req end;
      struct agx_timestamp_req vtx_end;
   } timestamp;

   /* G17P and M5: timestamp.start came from a leading TOP_OF_PIPE write on a
    * chip whose start stamps latch before barriers resolve. Submission either
    * keeps it on this command or moves it to a preceding end-stamp carrier. */
   bool unordered_start_ts;

   /* Render only: occlusion availability slots written by the kernel at
    * retirement, indexed vertex start, vertex end, fragment start, fragment
    * end. Slots 0, 1 and 3 are only used when timestamp.start, vtx_end and
    * end are not. */
   struct agx_timestamp_req oq_stamp[4];

   /* G17P query commands observe timestamp writes from earlier streams.
    * Firmware start timestamps reach query memory only at retirement, so a
    * producer cannot be merged across this consumer boundary.
    */
   bool g17p_timestamp_query;

   /* Recorded dependencies, see hk_sync.h. */
   struct hk_sync_stream sync;

   /* ---- Section 2: graphics-only state, zeroed only for VDM streams ---- */
   struct agx_tilebuffer_layout tib;
   struct drm_asahi_render_program tile_resources;

   /* Per-render-stream memo of hoisted AGX3 vertex preamble outputs already
    * computed by a PREGFX dispatch for a given (vertex shader, root VA). */
   struct {
      const struct hk_shader *vs;
      uint64_t root;
      uint64_t out_va;
   } preamble_hoist[4];
   uint8_t preamble_hoist_next;

   /* Bottom-right corner of the render area, or 0 where it is not known (a
    * secondary command buffer continuing a render pass). Tiles past it hold
    * nothing the render may change, so the render need not visit them. */
   uint32_t area_x1, area_y1;

   uint64_t uploaded_scissor, uploaded_zbias;
   uint32_t uploaded_scissor_size, uploaded_zbias_size;

   /* G17P: the last uploaded draw-state selector record and the scissor /
    * depth-bias array sizes and viewport count it selects for. */
   struct {
      uint32_t offset;
      uint32_t scissor_size, depth_bias_size;
      uint8_t viewport_count;
   } g17p_draw_state;

   /* Native AGX3: the last complete bind tail published into this VDM stream.
    * On HAL200 every record in that tail latches independently in PPP state,
    * so a subsequent draw whose only changed tail inputs are the fragment
    * program and/or cull/front-face mode can elide the tail (0 bytes) or emit
    * standalone 8-byte PPP_STATE_UPDATE records for the 28-byte FS and/or
    * 8-byte CULL records. */
   struct {
      uint64_t fs_program;
      uint32_t state_compact;
      uint32_t cull_word;
      uint32_t scissor_size, depth_bias_size;
      uint16_t stencil_ref;
      uint8_t viewport_count;
      bool valid;
   } g17p_bind_tail;

   /* We can only set ppp_multisamplectl once per batch. has_sample_locations
    * tracks if we've committed to a set of sample locations yet. vk_meta
    * operations do not set has_sample_locations since they don't care and it
    * would interfere with the app-provided samples.
    *
    */
   bool has_sample_locations;
   uint64_t ppp_multisamplectl;

   struct hk_render_registers cr;

   /* The restart index last emitted to this stream, valid once
    * restart_index_set. VK_EXT_primitive_restart_index makes every value,
    * zero included, a legal custom index, so no value can mean "unset".
    * This is used in place of dirty tracking, because dirty tracking
    * restart indices is complicated and just checking the saved value is cheap.
    */
   uint32_t restart_index;
   bool restart_index_set;

   /* ---- Section 3: guarded tail payloads, never bulk-zeroed on create ---- */
   /* Fields of the M5 HAL300 graphics core this stream last emitted, and the
    * records they packed to. Guarded by m5_ppp_emitted_valid above. */
   struct agx_ppp_hal300_graphics_fields m5_ppp_emitted;
   struct agx_ppp_hal300_graphics_core m5_ppp_emitted_state;

   /* The render_resources entry the last draw matched or appended; guarded by
    * m5_render_resources_last_size above. */
   uint8_t m5_render_resources_last[3 * sizeof(struct drm_asahi_render_program_v2)];

   /* Full (unelided) tile programs saved before hk_g17p_elide_untouched_color();
    * guarded by render_pack_has_full_programs above. */
   struct hk_bg_eot render_pack_full_bg_main;
   struct hk_bg_eot render_pack_full_eot_main;
   struct hk_bg_eot render_pack_full_eot_partial;

   /* Native AGX3 inline occlusion availability records; guarded by
    * oq_pending_count above. */
   struct hk_oq_pending {
      uint64_t avail_addr;
      uint32_t handle;
      uint32_t offset_B;
      uint8_t avail_size;
   } oq_pending[3];

   /* Last VDM vertex-state or mesh-state record emitted into this VDM stream;
    * guarded by agx3_vdm_vs_emitted_valid / agx2_vdm_vs_emitted_valid above. */
   uint8_t agx3_vdm_vs_emitted[MAX2(AGX_VDM_STATE_UPDATE_LENGTH,
                                    AGX_VDM_MESH_STATE_LENGTH)];
   uint32_t agx2_vdm_vs_emitted[6];

   /* Snapshot of the writable image ranges for this exact VDM command. Render
    * state may change before queue submission, so the synthetic fragment
    * attachment command must travel with the control stream it describes. */
   struct hk_drm_attachment_set fragment_attachments;

   /* Writable destinations known while recording meta compute dispatches. */
   struct hk_drm_attachment_set compute_attachments;

   /* ---- Section 4: recycled dynarrays, preserved across pool reuse ---- */
   /* Native private-memory profiles for every dispatch in this stream. */
   struct util_dynarray compute_resources;
   struct util_dynarray render_resources;
   /* Immediate writes, type libagx_imm_write. Implies CDM. */
   struct util_dynarray imm_writes;
   /* Bound query-pool byte ranges written by imm_writes above. */
   struct util_dynarray imm_write_query_ranges;
   /* Native AGX3 deferred occlusion availability stamps. Implies CDM. */
   struct util_dynarray oq_stamps;
   /* Query words in kernel-bound timestamp buffers this stream accesses. */
   struct util_dynarray query_access_ranges;
   /* G17P uncoupled indirect compute launches queued after their helpers. */
   struct util_dynarray pending_indirect;
   struct util_dynarray scissor, depth_bias;
};

struct hk_g17p_pending_indirect {
   struct agx3_compute_program launch;
   uint64_t geometry_va;
   bool can_overlap;
};

static inline unsigned
hk_sync_sq(const struct hk_cs *cs)
{
   return cs->type == HK_CS_VDM ? HK_SYNC_VDM : HK_SYNC_CDM;
}

/* The later of two streams in list order; NULL is earlier than anything. */
static inline struct hk_cs *
hk_sync_later(struct hk_cs *a, struct hk_cs *b)
{
   if (!a)
      return b;
   if (!b)
      return a;
   if (b->sync.seq != a->sync.seq)
      return b->sync.seq > a->sync.seq ? b : a;
   return b->sync.pre_seq > a->sync.pre_seq ? b : a;
}

/* Whether the vertex program of a draw is published as an AGX3 VDM State
 * Update (hk_agx3_publish_vertex_state()): the record
 * agx_vdm_state_update_supported() admits. */
static inline bool
hk_agx3_vertex_state(enum agx_chip chip)
{
   return agx_chip_has_record(chip, AGX_RECORD_VDM_STATE);
}

/* Whether hk_agx3_publish_vertex_state() appends the native bind tail
 * (hk_g17p_emit_native_bind_tail()) after the VDM State Update: the native
 * AGX3 path. */
static inline bool
hk_vertex_state_has_bind_tail(enum agx_chip chip)
{
   return agx_chip_native_agx3(chip);
}

/* The bind-tail result of a draw that published its vertex state with
 * hk_agx3_publish_vertex_state(). Every flush that publishes vertex state
 * reports this, so none drops an emitted tail. */
static inline bool
hk_vertex_state_bind_tail(enum agx_chip chip, bool tail_emitted)
{
   return hk_vertex_state_has_bind_tail(chip) && tail_emitted;
}

/* Whether a draw that changes only root descriptors may take the root-only
 * flush of hk_flush_dynamic_state(): the stream has latched a HAL300 graphics
 * core (hk_flush_ppp_state()), so a new fragment program needs only its
 * program record, and the vertex program is published as an AGX3 VDM State
 * Update with no bind tail. A chip whose publication appends a tail takes
 * hk_flush_dynamic_state_slow(), which also republishes the PPP state the
 * tail belongs to. */
static inline bool
hk_root_only_flush_supported(enum agx_chip chip, const struct hk_cs *cs)
{
   return cs->m5_ppp_emitted_valid && hk_agx3_vertex_state(chip) &&
          !hk_vertex_state_has_bind_tail(chip);
}

void hk_cmd_buffer_mark_stream_linked_gpu(struct hk_cmd_buffer *cmd,
                                          uint64_t gpu);

void hk_g17p_queue_mesh_skip_link(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  const uint8_t *patch_cpu,
                                  uint64_t patch_addr, uint64_t grid,
                                  uint64_t count_address, uint64_t pred_addr,
                                  uint32_t draw_id, uint32_t inverted);

void *hk_cmd_buffer_emit_cs_jump(struct hk_cmd_buffer *cmd, void *current,
                                 uint64_t target, bool vdm);

static inline void hk_cmd_buffer_move_alias_sites(struct hk_cmd_buffer *cmd,
                                                  const void *from,
                                                  const void *from_end,
                                                  uint8_t *to, size_t skip);

/* As hk_cmd_buffer_move_alias_sites(), for the AGX2 sparse patch sites. */
void hk_cmd_buffer_move_sparse_sites(struct hk_cmd_buffer *cmd,
                                     const void *from, const void *from_end,
                                     uint8_t *to, size_t skip);

/*
 * Helper to merge two compute control streams, concatenating the second control
 * stream, up to b_current, to the first one. Must sync with hk_cs.
 *
 * Submit packing (hk_pack_runs()) merges streams of other command buffers
 * into a submission-owned stream, stopping before their terminate; it only
 * merges inline, so the link path, which allocates from a's command buffer,
 * is never taken for it.
 */
static inline void
hk_cs_invalidate_compute_pair(struct hk_cs *cs)
{
   if (!cs || !cs->compute_pair)
      return;
   hk_compute_pair_producer_unref(cs->compute_pair->producer);
   free(cs->compute_pair);
   cs->compute_pair = NULL;
}

/* G18G: most dependent compute launches that share one CDM stream (one
 * submit, one fence; hk_dispatch_g17g_native(), merge_control_streams(),
 * hk_pack_runs()).
 *
 * 64 is where decode throughput stops rising, measured on one G18G with
 * llama-bench (7B Q4_0, -fa off -p 0 -n 32 -r 3) in 07a390b08a9: 1.83
 * (batch 8), 2.76 (16), 3.14 (32), 3.44 (64), 3.43 (128) and 3.40 (256)
 * tokens per second, with identical generated text and no G18 failure
 * lines. Prefill (pp512, pp2048 at -ub 512 and 2048) does not regress at
 * 64. The earlier ceiling of 8 (ba6b26abb75) came from a firmware stall
 * above 9 launches per stream on large flat grids (G18_RECOVERY_PB
 * restart loop -> G18_APP_JOB_FAILED EIO); it did not reproduce at batch
 * 10 to 256 on decode or at 64 on prefill, but its cause is not known.
 */
#define HK_G18_BATCH_LAUNCHES 64u

/* The stream must stay under the kernel's g18_compute_stream_max (64 KiB
 * with the G18 admission patch), which ba6b26abb75 put at 1400 launches. */
static_assert(HK_G18_BATCH_LAUNCHES <= 1400u,
              "G18G CDM stream exceeds the kernel's stream size limit");

/* Combine G18G compute resource requirements across launches in one stream:
 * take the running maximum of every scalar field and keep the local_size of
 * the launch with the largest x*y*z workgroup product (a per-axis max could
 * exceed the 1024-thread validator bound). */
static inline void
hk_g18_merge_compute_resources(struct drm_asahi_g18_compute_resources *dst,
                               const struct drm_asahi_g18_compute_resources *src)
{
   if (!src->version)
      return;
   if (!dst->version) {
      *dst = *src;
      return;
   }

   const uint64_t dst_prod =
      (uint64_t)dst->local_size[0] * dst->local_size[1] * dst->local_size[2];
   const uint64_t src_prod =
      (uint64_t)src->local_size[0] * src->local_size[1] * src->local_size[2];
   dst->version = MAX2(dst->version, src->version);
   dst->flags |= src->flags;
   dst->registers_16 = MAX2(dst->registers_16, src->registers_16);
   dst->scratch_bytes = MAX2(dst->scratch_bytes, src->scratch_bytes);
   dst->spectpr_scratch_bytes =
      MAX2(dst->spectpr_scratch_bytes, src->spectpr_scratch_bytes);
   dst->staging_16 = MAX2(dst->staging_16, src->staging_16);
   dst->constant_registers_16 =
      MAX2(dst->constant_registers_16, src->constant_registers_16);
   dst->constant_scratch_bytes =
      MAX2(dst->constant_scratch_bytes, src->constant_scratch_bytes);
   dst->constant_staging_16 =
      MAX2(dst->constant_staging_16, src->constant_staging_16);
   dst->local_bytes = MAX2(dst->local_bytes, src->local_bytes);
   dst->imageblock_stride = MAX2(dst->imageblock_stride, src->imageblock_stride);
   dst->variable_shared_bytes =
      MAX2(dst->variable_shared_bytes, src->variable_shared_bytes);
   if (src_prod >= dst_prod) {
      dst->local_size[0] = src->local_size[0];
      dst->local_size[1] = src->local_size[1];
      dst->local_size[2] = src->local_size[2];
   }
}

static inline void
hk_cs_merge_cdm_until(struct hk_cs *a, const struct hk_cs *b, void *b_current)
{
   assert(a->type == HK_CS_CDM && b->type == HK_CS_CDM);
   assert(!a->pending_indirect.size && !b->pending_indirect.size);
   hk_cs_invalidate_compute_pair(a);
   assert(!a->timestamp.end.handle);
   a->m5_matrix_ops |= b->m5_matrix_ops;

   const size_t b_size = (uint8_t *)b_current - (uint8_t *)b->start;
   const size_t remaining = (uint8_t *)a->end - (uint8_t *)a->current;
   const bool inline_b = !a->stream_linked && !b->stream_linked &&
                         hk_cs_space_fits(remaining, b_size,
                                          AGX_CDM_STREAM_LINK_LENGTH);

   if (inline_b) {
      uint8_t *dst = a->current;

      /* Two barriers with no launch between them is not a shape Apple's CDM
       * emitter produces, and the G17P stream oracle rejects it. Within one
       * stream hk_cdm_cache_flush() already strengthens the trailing record
       * in place; do the same across a concatenation. b's leading barrier is
       * the strong flush, so copying its word over a's trailing barrier is
       * exactly that upgrade -- no encoder needed, and it removes a record
       * rather than adding one. */
      const bool b_opens_with_barrier =
         b->leading_barrier_end &&
         (uint8_t *)b->leading_barrier_end ==
            (uint8_t *)b->start + AGX3_CDM_BARRIER_SIZE;
      const bool a_ends_with_barrier =
         ((uint8_t *)a->current == (uint8_t *)a->strong_flush_end ||
          (uint8_t *)a->current == (uint8_t *)a->weak_barrier_end) &&
         (uint8_t *)a->current - (uint8_t *)a->start >= AGX3_CDM_BARRIER_SIZE;
      const size_t b_skip = (b_opens_with_barrier && a_ends_with_barrier)
                               ? AGX3_CDM_BARRIER_SIZE
                               : 0;
      const bool a_memory = (uint8_t *)a->current == (uint8_t *)a->memory_flush_end;
      if (b_skip) {
         /* b's strong flush must not drop the memory scope a's trailing
          * record carried for the work before it. */
         uint32_t word = agx3_cmdstream_load_le32(b->start);
         if (a_memory)
            word |= agx3_cmdstream_load_le32(dst - AGX3_CDM_BARRIER_SIZE) &
                    (AGX3_CDM_BARRIER_FLUSH_MEMORY |
                     AGX3_CDM_BARRIER_WIDE_VISIBILITY);
         agx3_cmdstream_store_le32(dst - AGX3_CDM_BARRIER_SIZE, word);
      }

      memcpy(dst, (const uint8_t *)b->start + b_skip, b_size - b_skip);
      a->current = dst + (b_size - b_skip);
      /* b's patch sites are in the copy now. Submit packing copies other
       * command buffers' streams, whose sites stay with their recording. */
      if (b->alias_sites && a->cmd == b->cmd)
         hk_cmd_buffer_move_alias_sites(a->cmd, b->start, b_current, dst,
                                        b_skip);
      a->alias_pin =
         b->alias_pin && a->cmd == b->cmd
            ? dst + ((uint8_t *)b->alias_pin - (uint8_t *)b->start) - b_skip
         : a->current == dst ? a->alias_pin
                             : NULL;
      if (b->sparse_sites && a->cmd == b->cmd)
         hk_cmd_buffer_move_sparse_sites(a->cmd, b->start, b_current, dst,
                                         b_skip);

      /* These markers point just past an emitted barrier. Preserve them in
       * the destination root so another adjacent merge still has an exact
       * view of the stream tail. A marker on the folded record maps onto the
       * trailing record that absorbed it. */
      a->strong_flush_end =
         b->strong_flush_end
            ? dst + ((uint8_t *)b->strong_flush_end - (uint8_t *)b->start) -
                 b_skip
            : NULL;
      a->weak_barrier_end =
         b->weak_barrier_end
            ? dst + ((uint8_t *)b->weak_barrier_end - (uint8_t *)b->start) -
                 b_skip
            : NULL;
      a->memory_flush_end =
         b->memory_flush_end
            ? dst + ((uint8_t *)b->memory_flush_end - (uint8_t *)b->start) -
                 b_skip
         : (a_memory && b_skip && a->current == dst) ? dst
                                                     : NULL;
      a->app_dispatch_end = NULL;
      a->overlap_precomp_end = NULL;
      a->pending_ssbo_barrier_end = NULL;
      a->pending_ssbo_image_flush = false;
   } else {
      void *link_end =
         hk_cmd_buffer_emit_cs_jump(a->cmd, a->current, b->addr, false);
      const bool linked = link_end != a->current;
      a->current = b_current;
      a->end = b->end;
      a->chunk = b->chunk;
      a->stream_linked |= linked || b->stream_linked;
      a->strong_flush_end = b->strong_flush_end;
      a->weak_barrier_end = b->weak_barrier_end;
      a->memory_flush_end = b->memory_flush_end;
      a->alias_pin = b->alias_pin;
      a->app_dispatch_end = NULL;
      a->overlap_precomp_end = NULL;
      a->pending_ssbo_barrier_end = NULL;
      a->pending_ssbo_image_flush = false;
   }

   a->alias_sites += b->alias_sites;
   a->sparse_sites += b->sparse_sites;
   a->uses_sampler_heap |= b->uses_sampler_heap;
   a->gen1_native_rq |= b->gen1_native_rq;
   a->m5_native_rq |= b->m5_native_rq;
   a->m5_max_workgroup_threads =
      MAX2(a->m5_max_workgroup_threads, b->m5_max_workgroup_threads);
   hk_g18_merge_compute_resources(&a->g18_compute_resources,
                                  &b->g18_compute_resources);
   a->as_build |= b->as_build;
   a->uses_global_atomics |= b->uses_global_atomics;
   a->pack_loops |= b->pack_loops;
   a->calls_stream |= b->calls_stream;
   a->pack_dispatches += b->pack_dispatches;
   a->pack_threads = b->pack_threads > UINT64_MAX - a->pack_threads
                        ? UINT64_MAX : a->pack_threads + b->pack_threads;
   a->pack_static_work =
      b->pack_static_work > UINT64_MAX - a->pack_static_work
         ? UINT64_MAX : a->pack_static_work + b->pack_static_work;
   a->scratch.cs.main |= b->scratch.cs.main;
   a->scratch.cs.preamble |= b->scratch.cs.preamble;

   /* Submission sees only the merged root. Keep the destinations recorded
    * by both streams without changing their inline/link batching policy. */
   for (unsigned i = 0; i < b->compute_attachments.count; ++i) {
      const struct drm_asahi_attachment *attachment =
         &b->compute_attachments.list[i];
      hk_drm_attachment_set_add(&a->compute_attachments,
                                attachment->pointer, attachment->size);
   }
   a->compute_attachments.complete &= b->compute_attachments.complete;

   /* The merged command ends where b ended. It starts where a started; a
    * start stamp b carried was a top-of-pipe write, which any earlier value
    * also satisfies. The caller refuses the merge when both have one. */
   a->timestamp.end = b->timestamp.end;
   if (!a->timestamp.start.handle) {
      a->timestamp.start = b->timestamp.start;
      a->unordered_start_ts = b->unordered_start_ts;
   }

   util_dynarray_foreach(&b->compute_resources,
                         const struct drm_asahi_compute_program, b_entry) {
      bool seen = false;
      util_dynarray_foreach(&a->compute_resources,
                            const struct drm_asahi_compute_program, a_entry) {
         if (!memcmp(a_entry, b_entry, sizeof(*b_entry))) {
            seen = true;
            break;
         }
      }
      if (!seen)
         util_dynarray_append(&a->compute_resources, *b_entry);
   }

   a->g17p_timestamp_query |= b->g17p_timestamp_query;

   a->stats.calls += b->stats.calls;
   a->stats.cmds += b->stats.cmds;
   a->stats.flushes += b->stats.flushes;
   a->stats.robust_index_draws += b->stats.robust_index_draws;
   a->stats.robust_index_dispatches += b->stats.robust_index_dispatches;
   a->stats.robust_index_batches += b->stats.robust_index_batches;
   a->stats.merged++;
   a->stats.query_copy_dispatches += b->stats.query_copy_dispatches;
   a->stats.query_copy_queries += b->stats.query_copy_queries;
   a->stats.query_copy_counters += b->stats.query_copy_counters;
   a->stats.query_reset_dispatches += b->stats.query_reset_dispatches;
   a->stats.query_reset_queries += b->stats.query_reset_queries;
   a->stats.query_reset_flushes += b->stats.query_reset_flushes;
   a->query_access |= b->query_access;
   a->query_access_untracked |= b->query_access_untracked;
   if (b->query_access_ranges.size) {
      if (!a->query_access_ranges.data)
         a->query_access_ranges = UTIL_DYNARRAY_INIT;
      void *dst = util_dynarray_grow_bytes(&a->query_access_ranges, 1,
                                           b->query_access_ranges.size);
      if (dst)
         memcpy(dst, b->query_access_ranges.data, b->query_access_ranges.size);
      else
         a->query_access_untracked = true;
   }
   assert(!a->query_reset_pending && !b->query_reset_pending);
   assert(!a->robust_index_pending.count && !b->robust_index_pending.count);
   assert(!a->g17p_mesh_skip_pending.count && !b->g17p_mesh_skip_pending.count);

   /* Frame anatomy: the merged command runs b's programs too. Without them
    * its whole duration is charged to a's programs alone. */
   for (unsigned j = 0; j < HK_FA_FS_MAX && b->anatomy_fs[j].fs; ++j) {
      unsigned i = 0;
      while (i < HK_FA_FS_MAX && a->anatomy_fs[i].fs &&
             a->anatomy_fs[i].fs != b->anatomy_fs[j].fs)
         ++i;
      if (i == HK_FA_FS_MAX) {
         a->anatomy_fs_other += b->anatomy_fs[j].draws;
         continue;
      }
      a->anatomy_fs[i].fs = b->anatomy_fs[j].fs;
      a->anatomy_fs[i].draws += b->anatomy_fs[j].draws;
      a->anatomy_fs[i].threads += b->anatomy_fs[j].threads;
      a->anatomy_fs[i].groups += b->anatomy_fs[j].groups;
      a->anatomy_fs[i].indirect += b->anatomy_fs[j].indirect;
   }
   a->anatomy_fs_other += b->anatomy_fs_other;

   for (unsigned j = 0; j < HK_FA_FS_MAX && b->anatomy_precomp[j].dispatches;
        ++j) {
      unsigned i = 0;
      while (i < HK_FA_FS_MAX && a->anatomy_precomp[i].dispatches &&
             a->anatomy_precomp[i].program != b->anatomy_precomp[j].program)
         ++i;
      if (i == HK_FA_FS_MAX) {
         a->anatomy_precomp_other += b->anatomy_precomp[j].dispatches;
         continue;
      }
      const uint64_t t = b->anatomy_precomp[j].threads;
      a->anatomy_precomp[i].threads =
         a->anatomy_precomp[i].dispatches == 0 ? t
         : (t == UINT64_MAX || a->anatomy_precomp[i].threads == UINT64_MAX)
            ? UINT64_MAX
            : a->anatomy_precomp[i].threads + t;
      a->anatomy_precomp[i].program = b->anatomy_precomp[j].program;
      a->anatomy_precomp[i].dispatches += b->anatomy_precomp[j].dispatches;
   }
   a->anatomy_precomp_other += b->anatomy_precomp_other;
   a->render_pack_compute_internal |= b->render_pack_compute_internal;
}

static inline void
hk_cs_merge_cdm(struct hk_cs *a, const struct hk_cs *b)
{
   assert(a->cmd == b->cmd);
   hk_cs_merge_cdm_until(a, b, b->current);
}

static inline uint64_t
hk_cs_current_addr(struct hk_cs *cs)
{
   return cs->chunk.gpu + ((uint8_t *)cs->current - (uint8_t *)cs->chunk.cpu);
}

struct hk_uploader {
   /** List of hk_cmd_bo */
   struct list_head bos;

   /* Current backing object (BO for main/usc/root/streams, allocation for vdm). */
   struct hk_cmd_bo *current_bo;
   struct hk_vdm_allocation *current_vdm;

   /* Current addresses */
   uint8_t *map;
   uint64_t base;
   uint32_t offset;
   uint32_t capacity;

   /* VDM uploader only: low alias of base (its hk_vdm_allocation's alias). */
   uint64_t vdm_alias;

   /* Current backing BO is mapped CPU write-back (AGX_BO_WRITEBACK). */
   bool cpu_cached;

   /* Contiguous writes deferred their per-upload cache cleans to
    * vkEndCommandBuffer() (root uploader). */
   bool needs_clean;
};

#define HK_G17P_COMPUTE_MAX_RANGES (4u + 2u * AGX3_UNIFORM_DMA_MAX_SPANS)

/* Per-command-buffer steady-state compute launch cache: when consecutive
 * native AGX3 dispatches reuse the same shader, reuse the published Ioto
 * program directly (exact root hit) or patch the cached loader inline on
 * push-constant and descriptor-set/descriptor-buffer root updates. */
struct hk_g17p_compute_launch_cache {
   bool valid;
   bool has_non_fast_dma;
   uint8_t kind;
   uint16_t range_count;
   uint16_t program_length;
   uint32_t root_range_mask;
   uint32_t push_range_mask;
   uint32_t set_range_mask;
   const struct hk_shader *s;
   const struct hk_linked_shader *linked;
   const void *loader;
   const uint8_t *program_bytes;
   uint64_t root_ptr;
   uint64_t texture_pointers;
   uint64_t non_push_generation;
   struct agx3_compute_program launch;
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   uint8_t set_ids[HK_G17P_COMPUTE_MAX_RANGES];
   uint32_t set_offsets[HK_G17P_COMPUTE_MAX_RANGES];
};

/* Per-command-buffer cache for immutable native AGX3 compute control blocks
 * and texture-pointer tables so repeated dispatches reuse the same device VA
 * without redundant pool uploads or g17p_cs_cache misses. */
struct hk_g17p_cs_tex_cache {
   uint64_t write_control_va;
   uint64_t rw_control_va;
   uint64_t pointers[4];
   uint64_t pointers_va;
   uint8_t pointer_count;
};

/* A descriptor-set DMA relocation in a pre-baked AGX3 compute Ioto template
 * (hk_agx3_direct_dispatch_fast). Patches an LDIMM pair from
 * desc->root.sets[set] + span_offset_B (or AGX_ZERO_PAGE_ADDRESS when unbound)
 * when non_push_generation advances. */
struct hk_agx3_set_ioto_reloc {
   uint64_t dest[2];
   uint32_t span_offset_B;
   uint32_t delta;
   uint16_t offset;
   uint8_t set;
   uint8_t short_mask;
};

/* Steady-state direct-dispatch fast path for native AGX3 compute streams.
 * Armed after a standard direct dispatch on HAL200/G15-HAL200; consecutive
 * zero-base dispatches of the same shader reuse the published Ioto program (or
 * patch push-constant, root, and descriptor-set ranges inline) and pack the
 * 40-byte CDM launch + 4-byte weak barrier directly over the prior dispatch's
 * elidable weak barrier. */
struct hk_agx3_direct_dispatch_fast {
   const struct hk_api_shader *api_shader;
   struct hk_shader *s;
   struct hk_linked_shader *linked;
   struct hk_cs *cs;
   const void *loader;
   uint64_t cs_chunk_gpu;
   void *expected_cs_current;
   uint64_t sync_epoch;
   uint64_t non_push_generation;
   uint64_t root_generation;
   uint64_t last_root_ptr;
   uint64_t last_push_va;
   uint64_t program_va;
   uint64_t wg_min_wgs;
   uint64_t max_static_work;
   uint32_t word0_base;
   uint32_t word1_base;
   uint32_t weak_barrier_word;
   uint32_t last_groups[3];
   uint32_t last_global[3];
   uint32_t max_wg_size[3];
   uint32_t wg_max_threads;
   uint32_t wg_target_threads;
   uint32_t num_cores;
   uint32_t instrs;
   uint16_t api_local[3];
   uint16_t launch_local[3];
   uint16_t last_local[3];
   uint16_t ioto_length;
   uint16_t push_min_B;
   uint16_t push_size_B;
   uint16_t sets_slice_size_B;
   uint8_t ioto_reloc_count;
   uint8_t root0_reloc_count;
   uint8_t set_reloc_count;
   bool valid;
   bool no_group_count;
   bool has_twin_sources;
   bool wg_coalesce_eligible;
   bool wg_render_dependent;
   bool push_bypass_ready;
   bool sets_slice_bypass;
   bool desc_rebind_ready;
   bool root_patch_ready;
   bool root_inline_ioto;
   bool cached_cmd_mem;
   bool has_loops;
   bool uses_global_atomics;
   /* Cold template and relocation tables last so hot metadata stays in the
    * first cache lines of the struct. */
   struct hk_agx3_push_ioto_reloc root0_relocs[8];
   struct hk_agx3_push_ioto_reloc ioto_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_set_ioto_reloc set_relocs[HK_G17P_PATCH_MAX_RELOCS];
   uint8_t ioto_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
};

/*
 * Bump arena for the G17P Ioto programs one command buffer records. Semantic
 * program reuse happens before reservation; resource programs embed their
 * reserved address, so post-composition byte hashing cannot deduplicate them.
 * See hk_ioto_arena_core.h for why programs cannot each have a BO.
 */
struct hk_ioto_arena {
   /* Chunk currently being filled. Owned by hk_cmd_buffer::large_bos, unless
    * it is the span below, which has no bo of its own. */
   struct agx_bo *bo;
   struct hk_vdm_allocation *span;
   uint8_t *map;
   uint64_t base;
   uint32_t cursor;
   uint32_t capacity;

   /* Recording statistics, reported when the arena cannot grow. */
   uint32_t programs;
   uint64_t program_bytes;
   uint64_t chunk_bytes;
};

#define HK_MAX_DEFERRED_CLEARS 8

/* Several buffer copy regions in one compute dispatch (hk_cmd_meta.c). */
#define HK_COPY_BATCH_REGIONS 10

struct hk_meta_copy_batch_info {
   uint64_t src_addr[HK_COPY_BATCH_REGIONS];
   uint64_t dst_addr[HK_COPY_BATCH_REGIONS];
   uint32_t size[HK_COPY_BATCH_REGIONS];
};

struct hk_copy_batch {
   struct hk_meta_copy_batch_info info;
   uint32_t count;
   uint32_t chunk_size;
   uint32_t max_groups;
   uint64_t groups;
};

/* The copy batch of the vkCmdCopyBuffer2 calls recorded since the last
 * command that may observe them. dst_lo/dst_hi bound the destinations for
 * the transfer write tracking; crossed_barrier is set once a transfer-only
 * barrier was recorded after some of the regions. */
struct hk_copy_pending {
   struct hk_copy_batch batch;
   uint64_t dst_lo, dst_hi;
   bool device_address;
   bool crossed_barrier;
};

struct hk_cmd_buffer {
   struct vk_command_buffer vk;

   /* Intrusive link in hk_cmd_pool::dirty_cmds while non-pristine. Kept next
    * to `vk` so ResetCommandPool touches a single cacheline per dirty buffer. */
   struct list_head dirty_link;
   /* Set by hk_reset_cmd_buffer, cleared by vkBeginCommandBuffer. */
   bool g17p_pristine;

   /* Frame anatomy profiler only: API pipeline barriers recorded since the
    * last stream was created (see hk_cs::anatomy_api_barriers). */
   struct {
      uint32_t count;
      uint16_t mem, buf, img;
      uint64_t src, dst, src_access, dst_access;
   } anatomy_bar;

   /* frg-codegen v4: the per-recording BG/EOT cache (13.5 KiB) lives outside
    * `state` so the full-state memset of every reset no longer clears it;
    * hk_reset_cmd_buffer() invalidates the entries only when used. Entries are
    * only read when valid, so this is the same cache contract. */
   struct hk_g17p_bg_eot_cache_entry
      g17p_bg_eot_cache[HK_G17P_BG_EOT_CACHE_ENTRIES];
   uint8_t g17p_bg_eot_cache_next;
   bool g17p_bg_eot_cache_used;

   /* Set when any of the four contiguous native graphics caches inside
    * state.gfx (g17p_ioto..g17p_spilled_rt_descs) is populated, so AGX2 and
    * compute-only recordings skip clearing their 8.5 KiB on reset. */
   bool g17p_gfx_caches_used;

   struct hk_g17p_compute_launch_cache g17p_cs_cache;
   struct hk_g17p_cs_tex_cache g17p_cs_tex_cache;
   struct hk_agx3_direct_dispatch_fast g17p_cs_fast;
   bool g17p_cs_cache_used;

   /* Ray-tracing bind point state lives outside `state` so graphics and
    * compute recordings skip clearing and tearing down its descriptors. */
   struct hk_ray_tracing_state rt;
   bool used_rt;
   /* Set when compute bind-point state (state.cs.shader or descriptors) is
    * touched so graphics-only recordings skip clearing and tearing it down. */
   bool used_cs;
   /* Set when graphics bind-point state (state.gfx) is touched so compute-only
    * recordings skip clearing and tearing it down. */
   bool used_gfx;

   /* M5: the render pass instance that ended last, while the next one may
    * continue in its render stream instead of storing and reloading the
    * attachments (hk_m5_pass_merge_begin()). Kept outside `state` because its
    * fields are read only when `valid` is set. */
   struct hk_pass_merge_candidate {
      bool valid;
      /* The instance's single render stream, where its draws ended and
       * where its terminator left the stream and chunk. */
      struct hk_cs *cs;
      void *resume_current;
      void *after_current;
      void *end;
      /* The tracked state when the instance ended; the next instance may
       * continue only if none of it moved. */
      uint32_t next_seq;
      uint32_t sync_epoch;
      struct hk_cs *open_cs;
      void *open_cs_current;
      /* A recorded dependency orders the next instance after this one
       * beyond attachment operations; continuing then needs the stronger
       * conditions of hk_m5_ordered_refusal(). */
      bool ordered;
      /* A recorded barrier between this instance and the next has a graphics
       * first scope outside the attachment stages
       * (hk_m5_pass_merge_non_local_src()), so a final-pass resolve may not
       * merge into this stream. */
      bool non_local_src;
      /* A recorded barrier between this instance and the next made attachment
       * writes available (hk_m5_barrier_makes_att_visible()). */
      bool att_available;
      /* The render state the instance ended with. */
      struct hk_rendering_state render;
   } pass_merge, suspended_pass;

   /* How the command buffer begins and ends, for submit-time render packing
    * (hk_render_pack.h). */
   struct hk_render_pack_edges render_pack;

   /* Per-recording compute group-count cache (384 B) lives outside `state` so
    * empty and graphics-only command buffer resets skip zeroing it. */
   struct hk_group_count_cache_entry {
      uint32_t x, y, z, valid;
      uint64_t addr;
   } group_count_cache[16];
   bool used_group_count_cache;

   /* Per-recording draw-parameter and draw-ID upload caches, placed outside
    * `state` like group_count_cache so unused recordings skip zeroing them. */
   struct hk_draw_params_cache_entry {
      uint32_t first, first_instance, valid;
      uint64_t addr;
   } draw_params_cache[16];
   bool used_draw_params_cache;

   struct hk_draw_id_cache_entry {
      uint32_t draw_id, valid;
      uint64_t addr;
   } draw_id_cache[16];
   bool used_draw_id_cache;

   /* Per-recording PPP record upload cache (M5 HAL300 graphics core records
    * and G15/G16/G17P HAL200 standalone FS/CULL records). Records live in
    * immutable command-pool VDM memory for the command buffer's lifetime, so
    * exact byte matches reuse the uploaded GPU address without pool allocs. */
#define HK_PPP_RECORD_CACHE_SIZE 32u
#define HK_PPP_RECORD_MAX_BYTES  32u
   struct hk_ppp_record_cache_entry {
      uint64_t gpu_addr;
      uint8_t length;
      uint8_t valid;
      uint8_t bytes[HK_PPP_RECORD_MAX_BYTES];
   } ppp_record_cache[HK_PPP_RECORD_CACHE_SIZE];
   bool used_ppp_record_cache;

   /* 4-entry ring of packed M5 HAL300 graphics cores, keyed bytewise on the
    * zero-initialized fields struct (a pure function of its inputs and the
    * immutable device chip). Lives outside `state` and stays warm across
    * command-buffer resets. */
#define HK_M5_PPP_PACK_MEMO_SIZE 4u
   struct hk_m5_ppp_pack_memo_entry {
      struct agx_ppp_hal300_graphics_fields fields;
      struct agx_ppp_hal300_graphics_core state;
   } m5_ppp_pack_memo[HK_M5_PPP_PACK_MEMO_SIZE];
   uint8_t m5_ppp_pack_memo_valid;
   uint8_t m5_ppp_pack_memo_next;

   struct {
      struct hk_upload_stats upload_stats;
      bool compute_pair_simultaneous;
      struct {
         uint64_t id, addr;
      } constant_data[MESA_SHADER_STAGES];
      /* vkCmdBindDescriptorBuffersEXT() */
      uint64_t descriptor_buffers[HK_MAX_DESCRIPTOR_BUFFERS];
      struct hk_conditional_render_state conditional;

      uint8_t deferred_clear_count;
      bool deferred_clear_flushing;
      /* Recording a buffer-only command that does not touch their memory. */
      bool deferred_clear_hold;

      /* Suppress consumption of pending resets while recording another reset. */
      bool query_reset_recording;
      bool imm_write_recording;
      /* Adding to the pre-graphics stream's pending robust-index repairs. */
      bool robust_index_recording;
      /* Adding to the pre-graphics stream's pending G17P mesh skip jobs. */
      bool g17p_mesh_skip_recording;
      /* Acquiring the compute stream for a G17P indirect dispatch batch. */
      bool pending_indirect_recording;

      /* An event is set, reset or waited on: the host or another queue can
       * observe this recording before its submission completes. */
      bool uses_events;

      /* Recording hk_CmdWaitEvents(): the event waits stay recorded for the
       * pipeline barrier that carries its barriers. */
      bool brl_legacy_event_wait;

      /* A wait for an event the host may set: its barriers name HOST or no
       * device stage as their source (hk_CmdWaitEvents2()). */
      bool alias_host_wait;

      /* Scoped around direct/indirect AS builds, including their meta blits. */
      bool as_build_recording;

      /* Render stream holding unstamped inline occlusion availability records
       * (cs->oq_pending). Cleared by hk_flush_oq_pending() or
       * hk_resolve_pending_oq_available(). */
      struct hk_cs *oq_pending_render;

      /* AGX3: the last render pass instance stored a whole depth/stencil image
       * that nothing recorded since may have read. A later instance or clear
       * that overwrites depth and/or stencil over the whole image makes those
       * aspect stores dead (hk_take_pending_z_store()). Kept across exactly
       * the commands deferred clears survive (deferred_clear_hold). */
      struct hk_pending_z_store {
         struct hk_cs *cs;
         const struct hk_image *image;
         VkImageAspectFlags aspects;
         bool empty_tiles_other;
         bool empty_tiles_z;
         bool empty_tiles_s;
      } pending_z_store;

      /* M5: the open render stream is an ordered continuation (hk_cs::
       * m5_ordered) and a command recorded since may read the instance's
       * attachments through memory; the next draw ends the stream first. */
      bool m5_ordered_split;

      /* Cumulative GPU-built indirect Ioto bytes reserved in this recording,
       * bounding LOW_VA pressure across repeated indirect-count commands. */
      size_t indirect_vdm_ioto_bytes;

      /* Per recording; reported at submission so reused command buffers are
       * counted each time. Reasons overlap, total counts physical splits. */
      struct {
         uint64_t kept, splits;
         uint64_t reason[HK_BARRIER_SPLIT_COUNT];
      } barrier_stats;

      /* Guarded tail of `state`, skipped by the bulk reset memset:
       * - deferred_clear[]: guarded by deferred_clear_count above
       * - pending_msaa_resolve: guarded by .cs (cleared explicitly on reset)
       * - cs: guarded by cmd->used_cs (cleared on reset only when used; the
       *   3 cdm_barrier/stream bools are cleared explicitly otherwise)
       * - gfx: guarded by cmd->used_gfx (cleared on reset only when used). */
      struct hk_deferred_clear {
         struct hk_image *image;
         VkImageAspectFlags aspects;
         VkClearValue value;
         bool from_gfx;
         /* Finalized clear-only VDM stream kept alive when an empty clear
          * pass is deferred on native AGX3 / M5. Dropped if every cleared
          * attachment it owns is absorbed or superseded; left in
          * control_streams when a later render pass flushes it, so the clear
          * stays on VDM without a VDM->CDM->VDM crossing; dropped for a
          * compute fill on any other flush. */
         struct hk_cs *vdm_cs;
         struct hk_sync_dep gfx_dep[HK_SYNC_NUM_SQ];
      } deferred_clear[HK_MAX_DEFERRED_CLEARS];

      /* AGX3: the last ended single-stream multisample render pass stored one
       * active colour attachment without resolving it. An immediately following
       * full-image vkCmdResolveImage2 of that attachment can fold into cs's
       * end-of-tile program via store_and_resolve, avoiding a meta resolve pass. */
      struct hk_pending_msaa_resolve {
         struct hk_cs *cs;
         const struct hk_image *src_image;
         const struct hk_image *z_image;
         const struct hk_image *s_image;
         struct hk_native_pbe_descriptor src_eot_pbe;
         struct agx_tilebuffer_layout tib;
         VkFormat src_format;
         VkAttachmentLoadOp src_load_op;
         uint32_t src_mip_level;
         uint32_t src_base_layer;
         uint32_t next_seq;
         bool fs_barrier_seen;
      } pending_msaa_resolve;

      struct hk_compute_state cs;
      struct hk_graphics_state gfx;
   } state;

   struct {
      struct hk_uploader main, usc, root, vdm, streams;
   } uploader;

   /* Command-pool slab spans leased by this command buffer's VDM uploader. */
   struct list_head vdm_allocations;
   /* Most recently addressed span. Recording often references the current
    * 4 KiB VDM chunk many times before moving to the next one. */
   struct hk_vdm_allocation *g17p_vdm_last_allocation;

   /* List of all recorded control streams */
   struct list_head control_streams;

   /* Current recorded control stream */
   struct {
      /* VDM stream for 3D */
      struct hk_cs *gfx;

      /* CDM stream for compute */
      struct hk_cs *cs;

      /* CDM stream that executes immediately before the current graphics
       * control stream. Used for geometry shading, tessellation, etc.
       */
      struct hk_cs *pre_gfx;

      /* CDM stream that will execute after the current graphics control stream
       * finishes. Used for queries.
       */
      struct hk_cs *post_gfx;
   } current_cs;

   /* Tessellation stages of the current render's draws, not yet in pre_gfx */
   struct hk_tess_batch tess_batch;
   struct hk_gs_batch gs_batch;

   /* Recorded dependencies between control streams, see hk_sync.h. */
   struct hk_sync_state sync;

   /* Tile hazards: struct hk_sync_pass_record for every recorded pass
    * instance footprint, in recording order. Cleared by hk_sync_reset. */
   struct util_dynarray sync_pass_records;

   /* struct hk_oq_end for every occlusion query this command buffer ends. */
   struct util_dynarray oq_ends;

   /* Segment counters this command buffer owns (uint16_t), and the additions
    * not yet recorded (uint32_t, destination | source << 16). */
   struct util_dynarray oq_segments;
   struct util_dynarray oq_merges;

   /* Availability addresses (uint64_t) of queries that ended overlapped. A
    * waiting copy must not start before the additions reach them. */
   struct util_dynarray oq_merged_available;

   /* Are we currently inside a vk_meta operation? This alters sample location
    * behaviour.
    */
   bool in_meta;

   /* Flags passed to vkBeginCommandBuffer(). */
   VkCommandBufferUsageFlags usage_flags;

   /* CmdClearAttachments is the sole vk_meta operation affected by
    * conditional rendering. */
   bool conditional_meta;

   /* True while recording the meta draw inside vkCmdClearAttachments. */
   bool in_clear_attachments;

   /* True while hk_begin_rendering() records its pass-start clear draw. */
   bool in_begin_rendering_clear;

   /* Single-kick vkCmdTraceRays* on M5: while set, hk_dispatch_m5_native
    * writes the kernel's launch record (40-byte direct launch + barrier) here
    * instead of into the control stream. */
   uint8_t *m5_rt_capture;
   bool m5_rt_captured;

   /* XXX: move me?
    *
    * Indirect draw generated by the indirect GS translator.
    */
   uint64_t geom_index_buffer;
   uint32_t geom_index_count;
   uint32_t geom_instance_count;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   bool heap_slot_assigned;
   uint8_t heap_slot;
   /* Geometry heap ring slots this recording leases, one bit per slot,
    * returned by hk_cmd_release_heap_slots() on reset or free. */
   uint8_t heap_leased;
   /* Set by the first submission of this recording that leases heap slots
    * (hk_submit_count_heap_slots()); cleared on reset or free. */
   uint32_t heap_submitted;

   /* The push descriptor sets hk_meta_begin() saves, each only as long as
    * its layout, stacked in the order nested meta operations begin. */
   struct util_dynarray meta_push_saves;

   /* Buffer copy regions recorded but not yet dispatched, so consecutive
    * vkCmdCopyBuffer2 calls share one copy dispatch (hk_cmd_meta.c). */
   struct hk_copy_pending copy_pending;

   /* Owned BOs and retained references needed by recorded commands. */
   struct util_dynarray large_bos;
   /* Direct-mapped temporal cache avoids rescanning large_bos for the linked
    * vertex/fragment shader, setup and rodata BOs repeated by every draw. */
   struct agx_bo *recent_retained_bos[16];
   /* Open-addressed pointer set of the BOs hk_cmd_buffer_retain_bo() has
    * appended to large_bos (capacity a power of two, or zero). A recording
    * retains one BO per distinct shader/setup/program it publishes, so a
    * linear scan of large_bos on every temporal-cache miss grew quadratically
    * with the number of pipelines a command buffer uses. */
   struct agx_bo **retained_set;
   uint32_t retained_set_capacity;
   uint32_t retained_set_count;
   /* While retained_set_count == 0, up to HK_RETAINED_INLINE_MAX unique BOs
    * live inline in recent_retained_bos[0..retained_inline_count-1]. */
#define HK_RETAINED_INLINE_MAX 8u
   uint8_t retained_inline_count;

   /* M5: every attachment-capable image (hk_image) a graphics push descriptor
    * has referenced since recording began. Push descriptors stay valid until
    * overwritten, so an image recorded here may still be readable by the
    * bound shaders (hk_m5_ordered_refusal()). Created on first use. */
   struct set *m5_pushed_images;

   /* Executable USC-window arena the G17P Ioto programs recorded by this
    * command buffer are bump-allocated from. Its chunks are owned by
    * large_bos, so it dies with the recording like every other program
    * reference. */
   struct hk_ioto_arena ioto;

   /* With hk_device::host_alias.dynamic: the application dependencies
    * recorded without memory scope (struct hk_alias_site), written once an
    * import may alias (hk_cdm_alias_scope()). alias_patched (atomic) once
    * they are; alias_registered (atomic) while alias_link is in
    * hk_device::host_alias.cmd_buffers. */
   struct util_dynarray alias_sites;
   uint32_t alias_patched;
   uint32_t alias_registered;
   struct list_head alias_link;

   /* Device-monotonic generation set on hk_EndCommandBuffer, bumped if alias
    * or sparse patch sites are rewritten, and cleared on begin/reset/destroy. */
   uint64_t pack_gen;

   /* AGX2 reduced-word CDM barrier records emitted while no sparse resource
    * existed (struct hk_sparse_site), upgraded to the full word at submit
    * when dev->sparse_used is set (hk_submit_patch_sparse_sites()). */
   struct util_dynarray sparse_sites;
};

/* A patch site: the stream word of a barrier record an application
 * dependency was recorded with, without memory scope, because no host import
 * could alias then (hk_cdm_alias_scope()). `value` is the memory-scoped
 * strong flush (hk_device::host_alias.flush_word), which only strengthens
 * the record: a weak ordering record, or a strong flush, becomes the strong
 * flush with memory scope, as hk_cdm_flush() upgrades in place. A
 * site stays a barrier record for the life of the recording: an application
 * dispatch after it no longer drops it, and a merge that folds a leading
 * barrier over it writes a barrier. */
struct hk_alias_site {
   uint32_t *word;
   uint32_t value;
};

/* Moves the patch sites of cmd in [from, from_end), copied to `to` without
 * their first `skip` bytes, which were folded into the record just before
 * `to` (hk_cs_merge_cdm_until()). */
static inline void
hk_cmd_buffer_move_alias_sites(struct hk_cmd_buffer *cmd, const void *from,
                               const void *from_end, uint8_t *to, size_t skip)
{
   util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, site) {
      const uint8_t *word = (const uint8_t *)site->word;
      if (word < (const uint8_t *)from || word >= (const uint8_t *)from_end)
         continue;

      /* A site in the folded leading record moves to the trailing record
       * that absorbed it. */
      const size_t offset = word - (const uint8_t *)from;
      site->word = (uint32_t *)(offset < skip ? to - AGX3_CDM_BARRIER_SIZE
                                              : to + offset - skip);
   }
}
/* A patch site: the stream word of an AGX2 barrier record emitted with the
 * reduced flag word while the device held no sparse resource. `value` is
 * the full-word record, written at submit when a sparse resource exists by
 * then (hk_submit_patch_sparse_sites()). */
struct hk_sparse_site {
   uint32_t *word;
   uint32_t value;
};

/* Whether an application dependency recorded now needs memory scope: as
 * hk_cdm_alias_scope(), and also, with host_alias.dynamic, in a command
 * buffer that waits for an event the host may set. Such a wait is the one way
 * an execution that already started can reach memory aliased after it
 * started (VUID-vkCmdWaitEvents2-pEvents-03839), and by then the CDM may
 * have read the records past the wait (about 256 bytes of stream on G17P),
 * so writing its sites comes too late. Setting an event, as DXVK does for
 * its event queries, lets nothing in. */
bool hk_cmd_alias_scope(struct hk_cmd_buffer *cmd);

/* After an application dependency was recorded into cs without memory scope
 * because hk_cmd_alias_scope() was false: with host_alias.dynamic, records
 * the stream's last record as a patch site, or, without such a record,
 * flushes with memory scope now. */
void hk_cdm_note_alias_site(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* Before emitting an AGX3 compute dispatch: if a prior pure-SSBO barrier
 * deferred its visibility flush and this dispatch consumes images/texels/
 * indirect/meta/ray-traversal (`needs_flush`), emit the strong flush now;
 * otherwise retain the sticky obligation across unrelated SSBO-only dispatches
 * until a strong flush or stream close. Mark `cdm_stream_has_images` only when
 * the dispatch can write PBE/images or meta/RT state (`writes_images`). */
void hk_agx3_prepare_cdm_dispatch_ex(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs, bool needs_flush,
                                     bool writes_images);
void hk_agx3_prepare_cdm_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  bool uses_images);

/* Writes the command buffer's patch sites, once. Callers ensure no reset
 * runs concurrently; two writers write the same words. */
void hk_cmd_buffer_patch_alias_sites(struct hk_cmd_buffer *cmd);

/* Records the just-emitted reduced-word AGX2 barrier record at `word` as a
 * sparse patch site in cs's stream (hk_cdm_flush()). */
void hk_cdm_note_sparse_site(struct hk_cs *cs, uint32_t *word);

/* Writes each submitted command buffer's sparse patch sites, once
 * dev->sparse_used is set: an upgrade only strengthens the record. */
void hk_submit_patch_sparse_sites(struct hk_device *dev,
                                  struct vk_command_buffer *const *cmds,
                                  unsigned count);

/* Transfer entry points bracket their recording so the streams they create
 * belong to the transfer stage class (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT and
 * its sub-stages). Nesting is fine: meta helpers re-enter through the
 * dispatch table. */
static inline void
hk_sync_xfer_begin(struct hk_cmd_buffer *cmd)
{
   /* An outermost transfer without a known destination may write anything
    * (hk_sync_note_xfer_write()). */
   if (cmd->sync.xfer_depth++ == 0)
      cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){ .img_bloom = UINT64_MAX };
   else
      cmd->sync.xfer_dst.img_bloom = UINT64_MAX;
}

static inline void
hk_sync_xfer_begin_dst_bloom(struct hk_cmd_buffer *cmd, uint64_t lo,
                             uint64_t hi, bool device_address,
                             uint64_t img_bloom)
{
   struct hk_sync_xfer_dst *dst = &cmd->sync.xfer_dst;
   if (cmd->sync.xfer_depth++ == 0) {
      *dst = (struct hk_sync_xfer_dst){
         .lo = lo,
         .hi = hi,
         .img_bloom = img_bloom,
         .valid = lo < hi,
         .device_address = device_address,
         .img_bloom_known = true,
      };
   } else {
      if (dst->valid && lo < hi) {
         dst->lo = MIN2(dst->lo, lo);
         dst->hi = MAX2(dst->hi, hi);
         dst->device_address |= device_address;
      }
      dst->img_bloom = dst->img_bloom_known ? (dst->img_bloom | img_bloom)
                                            : UINT64_MAX;
   }
}

/* As hk_sync_xfer_begin(), for a transfer whose writes stay inside the GPU
 * VA range [lo, hi). device_address says shaders may also reach the range
 * through a buffer device address. A nested transfer widens the range of the
 * outermost one. */
static inline void
hk_sync_xfer_begin_dst(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi,
                       bool device_address)
{
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, device_address, 0);
}

static inline void
hk_sync_xfer_end(struct hk_cmd_buffer *cmd)
{
   assert(cmd->sync.xfer_depth > 0);
   if (--cmd->sync.xfer_depth == 0)
      cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){0};
}

/* The latest stream of best and every noted stream: graphics work that may
 * access memory this command buffer cannot see. */
static inline struct hk_cs *
hk_sync_xfer_match_all(const struct hk_cmd_buffer *cmd, struct hk_cs *best)
{
   return hk_sync_later(best, cmd->sync.xfer_latest_cs);
}

/* The latest stream of best and the noted streams that write [lo, hi).
 * Rejects ranges outside the [xfer_min_lo, xfer_max_hi) bounding box in O(1)
 * without scanning xfer_writes[]. Empty ranges (lo == hi) never match a known
 * write; wrapped ranges (lo > hi) conservatively match all pending transfers. */
static inline struct hk_cs *
hk_sync_xfer_match(const struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi,
                   struct hk_cs *best)
{
   const struct hk_sync_state *st = &cmd->sync;
   if (unlikely(lo >= hi)) {
      if (lo == hi)
         return st->xfer_any ? hk_sync_later(best, st->xfer_any) : best;
      return hk_sync_xfer_match_all(cmd, best);
   }
   if (likely(lo >= st->xfer_max_hi || hi <= st->xfer_min_lo))
      return st->xfer_any ? hk_sync_later(best, st->xfer_any) : best;
   return hk_sync_xfer_match_slow(cmd, lo, hi, best);
}

/*
 * One reservation inside the Ioto arena: where the program is to be composed,
 * and the address the composer must be given for it.
 */
struct hk_ioto_reservation {
   void *map;
   uint64_t va;
};

/*
 * Reserve `size` bytes of executable USC-window space for one Ioto program.
 * On failure the command buffer error is already set.
 */
bool hk_cmd_reserve_ioto_program_slow(struct hk_cmd_buffer *cmd, size_t size,
                                      const char *label,
                                      struct hk_ioto_reservation *reservation);

/* AGX_IOTO_PROGRAM_ALIGNMENT, checked in hk_ioto_arena.c. */
#define HK_IOTO_PROGRAM_ALIGNMENT 64u

static inline bool
hk_cmd_reserve_ioto_program(struct hk_cmd_buffer *cmd, size_t size,
                            const char *label,
                            struct hk_ioto_reservation *reservation)
{
   /* The placement hk_ioto_arena_place() computes, in the current chunk. */
   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
   if (likely(reservation && size != 0 && size <= UINT32_MAX && arena->map &&
              arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity &&
                 (uint32_t)size <= arena->capacity - offset)) {
         *reservation = (struct hk_ioto_reservation){
            .map = arena->map + offset,
            .va = arena->base + offset,
         };
         arena->cursor = offset + (uint32_t)size;
         return true;
      }
   }

   return hk_cmd_reserve_ioto_program_slow(cmd, size, label, reservation);
}

/*
 * Publish the `length` bytes composed at reservation->map and return the
 * reserved address for the launch record.
 */
uint64_t hk_cmd_publish_ioto_program(struct hk_cmd_buffer *cmd,
                                     const struct hk_ioto_reservation *
                                        reservation,
                                     size_t length);

/* Clean the current chunk's programs from the CPU cache (cached command
 * memory); hk_cmd_buffer_publish_cached_uploads() fences it. */
bool hk_ioto_arena_clean(struct hk_cmd_buffer *cmd);

/* Release the arena's bookkeeping. The chunks themselves are in large_bos. */
void hk_ioto_arena_finish(struct hk_cmd_buffer *cmd);

VK_DEFINE_HANDLE_CASTS(hk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops hk_cmd_buffer_ops;

static inline struct hk_cmd_pool *
hk_cmd_buffer_pool(struct hk_cmd_buffer *cmd)
{
   return (struct hk_cmd_pool *)cmd->vk.pool;
}

/* Whether the current blend state reads the blend constants. Derived from
 * the dynamic graphics state at each use rather than cached: the fragment
 * stage program (its blend-constant uniform range) is built by bind-time and
 * BeginRendering preparation as well as by the draw, and that preparation
 * runs before the draw-time dirty-state flush. A cached copy refreshed only
 * by that flush was stale there, so the first draw after a blend-equation
 * change published a fragment program without the blend-constant range and
 * the epilog read unwritten uniforms. Blend-constant value changes dirty and
 * re-upload the root (invalidating prepared->valid and moving the root
 * address), while changes in whether an epilog reads blend constants change
 * linked_fs. */
static inline bool
hk_uses_blend_constant(const struct vk_color_blend_state *cb)
{
   static_assert(VK_BLEND_FACTOR_CONSTANT_COLOR + 3 ==
                    VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
                 "constant factors are contiguous");

   for (unsigned i = 0; i < cb->attachment_count; ++i) {
      const unsigned factors[] = {
         cb->attachments[i].src_color_blend_factor,
         cb->attachments[i].src_alpha_blend_factor,
         cb->attachments[i].dst_color_blend_factor,
         cb->attachments[i].dst_alpha_blend_factor,
      };

      for (unsigned j = 0; j < ARRAY_SIZE(factors); ++j) {
         if (factors[j] >= VK_BLEND_FACTOR_CONSTANT_COLOR &&
             factors[j] <= VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA)
            return true;
      }
   }

   return false;
}

static inline bool
hk_cmd_uses_blend_constant(const struct hk_cmd_buffer *cmd)
{
   return hk_uses_blend_constant(&cmd->vk.dynamic_graphics_state.cb);
}

/*
 * The hardware vertex shader is supplied by the last geometry stage. The
 * geometry pipeline is vertex->tess->geometry so we search backwards.
 */
static inline struct hk_shader *
hk_bound_hw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];

   /* A mesh pipeline has no vertex, tessellation or geometry stage; its
    * native mesh variant is the hardware vertex program. */
   if (mesh)
      return &mesh->variants[HK_MESH_VARIANT_MAIN];
   else if (gs)
      return &gs->variants[HK_GS_VARIANT_RAST];
   else if (tes)
      return &tes->variants[HK_VS_VARIANT_HW];
   else
      return &vs->variants[HK_VS_VARIANT_HW];
}

static inline struct hk_shader *
hk_bound_sw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);

   /* Mesh pipelines: the raster variant is both the hardware and the only
    * vertex program (no attributes, no prolog remap). */
   if (!vs)
      return hw_vs;

   if (hw_vs == &vs->variants[HK_VS_VARIANT_HW])
      return hw_vs;
   else
      return &vs->variants[HK_VS_VARIANT_SW];
}

static inline struct hk_shader *
hk_bound_sw_vs_before_gs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *api = tes ?: vs;

   /* Mesh pipelines have no software vertex stage. */
   if (!api)
      return NULL;

   return &api->variants[HK_VS_VARIANT_SW];
}

struct agx_ptr hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                                       struct hk_uploader *uploader,
                                       uint32_t size, uint32_t alignment,
                                       enum hk_cmd_bo_type type);

struct agx_ptr hk_pool_alloc_from_slow_cached(struct hk_cmd_buffer *cmd,
                                              struct hk_uploader *uploader,
                                              uint32_t size, uint32_t alignment,
                                              enum hk_cmd_bo_type type,
                                              bool *cpu_cached_out);

/* Bump allocation from the uploader's current BO; a new BO or a large
 * allocation takes hk_pool_alloc_from_slow(). */
static inline struct agx_ptr
hk_pool_alloc_from(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                   uint32_t size, uint32_t alignment,
                   enum hk_cmd_bo_type type)
{
   assert(alignment > 0);
   const uint32_t offset = align(uploader->offset, alignment);
   if (likely(uploader->map != NULL && offset <= uploader->capacity &&
              size <= uploader->capacity - offset)) {
      uploader->offset = offset + size;
      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   return hk_pool_alloc_from_slow(cmd, uploader, size, alignment, type);
}

static inline struct agx_ptr
hk_pool_alloc_from_cached(struct hk_cmd_buffer *cmd,
                          struct hk_uploader *uploader, uint32_t size,
                          uint32_t alignment, enum hk_cmd_bo_type type,
                          bool *cpu_cached_out)
{
   assert(alignment > 0);
   const uint32_t offset = align(uploader->offset, alignment);
   if (likely(uploader->map != NULL && offset <= uploader->capacity &&
              size <= uploader->capacity - offset)) {
      uploader->offset = offset + size;
      *cpu_cached_out = uploader->cpu_cached;
      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   return hk_pool_alloc_from_slow_cached(cmd, uploader, size, alignment, type,
                                         cpu_cached_out);
}

struct agx_ptr hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size,
                                uint32_t alignment);
struct agx_ptr hk_pool_vdm_primary_alloc(struct hk_cmd_buffer *cmd,
                                         uint32_t size, uint32_t alignment);

uint64_t hk_g17p_vdm_compact(struct hk_cmd_buffer *cmd, uint64_t primary);
uint64_t hk_g17p_vdm_alias(struct hk_cmd_buffer *cmd, uint64_t primary);

uint64_t hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                        uint32_t size, uint32_t alignment);

/*
 * G17P does not honour the low five bits of the texture-table pointer that
 * the combined-sampler ABIs publish in uniform halves 0..3: the 32-byte
 * texture state is read as if the pointer were 32-byte aligned.  Sampled-image
 * descriptors only have 8-byte alignment and a 72-byte stride in a descriptor
 * set, so set address + binding offset is generally not a valid table
 * pointer.  Measured on G17P with vkCmdBlitImage of D32_SFLOAT_S8_UINT, whose
 * pushed set holds the depth and stencil texture words at offsets 72 and 144:
 * every depth and stencil texel read back wrong, and when the qword before
 * the stencil texture word (the depth descriptor's last qword) was nonzero the
 * texture unit's read faulted (VM error at 0x40000000000, VK_ERROR_DEVICE_LOST
 * in Pokemon Scarlet).  The same descriptor bytes published at a 32-byte
 * aligned address -- including 32 mod 64 -- read back exactly and never
 * faulted, while 8 and 16 mod 32 still read back wrong.
 *
 * Returns texture_va when it is already aligned, otherwise the address of a
 * 32-byte-aligned command-buffer copy of the descriptor record (texture word
 * plus the software fields after it, which descriptor crawls through the
 * same pointer may read), or 0 on allocation failure.  The ABIs using this
 * that need a copy are not selected when sampled-image update-after-bind is
 * enabled.  The direct txf ABI may still publish an already aligned live set
 * pointer in that case.  The combined-sampler ABIs also snapshot the
 * descriptor's sampler index at record time, so their copies hold what the set
 * holds when the commands execute.
 */
#define HK_G17P_TEXTURE_STATE_ALIGN 32

uint64_t hk_g17p_texture_state_pointer(struct hk_cmd_buffer *cmd,
                                       uint64_t texture_va,
                                       const void *descriptor,
                                       uint32_t available_B);
uint64_t hk_pool_usc_upload(struct hk_cmd_buffer *cmd, const void *data,
                            uint32_t size, uint32_t alignment);

/* Keep externally owned storage referenced by recorded GPU commands alive for
 * the command-buffer lifetime. Repeated uses of the same BO are deduplicated.
 */
void hk_cmd_buffer_retain_bo(struct hk_cmd_buffer *cmd, struct agx_bo *bo);
void hk_cmd_buffer_release_bos(struct hk_cmd_buffer *cmd,
                               struct agx_device *dev);

static inline struct agx_ptr
hk_pool_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   return hk_pool_alloc_from(cmd, &cmd->uploader.main, size, alignment,
                             HK_CMD_BO_MAIN);
}

static inline struct agx_ptr
hk_pool_usc_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   return hk_pool_alloc_from(cmd, &cmd->uploader.usc, size, alignment,
                             HK_CMD_BO_USC);
}

/*
 * Allocate a payload that a VDM record references through its 40-bit pointer.
 * HAL200 draw-state fields are narrower than the VDM control-stream pointer,
 * so those payloads retain a device-global low alias. Control-stream roots
 * themselves use the constrained main heap directly.
 */
static inline struct agx_ptr
hk_pool_vdm_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Bump-allocate from the current VDM chunk and derive its compact pointer
    * from the chunk's alias.  Allocations never overlap, so this is the
    * address hk_g17p_vdm_compact() resolves through the chunk's
    * hk_vdm_allocation; anything else takes the general path below. */
   struct hk_uploader *vdm = &cmd->uploader.vdm;
   const uint32_t vdm_offset = align(vdm->offset, alignment);
   uint32_t vdm_compact;
   if (likely(vdm->map && vdm_offset <= vdm->capacity &&
              size <= vdm->capacity - vdm_offset &&
              hk_g17p_vdm_low_window_enabled(&dev->dev) &&
              agx_g17p_vdm_alias_compact_inline(vdm->vdm_alias + vdm_offset,
                                                &vdm_compact) &&
              vdm_compact != 0)) {
      vdm->offset = vdm_offset + size;
      return (struct agx_ptr){
         .gpu = vdm_compact,
         .cpu = vdm->map + vdm_offset,
      };
   }

   struct agx_ptr T = hk_pool_vdm_primary_alloc(cmd, size, alignment);

   if (T.gpu && hk_g17p_vdm_low_window_enabled(&dev->dev)) {
      T.gpu = hk_g17p_vdm_compact(cmd, T.gpu);
      if (!T.gpu) {
         vk_command_buffer_set_error(&cmd->vk,
                                     VK_ERROR_OUT_OF_DEVICE_MEMORY);
         T.cpu = NULL;
      }
   }

   return T;
}

bool hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
/* A depth/stencil clear touched the pass's attachment (ZLS elision). */
void hk_g17p_note_depth_clear(struct hk_cmd_buffer *cmd,
                              VkImageAspectFlags aspects);

uint64_t hk_default_sample_positions(unsigned nr_samples);

void hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why);

/* Dispatch the buffer copies queued by vkCmdCopyBuffer2 (hk_copy_pending).
 * Called on entry to every command that is not such a copy and may record
 * work or a dependency, before it changes any state. */
void hk_copy_pending_flush(struct hk_cmd_buffer *cmd);

static inline void
hk_copy_pending_drain(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->copy_pending.batch.count))
      hk_copy_pending_flush(cmd);
}

/* A dependency that only orders transfer commands among themselves keeps
 * the queued copies open (hk_cmd_meta.c). */
bool hk_copy_pending_barrier_keeps(const VkDependencyInfo *dep);
#define hk_flush_deferred_clears(cmd) hk_flush_deferred_clears_why(cmd, __func__)

/* As hk_flush_deferred_clears(), for the deferred clears a render pass that
 * is being recorded did not absorb. */
void hk_flush_deferred_clears_before_render(struct hk_cmd_buffer *cmd);

/* Aspects of the depth/stencil image of the pending store are overwritten as a
 * whole before anything read them: drop those aspect stores (see
 * hk_take_pending_z_store()). */
static inline void
hk_kill_pending_z_store_aspects(struct hk_cmd_buffer *cmd,
                                VkImageAspectFlags kill_aspects)
{
   struct hk_pending_z_store *p = &cmd->state.pending_z_store;
   const VkImageAspectFlags kill = p->aspects & kill_aspects;
   if (!p->cs || !kill)
      return;

   agx_unpack(NULL, &p->cs->cr.zls_control, ZLS_CONTROL, control);
   if (kill & VK_IMAGE_ASPECT_DEPTH_BIT) {
      control.z_store = false;
      p->empty_tiles_z = false;
   }
   if (kill & VK_IMAGE_ASPECT_STENCIL_BIT) {
      control.s_store = false;
      p->empty_tiles_s = false;
   }
   agx_pack(&p->cs->cr.zls_control, ZLS_CONTROL, cfg) {
      cfg = control;
   }

   p->aspects &= ~kill;
   p->cs->cr.process_empty_tiles =
      p->empty_tiles_other || p->empty_tiles_z || p->empty_tiles_s;
   if (!p->aspects)
      p->cs = NULL;
}
void hk_deferred_clears_hold_buffer(struct hk_cmd_buffer *cmd, uint64_t addr,
                                    uint64_t size);
bool hk_defer_clear(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    VkImageAspectFlags aspects, const VkClearValue *value,
                    uint32_t range_count, const VkImageSubresourceRange *ranges);
const VkRenderingInfo *
hk_take_deferred_clears(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                        VkRenderingInfo *copy,
                        VkRenderingAttachmentInfo *color,
                        VkRenderingAttachmentInfo *depth,
                        VkRenderingAttachmentInfo *stencil);

void hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs);
void hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs);

/* Record the first command-buffer recording failure and its site without
 * pulling __vk_errorf from libvulkan_runtime into standalone unit tests. */
static inline VkResult
hk_cmd_buffer_record_error_at(struct hk_cmd_buffer *cmd, VkResult error,
                              const char *file, int line)
{
   assert(error != VK_SUCCESS);
   if (cmd->vk.record_result == VK_SUCCESS) {
      cmd->vk.record_result = error;
      cmd->vk.record_result_file = file;
      cmd->vk.record_result_line = line;
   }
   return error;
}

#define hk_cmd_buffer_set_error(cmd, error) \
   hk_cmd_buffer_record_error_at(cmd, error, __FILE__, __LINE__)

/* A control stream outside the command buffer's list of streams, on a root
 * of hk_cs_root_size() bytes. */
static inline struct hk_cs *
hk_cs_create_at(struct hk_cmd_buffer *cmd, bool compute, struct agx_ptr root)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cmd_pool *pool = cmd->vk.pool ? hk_cmd_buffer_pool(cmd) : NULL;
   size_t initial_size = hk_cs_root_size(dev->dev.chip, compute);

   /* Recycle a pool-owned hk_cs (keeping warm dynarray storage across resets)
    * when available to avoid per-stream heap traffic on steady-state recordings.
    *
    * struct hk_cs is partitioned into four contiguous sections:
    *   1. [0 .. tib): common CDM/VDM header and guard flags (always zeroed)
    *   2. [tib .. m5_ppp_emitted): graphics-only fields (zeroed for VDM only)
    *   3. [m5_ppp_emitted .. compute_resources): guarded tail buffers (never
    *      bulk-zeroed; attachment counts are cleared explicitly)
    *   4. [compute_resources .. end): recycled dynarrays (initialized only on
    *      fresh allocation; hk_cs_recycle() already clears them for reuse). */
   static_assert(offsetof(struct hk_cs, m5_ppp_emitted) >
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, compute_attachments) >
                    offsetof(struct hk_cs, fragment_attachments) &&
                 offsetof(struct hk_cs, compute_resources) >
                    offsetof(struct hk_cs, compute_attachments),
                 "hk_cs sections must stay ordered: common, graphics, tail, dynarrays");
   static_assert(offsetof(struct hk_cs, render_pack_has_full_programs) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, m5_ppp_emitted_valid) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, agx3_vdm_vs_emitted_valid) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, agx2_vdm_vs_emitted_valid) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, m5_render_resources_last_size) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, oq_pending_count) <
                    offsetof(struct hk_cs, tib),
                 "guard flags must sit in the zeroed common prefix of hk_cs");

   struct hk_cs *cs;
   if (pool && !list_is_empty(&pool->free_cs)) {
      cs = list_first_entry(&pool->free_cs, struct hk_cs, node);
      list_del(&cs->node);
      pool->num_free_cs--;
   } else {
      cs = malloc(sizeof(*cs));
      if (!cs) {
         hk_cmd_buffer_set_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      cs->compute_resources = UTIL_DYNARRAY_INIT;
      cs->render_resources = UTIL_DYNARRAY_INIT;
      cs->imm_writes = UTIL_DYNARRAY_INIT;
      cs->imm_write_query_ranges = UTIL_DYNARRAY_INIT;
      cs->oq_stamps = UTIL_DYNARRAY_INIT;
      cs->query_access_ranges = UTIL_DYNARRAY_INIT;
      cs->pending_indirect = UTIL_DYNARRAY_INIT;
      cs->scissor = UTIL_DYNARRAY_INIT;
      cs->depth_bias = UTIL_DYNARRAY_INIT;
   }
   memset(cs, 0,
          compute ? offsetof(struct hk_cs, tib)
                  : offsetof(struct hk_cs, m5_ppp_emitted));
   cs->cmd = cmd;
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   cs->addr = root.gpu;
   cs->start = root.cpu;
   cs->root_size = initial_size;
   cs->chunk = root;
   cs->current = root.cpu;
   cs->end = root.cpu + initial_size;
   list_inithead(&cs->node);
   /* Only known meta destinations are collected so far. */
   cs->compute_attachments.count = 0;
   cs->compute_attachments.complete = false;
   cs->fragment_attachments.count = 0;
   cs->fragment_attachments.complete = false;
   return cs;
}

static inline struct hk_cs *
hk_cs_create(struct hk_cmd_buffer *cmd, bool compute)
{
   /* Allocate root control stream */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct agx_ptr root =
      hk_pool_cs_alloc(cmd, hk_cs_root_size(dev->dev.chip, compute), 1024);
   return root.cpu ? hk_cs_create_at(cmd, compute, root) : NULL;
}

static inline void hk_flush_oq_pending(struct hk_cmd_buffer *cmd);
static inline void hk_cs_destroy(struct hk_cs *cs);
static void hk_cmd_buffer_end_compute_internal(struct hk_cmd_buffer *cmd,
                                               struct hk_cs **ptr);
static inline bool
hk_agx3_can_batch_indirect_compute(enum agx_chip chip)
{
   return agx_chip_has_cap(chip, AGX_CAP_CDM_BATCHED_INDIRECT);
}

void hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

static inline struct hk_cs *
hk_cmd_buffer_get_cs_general(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                             bool compute)
{
   /* Any recorded work may read an image with a deferred clear, or the
    * depth image of a pending store. */
   if (unlikely(cmd->state.deferred_clear_count) &&
       !cmd->state.deferred_clear_flushing && !cmd->state.deferred_clear_hold)
      hk_flush_deferred_clears(cmd);
   if (unlikely(cmd->state.pending_z_store.cs) &&
       !cmd->state.deferred_clear_hold)
      cmd->state.pending_z_store.cs = NULL;
   if (unlikely(cmd->state.pending_msaa_resolve.cs))
      cmd->state.pending_msaa_resolve.cs = NULL;
   if (unlikely(cmd->state.oq_pending_render) &&
       (ptr == &cmd->current_cs.post_gfx ||
        cmd->current_cs.gfx != cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);

   if (vk_command_buffer_has_error(&cmd->vk))
      return NULL;

   /* Other work for a pre-graphics stream follows the robust-index repairs
    * recorded before it. Launched here, before this call can decide to end
    * the stream, so the launch never runs inside the stream's own end. */
   if (compute && *ptr && unlikely((*ptr)->robust_index_pending.count) &&
       !cmd->state.robust_index_recording) {
      hk_flush_robust_index_pending(cmd, *ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }
   if (compute && *ptr && unlikely((*ptr)->g17p_mesh_skip_pending.count) &&
       !cmd->state.g17p_mesh_skip_recording) {
      hk_flush_g17p_mesh_skip_pending(cmd, *ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }

   if (compute && *ptr && unlikely((*ptr)->pending_indirect.size) &&
       !cmd->state.pending_indirect_recording) {
      hk_flush_pending_indirect(cmd, *ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }

   if (*ptr && (*ptr)->g18_dispatch_sealed) {
      if ((*ptr)->imm_writes.size)
         hk_dispatch_imm_writes(cmd, *ptr);
      *ptr = NULL;
   }

   /* A recorded dependency may have ordered the open general compute stream
    * after work that follows it in the list. It is then ended, and the work
    * goes into a stream positioned after that requirement. Work of a new
    * stage class must also update the reused stream's kind and dependencies,
    * so later barriers include transfers and meta graphics emitted there. */
   if (*ptr && ptr == &cmd->current_cs.cs &&
       (cmd->sync.cs_check_pending ||
        (hk_sync_general_cs_kind(cmd) & ~(*ptr)->sync.kind)))
      hk_sync_check_cs(cmd);

   /* Work for the pre-graphics stream follows batched tessellation or geometry
    * stages of the draws recorded before it. */
   if (ptr == &cmd->current_cs.pre_gfx &&
       ((cmd->tess_batch.draws && !cmd->tess_batch.recording) ||
        (cmd->gs_batch.draws && !cmd->gs_batch.recording)))
      hk_tess_batch_flush(cmd);

   /* Drain queued imm_writes on the general compute stream before any non-imm
    * compute work or query reset acquires it, and rotate off if draining
    * sealed the stream on G18G/HAL300. */
   if (compute && ptr == &cmd->current_cs.cs && *ptr &&
       unlikely((*ptr)->imm_writes.size) &&
       (!cmd->state.imm_write_recording || cmd->state.query_reset_recording)) {
      hk_dispatch_imm_writes(cmd, *ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
      if (*ptr && (*ptr)->g18_dispatch_sealed)
         *ptr = NULL;
   }

   /* On G18G/HAL300, precompiled helper dispatches rotate off an occupied
    * compute stream. Give queued imm_writes their own empty stream before
    * publishing it as a source dependency so draining later emits in place
    * rather than appending a helper after later dependent streams. */
   if (compute && *ptr && cmd->state.imm_write_recording &&
       (*ptr)->stats.cmds > 0 &&
       agx_chip_native_or_g18g(hk_cmd_buffer_device(cmd)->dev.chip) &&
       !agx_chip_native_agx3(hk_cmd_buffer_device(cmd)->dev.chip)) {
      hk_cmd_buffer_end_compute_internal(cmd, ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }

   if ((*ptr) != NULL && compute && ptr == &cmd->current_cs.post_gfx &&
       (*ptr)->sync.heap_reset_only && !cmd->sync.heap_reset_recording &&
       !cmd->sync.pin_cs) {
      hk_sync_promote_heap_reset(cmd, *ptr);
   }

   if ((*ptr) == NULL) {
      /* Close any earlier post-graphics stream before creating a new render
       * stream (for example, a resumed pass that recorded a marker before its
       * first draw) so post-render writes such as query availability, geometry
       * heap resets, and later markers always sit after the new VDM stream. */
      if (!compute && cmd->current_cs.post_gfx) {
         hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }

      if (compute && unlikely(cmd->sync.lead_ts.handle)) {
         hk_sync_flush_lead_timestamp(cmd);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }

      if (unlikely(cmd->sync.stamp_copy_count) &&
          !(cmd->sync.kind_override & HK_SYNC_STAMP) &&
          (ptr == &cmd->current_cs.cs || ptr == &cmd->current_cs.gfx)) {
         hk_sync_flush_stamp_copies_as_carriers(cmd);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }

      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct hk_cs *cs = hk_cs_create(cmd, compute);
      if (!cs)
         return NULL;

      bool before_gfx = (ptr == &cmd->current_cs.pre_gfx);

      if (!compute) {
         const bool initialized = hk_cs_init_graphics(cmd, cs);
         if (!hk_graphics_cs_publishable(
                dev->dev.chip, initialized,
                cs->agx3_active_context_selector_valid)) {
            hk_cs_destroy(cs);
            return NULL;
         }
      }

      /* Insert into the command buffer. We usually append to the end of the
       * command buffer, except for pre-graphics streams which go right before
       * the graphics workload. (This implies a level of out-of-order processing
       * that's allowed by Vulkan and required for efficient
       * geometry/tessellation shaders.)
       */
      if (before_gfx && cmd->current_cs.gfx) {
         list_addtail(&cs->node, &cmd->current_cs.gfx->node);
      } else {
         list_addtail(&cs->node, &cmd->control_streams);
      }

      *ptr = cs;

      const bool rpack_head_cs_ok =
         compute && ptr == &cmd->current_cs.cs && !cmd->in_meta &&
         !cmd->current_cs.gfx && !cmd->current_cs.pre_gfx &&
         !cmd->current_cs.post_gfx && cmd->render_pack.head_open &&
         cmd->render_pack.head_epoch == cmd->sync.epoch &&
         !cmd->sync.xfer_depth && !cmd->sync.brl_transition_active &&
         !cmd->sync.kind_override;
      hk_sync_stream_created(cmd, cs, ptr, compute);
      if (rpack_head_cs_ok)
         cmd->render_pack.head_epoch = cmd->sync.epoch;
   } else if (ptr == &cmd->current_cs.cs &&
              unlikely(cmd->sync.stamp_copy_count) &&
              !(cmd->sync.kind_override & HK_SYNC_STAMP)) {
      /* Intervening compute/transfer work is being appended to an already-open
       * earlier stream while timestamp copies are pending; lock those copies
       * to a value-copy launch so closing the open stream later cannot make
       * them convert into post-work carriers. */
      cmd->sync.stamp_copy_must_copy = true;
   }

   assert(*ptr != NULL);
   if (compute && unlikely((*ptr)->query_reset_pending) &&
       !cmd->state.query_reset_recording)
      hk_flush_query_resets(cmd, *ptr);
   if (compute && cmd->state.as_build_recording)
      (*ptr)->as_build = true;
   /* Transfer entry points also reuse an open CDM stream, so note each use,
    * not just stream creation (hk_sync_note_xfer_write()). Update
    * xfer_img_bloom on every chip so TRANSFER image barriers never drop
    * matching M5/AGX3 CDM transfers. */
   if (compute && unlikely(cmd->sync.xfer_depth) && !cmd->sync.in_pass) {
      (*ptr)->sync.xfer_img_bloom |=
         cmd->sync.xfer_dst.img_bloom_known ? cmd->sync.xfer_dst.img_bloom
                                            : UINT64_MAX;
      if (hk_cmd_buffer_device(cmd)->dev.chip == AGX_CHIP_G17P ||
          hk_cmd_buffer_device(cmd)->dev.chip == AGX_CHIP_G16G ||
          hk_cmd_buffer_device(cmd)->dev.chip == AGX_CHIP_G15G ||
          hk_cmd_buffer_device(cmd)->dev.chip == AGX_CHIP_G15S)
         hk_sync_note_xfer_write(cmd, *ptr);
   }
   return *ptr;
}

static inline struct hk_cs *
hk_cmd_buffer_get_cs(struct hk_cmd_buffer *cmd, bool compute)
{
   if (!compute && likely(cmd->current_cs.gfx != NULL))
      return cmd->current_cs.gfx;
   struct hk_cs **ptr = compute ? &cmd->current_cs.cs : &cmd->current_cs.gfx;
   return hk_cmd_buffer_get_cs_general(cmd, ptr, compute);
}

void hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            size_t space);

static inline uint64_t
hk_cs_alloc_for_indirect(struct hk_cs *cs, size_t size_B)
{
   hk_ensure_cs_has_space(cs->cmd, cs, size_B);

   uint64_t addr = hk_cs_current_addr(cs);
   cs->current += size_B;
   return addr;
}

/* The cached direct draw (hk_agx3_direct_draw_fast) stands for the state the
 * draw that armed it published. Any other draw or bind that publishes or
 * consumes graphics state drops it; only a re-arm makes it valid again. */
static inline void
hk_agx3_direct_draw_fast_drop(struct hk_graphics_state *gfx)
{
   gfx->direct_draw_fast.valid = false;
}

static inline uint32_t
hk_ppp_record_cache_slot(const void *bytes, uint8_t length)
{
   const uint8_t *p = bytes;
   uint32_t h = 2166136261u ^ length;
   uint8_t i = 0;
   for (; i + 4u <= length; i += 4u) {
      uint32_t w;
      memcpy(&w, p + i, sizeof(w));
      h = (h ^ w) * 16777619u;
   }
   for (; i < length; ++i)
      h = (h ^ p[i]) * 16777619u;
   return (h ^ (h >> 16)) & (HK_PPP_RECORD_CACHE_SIZE - 1u);
}

static inline bool
hk_ppp_record_cache_lookup(const struct hk_cmd_buffer *cmd, const void *bytes,
                           uint8_t length, uint64_t *gpu_out)
{
   if (!cmd->used_ppp_record_cache || !length ||
       length > HK_PPP_RECORD_MAX_BYTES)
      return false;

   const struct hk_ppp_record_cache_entry *e =
      &cmd->ppp_record_cache[hk_ppp_record_cache_slot(bytes, length)];
   if (e->valid && e->length == length && memcmp(e->bytes, bytes, length) == 0) {
      *gpu_out = e->gpu_addr;
      return true;
   }
   return false;
}

static inline void
hk_ppp_record_cache_insert(struct hk_cmd_buffer *cmd, const void *bytes,
                           uint8_t length, uint64_t gpu_addr)
{
   if (!gpu_addr || !length || length > HK_PPP_RECORD_MAX_BYTES)
      return;

   struct hk_ppp_record_cache_entry *e =
      &cmd->ppp_record_cache[hk_ppp_record_cache_slot(bytes, length)];
   e->gpu_addr = gpu_addr;
   e->length = length;
   e->valid = 1;
   memcpy(e->bytes, bytes, length);
   cmd->used_ppp_record_cache = true;
}

static inline const struct agx_ppp_hal300_graphics_core *
hk_m5_ppp_pack_memo_lookup(const struct hk_cmd_buffer *cmd,
                           const struct agx_ppp_hal300_graphics_fields *fields)
{
   u_foreach_bit(i, cmd->m5_ppp_pack_memo_valid) {
      if (memcmp(&cmd->m5_ppp_pack_memo[i].fields, fields, sizeof(*fields)) == 0)
         return &cmd->m5_ppp_pack_memo[i].state;
   }
   return NULL;
}

static inline void
hk_m5_ppp_pack_memo_insert(struct hk_cmd_buffer *cmd,
                           const struct agx_ppp_hal300_graphics_fields *fields,
                           const struct agx_ppp_hal300_graphics_core *state)
{
   const unsigned slot =
      cmd->m5_ppp_pack_memo_next++ & (HK_M5_PPP_PACK_MEMO_SIZE - 1u);
   cmd->m5_ppp_pack_memo[slot].fields = *fields;
   cmd->m5_ppp_pack_memo[slot].state = *state;
   cmd->m5_ppp_pack_memo_valid |= BITFIELD_BIT(slot);
}

static inline void
hk_cs_invalidate_vdm_vertex_state(struct hk_cs *cs)
{
   if (cs) {
      cs->agx3_vdm_vs_emitted_valid = false;
      cs->agx2_vdm_vs_emitted_valid = false;
   }
}

/* Record an AGX3 VDM Vertex State Update on `cs`. Returns true when it
 * differs from the stream's latched update (caller must emit it) and false
 * when the stream already latched the exact same bytes. */
static inline bool
hk_cs_should_emit_agx3_vdm_vs(struct hk_cs *cs, const void *bytes,
                              uint8_t length)
{
   assert(length <= sizeof(cs->agx3_vdm_vs_emitted));
   if (cs->agx3_vdm_vs_emitted_valid &&
       cs->agx3_vdm_vs_emitted_len == length &&
       memcmp(cs->agx3_vdm_vs_emitted, bytes, length) == 0)
      return false;

   memcpy(cs->agx3_vdm_vs_emitted, bytes, length);
   cs->agx3_vdm_vs_emitted_len = length;
   cs->agx3_vdm_vs_emitted_valid = true;
   return true;
}

static inline bool
hk_cs_should_emit_agx2_vdm_vs(struct hk_cs *cs, const void *bytes,
                              size_t length)
{
   assert(length == sizeof(cs->agx2_vdm_vs_emitted));
   if (cs->agx2_vdm_vs_emitted_valid &&
       memcmp(cs->agx2_vdm_vs_emitted, bytes, length) == 0)
      return false;

   memcpy(cs->agx2_vdm_vs_emitted, bytes, length);
   cs->agx2_vdm_vs_emitted_valid = true;
   return true;
}

static void
hk_cmd_buffer_dirty_all(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   vk_dynamic_graphics_state_dirty_all(dyn);
   gfx->dirty = ~0;
   gfx->shaders_dirty = ~0;
   gfx->linked_dirty = ~0;
   hk_root_mark_dirty(&gfx->descriptors);
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   gfx->g17p_bind_tail_memo.viewport_valid = false;
   gfx->direct_draw_fast.valid = false;
   gfx->direct_draw_fast.unsupported_linked_vs = NULL;
   if (cmd->current_cs.gfx) {
      cmd->current_cs.gfx->g17p_bind_tail.valid = false;
      hk_cs_invalidate_vdm_vertex_state(cmd->current_cs.gfx);
   }
}

/* Mark graphics bind-point state as used on the first graphics command of a
 * recording, deferring hk_cmd_buffer_dirty_all() off compute-only recordings. */
static inline void
hk_cmd_mark_gfx_used(struct hk_cmd_buffer *cmd)
{
   if (likely(cmd->used_gfx))
      return;

   cmd->used_gfx = true;
   hk_cmd_buffer_dirty_all(cmd);
}

static inline struct hk_api_shader *
hk_bound_fs_obj(struct hk_graphics_state *gfx)
{
   if (gfx->mesh_fs)
      return gfx->mesh_fs;
   return gfx->fbl_fs ? gfx->fbl_fs : gfx->shaders[MESA_SHADER_FRAGMENT];
}

static inline struct hk_shader *
hk_bound_fs(struct hk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_shader *fs =
      hk_fs_variant(hk_bound_fs_obj(&cmd->state.gfx), dyn->ms.rasterization_samples);
   if (fs && fs->static_tests_variant && !fs->info.fs.has_input_attachments &&
       hk_fragment_main_tests_for_draw(
          dyn->ms.rasterization_samples, dyn->ms.alpha_to_coverage_enable,
          dyn->ds.depth.test_enable, dyn->ds.depth.write_enable,
          dyn->ds.depth.compare_op == VK_COMPARE_OP_ALWAYS,
          dyn->ds.depth.bounds_test.enable, dyn->ds.stencil.test_enable,
          hk_stencil_face_writes(&dyn->ds.stencil.front) ||
             hk_stencil_face_writes(&dyn->ds.stencil.back),
          dyn->ds.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
             dyn->ds.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS))
      return fs->static_tests_variant;
   return fs;
}

/* The root prefix a launch of s reads from: its trimmed size, or the whole
 * table when it was not trimmed. Every root uploaded for s holds at least
 * this much. */
static inline uint32_t
hk_shader_root_size(const struct hk_shader *s)
{
   const uint32_t full = sizeof(struct hk_root_descriptor_table);
   return s->root_descriptor_size ? MIN2(s->root_descriptor_size, full) : full;
}

static inline size_t
hk_gfx_root_descriptor_size(const struct hk_cmd_buffer *cmd)
{
   const size_t full = sizeof(struct hk_root_descriptor_table);
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TASK] ||
       gfx->shaders[MESA_SHADER_MESH] ||
       !gfx->shaders[MESA_SHADER_VERTEX])
      return full;

   const struct hk_shader *vs =
      &gfx->shaders[MESA_SHADER_VERTEX]->variants[HK_VS_VARIANT_HW];
   if (!vs->compiled)
      return full;

   struct hk_api_shader *fs_obj =
      gfx->mesh_fs ? gfx->mesh_fs
      : (gfx->fbl_fs ? gfx->fbl_fs : gfx->shaders[MESA_SHADER_FRAGMENT]);
   uint32_t fs_size = 0;
   if (fs_obj) {
      const struct hk_shader *fs = hk_fs_variant(
         fs_obj, cmd->vk.dynamic_graphics_state.ms.rasterization_samples);
      if (!fs || !fs->compiled)
         return full;
      fs_size = fs->root_descriptor_size;
   }

   return hk_gfx_root_size_from_stages(vs->root_descriptor_size, fs_obj != NULL,
                                       fs_size, full);
}

struct hk_query_access_range {
   uint32_t handle;
   uint64_t start_B;
   uint64_t end_B;
};

/* Record a bound query-pool byte range in ranges. Handle 0 (no kernel
 * timestamp binding) and empty ranges have nothing the kernel publishes and
 * record nothing; a range that cannot be recorded sets *untracked, which
 * fails closed (no DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS). */
static inline void
hk_query_ranges_note(struct util_dynarray *ranges, bool *untracked,
                     uint32_t handle, uint64_t start_B, uint64_t size_B)
{
   if (!handle || !size_B)
      return;

   if (size_B > UINT64_MAX - start_B) {
      *untracked = true;
      return;
   }

   if (!ranges->data)
      *ranges = UTIL_DYNARRAY_INIT;

   struct hk_query_access_range *slot =
      util_dynarray_grow_bytes(ranges, 1, sizeof(*slot));
   if (!slot) {
      *untracked = true;
      return;
   }

   *slot = (struct hk_query_access_range){
      .handle = handle,
      .start_B = start_B,
      .end_B = start_B + size_B,
   };
}

/* A query word this stream reads or writes. Only decides
 * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS; it does not set query_access, which
 * records copies and resets alone. Recording paths use the hk_cmd_ forms
 * below. */
static inline void
hk_cs_note_query_range(struct hk_cs *cs, uint32_t handle, uint64_t start_B,
                       uint64_t size_B)
{
   if (cs)
      hk_query_ranges_note(&cs->query_access_ranges,
                           &cs->query_access_untracked, handle, start_B,
                           size_B);
}

/* A query word written by a queued immediate write (imm_writes). Moves to
 * query_access_ranges when the writes are dispatched. */
static inline void
hk_cs_note_imm_write_query_range(struct hk_cs *cs, uint32_t handle,
                                 uint64_t start_B, uint64_t size_B)
{
   if (cs)
      hk_query_ranges_note(&cs->imm_write_query_ranges,
                           &cs->imm_write_query_untracked, handle, start_B,
                           size_B);
}

/* Words are recorded only where the kernel accepts
 * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS: elsewhere nothing reads them. */
static inline bool
hk_cmd_tracks_query_ranges(const struct hk_cmd_buffer *cmd)
{
   return hk_cmd_buffer_device(cmd)->dev.params.features &
          DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
}

static inline bool
hk_cs_has_query_access(const struct hk_cs *cs)
{
   return cs && (cs->query_access_ranges.size > 0 ||
                 cs->query_access_untracked ||
                 cs->imm_write_query_ranges.size > 0 ||
                 cs->imm_write_query_untracked);
}

static inline void
hk_cmd_note_query_range(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        uint32_t handle, uint64_t start_B, uint64_t size_B)
{
   if (hk_cmd_tracks_query_ranges(cmd))
      hk_cs_note_query_range(cs, handle, start_B, size_B);
}

static inline void
hk_cmd_note_imm_write_query_range(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  uint32_t handle, uint64_t start_B,
                                  uint64_t size_B)
{
   if (hk_cmd_tracks_query_ranges(cmd))
      hk_cs_note_imm_write_query_range(cs, handle, start_B, size_B);
}

void hk_cmd_buffer_merge_control_streams(struct hk_cmd_buffer *cmd);

static inline void
hk_cs_destroy(struct hk_cs *cs)
{
   hk_cs_invalidate_compute_pair(cs);
   util_dynarray_fini(&cs->compute_resources);
   util_dynarray_fini(&cs->render_resources);
   util_dynarray_fini(&cs->scissor);
   util_dynarray_fini(&cs->depth_bias);
   util_dynarray_fini(&cs->imm_writes);
   cs->imm_writes_need_flush = false;
   cs->imm_writes_ordered = false;
   util_dynarray_fini(&cs->imm_write_query_ranges);
   util_dynarray_fini(&cs->oq_stamps);
   util_dynarray_fini(&cs->query_access_ranges);
   util_dynarray_fini(&cs->pending_indirect);

   free(cs);
}

/* Multi-pass frames routinely record dozens to ~100 render/compute streams per
 * command pool before vkResetCommandPool(). Capping at 4 destroyed almost every
 * hk_cs and its 8 dynarrays on every reset only to reallocate and regrow them
 * next frame. The cache fills lazily to the pool's active stream count (typical
 * warm hk_cs is ~4 KiB struct + a few KiB of dynarrays; each dynarray is
 * capped at HK_CS_DYNARRAY_MAX_RETAIN and all entries are freed on trim,
 * release-resources reset, or pool destruction). */
#define HK_CMD_POOL_CS_CACHE_MAX 128u
#define HK_CS_DYNARRAY_MAX_RETAIN (64u * 1024u)

static inline void
hk_cs_recycle_dynarray(struct util_dynarray *buf)
{
   if (buf->capacity > HK_CS_DYNARRAY_MAX_RETAIN)
      util_dynarray_fini(buf);
   else
      util_dynarray_clear(buf);
}

static inline void
hk_cs_recycle(struct hk_cmd_pool *pool, struct hk_cs *cs)
{
   if (!pool || pool->num_free_cs >= HK_CMD_POOL_CS_CACHE_MAX) {
      hk_cs_destroy(cs);
      return;
   }

   hk_cs_invalidate_compute_pair(cs);
   hk_cs_recycle_dynarray(&cs->compute_resources);
   hk_cs_recycle_dynarray(&cs->render_resources);
   hk_cs_recycle_dynarray(&cs->imm_writes);
   cs->imm_writes_need_flush = false;
   cs->imm_writes_ordered = false;
   hk_cs_recycle_dynarray(&cs->imm_write_query_ranges);
   hk_cs_recycle_dynarray(&cs->oq_stamps);
   hk_cs_recycle_dynarray(&cs->query_access_ranges);
   hk_cs_recycle_dynarray(&cs->pending_indirect);
   hk_cs_recycle_dynarray(&cs->scissor);
   hk_cs_recycle_dynarray(&cs->depth_bias);
   list_add(&cs->node, &pool->free_cs);
   pool->num_free_cs++;
}

static inline void
hk_cs_recycle_for_cmd(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_cmd_pool *pool =
      cmd && cmd->vk.pool ? hk_cmd_buffer_pool(cmd) : NULL;
   hk_cs_recycle(pool, cs);
}

void hk_reset_cmd_buffer_quiesced(struct hk_cmd_buffer *cmd,
                                  VkCommandBufferResetFlags flags,
                                  bool already_reaped);
bool hk_cmd_buffer_publish_cached_uploads(struct hk_cmd_buffer *cmd);

bool hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_resolve_pending_oq_available(struct hk_cmd_buffer *cmd);
void hk_resolve_deferred_oq_available(struct hk_cmd_buffer *cmd);

bool hk_g17p_smooth_varyings_supported(
   struct hk_cmd_buffer *cmd, const struct hk_linked_shader *linked);

void *hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd,
                                       void *current);

/* Ends a compute stream holding launches with a flush that has memory scope
 * while hk_cmd_alias_scope() asks for it; otherwise its last record is a
 * patch site (hk_cdm_note_alias_site()). */
void hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* Record a non-native pipeline barrier against the open compute stream.
 * Returns true when the caller must end the open compute stream (non-AGX2
 * command streams such as G18G/HAL300, fullcdmbarrier, or an open graphics
 * batch). */
bool hk_cdm_record_pipeline_barrier(struct hk_cmd_buffer *cmd,
                                    const VkDependencyInfo *dep);

static void
hk_cmd_buffer_end_compute_internal(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **ptr)
{
   if (*ptr) {
      struct hk_cs *cs = *ptr;
      if (unlikely(cs->robust_index_pending.count)) {
         hk_flush_robust_index_pending(cmd, cs);
         if (*ptr != cs) {
            /* The launch opened a stream after this one, which ended this
             * one. End the one that took its place. */
            hk_cmd_buffer_end_compute_internal(cmd, ptr);
            return;
         }
      }
      if (unlikely(cs->g17p_mesh_skip_pending.count)) {
         hk_flush_g17p_mesh_skip_pending(cmd, cs);
         if (*ptr != cs) {
            hk_cmd_buffer_end_compute_internal(cmd, ptr);
            return;
         }
      }
      if (unlikely(cs->pending_indirect.size))
         hk_flush_pending_indirect(cmd, cs);
      if (unlikely(cs->query_reset_pending))
         hk_flush_query_resets(cmd, cs);

      /* This control stream may write immediates as it ends. Queue the writes
       * now that we're done emitting everything else. Occlusion availability
       * alone may instead wait for the end of the command buffer, which
       * keeps the (still empty) stream in the list.
       */
      if (cs->imm_writes.size) {
         if (hk_defer_oq_available(cmd, cs)) {
            *ptr = NULL;
            return;
         }
         hk_dispatch_imm_writes(cmd, cs);
      }

      hk_cdm_end_stream_flush(cmd, cs);

      /* A transformed draw may reserve a pre-graphics stream and then prove
       * that it has no vertices to process. Do not leave an empty CDM job in
       * the submission list. A stream that only carries a timestamp stays:
       * that is the one job the stamp can ride on. */
      if (cs->stats.cmds == 0 && cs->stats.flushes == 0 &&
          !cs->timestamp.end.handle && !cs->timestamp.start.handle) {
         hk_sync_forget_stream(cmd, cs);
         list_del(&cs->node);
         hk_cs_recycle_for_cmd(cmd, cs);
      }
   }

   *ptr = NULL;
}

static inline void
hk_flush_oq_pending(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *render = cmd->state.oq_pending_render;
   if (!render)
      return;

   cmd->state.oq_pending_render = NULL;
   const uint8_t count = render->oq_pending_count;
   render->oq_pending_count = 0;
   if (!count)
      return;

   const uint8_t saved_kind = cmd->sync.kind_override;
   const bool saved_oq_single = cmd->sync.oq_single_render_post_gfx;
   const bool saved_heap_rec = cmd->sync.heap_reset_recording;
   cmd->sync.kind_override = HK_SYNC_STAMP;
   cmd->sync.oq_single_render_post_gfx = true;
   cmd->sync.heap_reset_recording = false;
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.post_gfx, true);
   cmd->sync.heap_reset_recording = saved_heap_rec;
   cmd->sync.oq_single_render_post_gfx = saved_oq_single;
   cmd->sync.kind_override = saved_kind;
   if (!cs || vk_command_buffer_has_error(&cmd->vk))
      return;

   if (!cs->imm_writes.data)
      cs->imm_writes = UTIL_DYNARRAY_INIT;
   if (!cs->oq_stamps.data)
      cs->oq_stamps = UTIL_DYNARRAY_INIT;

   for (unsigned i = 0; i < count; ++i) {
      const struct hk_oq_pending *p = &render->oq_pending[i];
      const struct libagx_imm_write imm = {
         .address = p->avail_addr,
         .value = 1,
      };
      util_dynarray_append(&cs->imm_writes, imm);
      cs->imm_writes_need_flush = true;
      hk_cmd_note_imm_write_query_range(cmd, cs, p->handle, p->offset_B,
                                        p->avail_size);
      const struct hk_oq_stamp stamp = {
         .handle = p->handle,
         .offset_B = p->offset_B,
         .render_seq = render->sync.seq,
      };
      util_dynarray_append(&cs->oq_stamps, stamp);
   }

   if (cmd->current_cs.gfx != render)
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
}

static inline uint32_t
hk_compute_attachment_limit(const struct hk_device *dev)
{
   if (!agx_chip_native_or_g18g(dev->dev.chip) ||
       !dev->dev.params.max_attachments)
      return 0;

   return MIN2(dev->dev.params.max_attachments,
               HK_DRM_MAX_FRAGMENT_ATTACHMENTS);
}

void hk_cmd_reserve_compute_attachments(struct hk_cmd_buffer *cmd,
                                        const struct drm_asahi_attachment *spans,
                                        uint32_t count);

static inline void
hk_cmd_reserve_compute_attachment(struct hk_cmd_buffer *cmd,
                                  uint64_t pointer, uint64_t size)
{
   const struct drm_asahi_attachment span = {
      .pointer = pointer,
      .size = size,
   };
   hk_cmd_reserve_compute_attachments(cmd, &span, 1);
}

static void
hk_cmd_buffer_end_compute(struct hk_cmd_buffer *cmd)
{
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
}

/* Keep user compute dispatches off query-access CDM streams so user compute
 * retains DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS. */
static inline void
hk_cmd_split_query_access_cs(struct hk_cmd_buffer *cmd)
{
   if (!cmd->in_meta && !cmd->sync.pin_cs &&
       hk_cmd_tracks_query_ranges(cmd) &&
       hk_cs_has_query_access(cmd->current_cs.cs))
      hk_cmd_buffer_end_compute(cmd);
}

/* Close an active query-free user compute stream before recording a bound
 * query reset, copy, or AS-property write so the preceding user compute
 * retains DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS while back-to-back query meta
 * commands stay coalesced in one stream. */
static inline void
hk_cmd_split_compute_before_query_access(struct hk_cmd_buffer *cmd,
                                         uint32_t pool_handle)
{
   if (pool_handle && !cmd->sync.pin_cs && cmd->current_cs.cs &&
       cmd->current_cs.cs->stats.calls > 0 &&
       !hk_cs_has_query_access(cmd->current_cs.cs) &&
       hk_cmd_tracks_query_ranges(cmd))
      hk_cmd_buffer_end_compute(cmd);
}

/* The stream for an M5 launch that does or does not drive the intersector
 * and runs workgroups of `threads`, given the open stream `cs` at *ptr. When
 * the launch would take that stream's command out of its SCS window
 * (hk_m5_rt_window_holds()), the stream ends as every compute stream does
 * and the launch opens the next one. That one waits on the ended stream:
 * what the launch recorded before the split, such as its conditional
 * rendering grid, stays there, and the kernel may otherwise run the two
 * commands at once (DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL). */
static inline struct hk_cs *
hk_cmd_buffer_m5_window_cs(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                           struct hk_cs *cs, bool drives_intersector,
                           uint32_t threads)
{
   const uint32_t window =
      hk_m5_rt_window_threads(&hk_cmd_buffer_device(cmd)->m5_rt);
   if (hk_m5_rt_window_holds(window, cs->m5_native_rq || drives_intersector,
                             MAX2(cs->m5_max_workgroup_threads, threads)))
      return cs;

   hk_cmd_buffer_end_compute_internal(cmd, ptr);
   struct hk_cs *next = hk_cmd_buffer_get_cs_general(cmd, ptr, true);
   if (next) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {0};
      dep[hk_sync_sq(cs)].cut = cs;
      hk_sync_apply_dep(cmd, next, dep);
   }
   return next;
}

/* Return true when the VDM was replaced/removed, false when it needs normal
 * graphics finalization (for example, a native background clear). */
bool hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd);

/* Return whether a physical render was finalized (empty renders can vanish). */
static bool
hk_cmd_buffer_end_graphics(struct hk_cmd_buffer *cmd)
{
   hk_tess_batch_flush(cmd);
   if (cmd->current_cs.pre_gfx &&
       unlikely(cmd->current_cs.pre_gfx->robust_index_pending.count))
      hk_flush_robust_index_pending(cmd, cmd->current_cs.pre_gfx);
   if (cmd->current_cs.pre_gfx &&
       unlikely(cmd->current_cs.pre_gfx->g17p_mesh_skip_pending.count))
      hk_flush_g17p_mesh_skip_pending(cmd, cmd->current_cs.pre_gfx);

   struct hk_cs *cs = cmd->current_cs.gfx;

   if (cs && cs->stats.cmds == 0 && hk_optimize_empty_vdm(cmd))
      cs = NULL;

   if (cs) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool full_usc_state = agx_chip_native_agx3(dev->dev.chip);
      /* Scissor and depth bias arrays are staged to dynamic arrays on the
       * CPU. When we end the control stream, they're done growing and are
       * ready for upload. G17P's ISP consumes these as full bit-40-set GART
       * addresses, matching native's USC-window allocations; a main-heap
       * address has bit 39 set and incorrectly selects the upper root.
       */
      if (!cs->uploaded_scissor ||
          cs->uploaded_scissor_size != cs->scissor.size) {
         cs->uploaded_scissor =
            full_usc_state
               ? hk_pool_usc_upload(cmd, cs->scissor.data, cs->scissor.size, 64)
               : hk_pool_upload(cmd, cs->scissor.data, cs->scissor.size, 64);
         cs->uploaded_scissor_size = cs->scissor.size;
      }

      if (!cs->uploaded_zbias ||
          cs->uploaded_zbias_size != cs->depth_bias.size) {
         cs->uploaded_zbias =
            full_usc_state
               ? hk_pool_usc_upload(cmd, cs->depth_bias.data,
                                    cs->depth_bias.size, 64)
               : hk_pool_upload(cmd, cs->depth_bias.data,
                                cs->depth_bias.size, 64);
         cs->uploaded_zbias_size = cs->depth_bias.size;
      }

      /* TODO: maybe free scissor/depth_bias now? */
      cs->current = hk_cmd_buffer_emit_vdm_terminate(cmd, cs->current);
   }

   cmd->current_cs.gfx = NULL;
   if (cmd->used_gfx) {
      hk_agx3_direct_draw_fast_drop(&cmd->state.gfx);
      cmd->state.gfx.render.kept_local_read_barrier = false;
   }

   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.pre_gfx);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   assert(cmd->current_cs.pre_gfx == NULL);
   assert(cmd->current_cs.post_gfx == NULL);

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   cmd->uses_heap = false;
   cmd->heap_slot_assigned = false;
   cmd->heap_slot = 0;
   return cs != NULL;
}

static inline uint64_t
hk_pipeline_stat_addr(struct hk_cmd_buffer *cmd,
                      VkQueryPipelineStatisticFlagBits stat)
{
   struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
   VkQueryPipelineStatisticFlags flags = root->draw.pipeline_stats_flags;

   if (flags & stat) {
      assert(!cmd->in_meta && "queries paused for meta");
      assert(util_bitcount(stat) == 1 && "by construction");

      uint32_t index;
      UNUSED const bool present =
         hk_pipeline_statistics_report_index(flags, stat, &index);
      assert(present && "enabled statistic has a compact report index");

      return root->draw.pipeline_stats + (sizeof(uint64_t) * index);
   } else {
      /* Query disabled */
      return AGX_SCRATCH_PAGE_ADDRESS;
   }
}

static inline bool
hk_stat_enabled(uint64_t addr)
{
   return addr != AGX_SCRATCH_PAGE_ADDRESS;
}

/* A shader part stored in the disk cache (hk_cmd_draw.c) is its
 * agx_shader_info followed by the binary. The cache does not authenticate
 * what it returns, so a record whose info does not fit its binary or binding
 * array (agx_shader_part_info_valid()) yields NULL: a miss, and the part is
 * rebuilt. The part and its binary are owned by mem_ctx and malloc. */
struct agx_shader_part *hk_part_from_blob(const uint8_t *data, size_t size,
                                          void *mem_ctx);

/* AGX3 render pass continuation (hk_cmd_draw.c): a pipeline barrier recorded
 * while an ended instance is still continuable decides whether the next one
 * may continue in its stream. */
void hk_m5_pass_merge_barrier(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info);

/* Submit-time render packing (hk_render_pack.h, hk_cmd_draw.c): a pipeline
 * barrier beside the command buffer's first or last render pass instance
 * (and its end), and the edges of a command buffer whose recording ends. */
void hk_render_pack_note_barrier(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info);
void hk_render_pack_barrier_done(struct hk_cmd_buffer *cmd);
void hk_render_pack_end_cmd(struct hk_cmd_buffer *cmd);
bool hk_try_fold_msaa_resolve(struct hk_cmd_buffer *cmd,
                              const VkResolveImageInfo2 *info);

/* An ordered continuation (hk_cs::m5_ordered) ends at a command that may
 * break its memory equivalence (reason names the command). */
void hk_m5_pass_merge_end_ordered(struct hk_cmd_buffer *cmd,
                                  const char *reason);

/* Graphics descriptor updates while an ordered continuation is open, and
 * bookkeeping of the images graphics push descriptors reference. */
void hk_m5_pass_merge_note_push(struct hk_cmd_buffer *cmd,
                                struct hk_image_view *iview);
static inline void
hk_m5_pass_merge_note_set_bind(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   if (unlikely(cs && cs->m5_ordered && !cs->m5_layout_proof))
      cmd->state.m5_ordered_split = true;
}

/* The vertex stage program of record draw_id > 0 of a multi-draw
 * (hk_cmd_buffer.c): only the draw parameters and draw index may differ from
 * the program the previous record of the same multi-draw published. */
uint64_t hk_m5_multi_draw_vertex_program(struct hk_cmd_buffer *cmd,
                                         struct hk_shader *s,
                                         struct hk_linked_shader *linked);

struct hk_agx3_multi_draw_ioto_reloc {
   uint64_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t short_mask;
   bool is_draw_id;
};

/* Pre-patched vertex-stage Ioto template for a multi-draw indirect loop.
 * Static uniform ranges are patched into `bytes` once; each record only
 * reserves arena space, copies `bytes`, and patches `dyn_relocs`. */
struct hk_agx3_multi_draw_ioto_tpl {
   uint8_t bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
   uint16_t length;
   bool cached_cmd_mem;
   uint8_t dyn_reloc_count;
   uint32_t draw_params_mask;
   uint32_t draw_id_mask;
   struct hk_agx3_multi_draw_ioto_reloc dyn_relocs[HK_G17P_PATCH_MAX_RELOCS];
};

bool hk_agx3_multi_draw_ioto_prepare(struct hk_cmd_buffer *cmd,
                                     struct hk_shader *s,
                                     struct hk_linked_shader *linked,
                                     bool uses_base_param, bool uses_draw_id,
                                     struct hk_agx3_multi_draw_ioto_tpl *tpl);

void hk_agx3_multi_draw_ioto_finish(struct hk_cmd_buffer *cmd,
                                    const struct hk_agx3_multi_draw_ioto_tpl *tpl,
                                    uint64_t pipeline_program,
                                    uint64_t draw_params, uint64_t draw_id_ptr);

void hk_agx3_arm_direct_draw_fast(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 uint16_t draw_id, struct agx_draw draw,
                                 bool needs_idx_robust, bool geom, bool tess,
                                 bool adj);

bool hk_agx3_push_bypass_ioto_prepare(struct hk_cmd_buffer *cmd,
                                      struct hk_shader *s,
                                      struct hk_linked_shader *linked,
                                      struct hk_agx3_direct_draw_fast *fast);

void hk_agx3_fast_sync_vs_template(struct hk_cmd_buffer *cmd,
                                   struct hk_agx3_direct_draw_fast *fast);

bool hk_agx3_fast_desc_rebind_programs(struct hk_cmd_buffer *cmd,
                                       struct hk_agx3_direct_draw_fast *fast,
                                       bool vb_base_changed,
                                       bool vb_clamp_changed,
                                       uint64_t current_fs_program,
                                       uint64_t *vs_prog_out,
                                       uint64_t *fs_prog_out,
                                       bool *uploaded_root_out);

bool hk_agx3_try_fast_direct_draw_indexed(struct hk_cmd_buffer *cmd,
                                          uint32_t indexCount,
                                          uint32_t instanceCount,
                                          uint32_t firstIndex,
                                          int32_t vertexOffset,
                                          uint32_t firstInstance);

bool hk_agx3_try_fast_direct_dispatch(struct hk_cmd_buffer *cmd,
                                      uint32_t baseGroupX, uint32_t baseGroupY,
                                      uint32_t baseGroupZ, uint32_t groupCountX,
                                      uint32_t groupCountY,
                                      uint32_t groupCountZ);

struct libagx_indirect_ioto_reloc;

/* Prepare a GPU-patchable Ioto vertex-program template and its varying
 * relocations (draw parameters / draw ID) for a multi-draw indirect VDM
 * builder. Returns false when the active vertex launch cannot be patched
 * cleanly across [0, max_draw_count). */
bool hk_agx3_indirect_ioto_prepare(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, uint64_t in_va, uint32_t stride_B,
   uint32_t param_offset_B, uint64_t draw_ids_va, uint32_t max_draw_count,
   uint64_t *ioto_template_gpu, uint32_t *ioto_copy_dwords,
   uint32_t *ioto_stride_B, struct libagx_indirect_ioto_reloc *relocs,
   uint32_t *reloc_count);

/* Dispatch a 1-thread PREGFX compute kernel to materialize a hoisted AGX3
 * vertex preamble from root_ptr into out_ptr before the render pass runs. */
bool hk_dispatch_preamble_cs(struct hk_cmd_buffer *cmd,
                             struct hk_shader *preamble_cs, uint64_t root_ptr,
                             uint64_t out_ptr);

void hk_cmd_buffer_begin_graphics(struct hk_cmd_buffer *cmd,
                                  const VkCommandBufferBeginInfo *pBeginInfo);
void hk_cmd_buffer_begin_compute(struct hk_cmd_buffer *cmd,
                                 const VkCommandBufferBeginInfo *pBeginInfo);

void hk_cmd_invalidate_graphics_state(struct hk_cmd_buffer *cmd);
void hk_cmd_invalidate_compute_state(struct hk_cmd_buffer *cmd);
/* Non-static for unit tests (hk_cpu_upload_bench). */
void hk_xfer_check_draw_slow(struct hk_cmd_buffer *cmd, uint64_t extra_lo,
                             uint64_t extra_hi);

void hk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                         const mesa_shader_stage *stages,
                         struct vk_shader **const shaders);

void hk_cmd_bind_graphics_shader(struct hk_cmd_buffer *cmd,
                                 const mesa_shader_stage stage,
                                 struct hk_api_shader *shader);

void hk_cmd_bind_compute_shader(struct hk_cmd_buffer *cmd,
                                struct hk_api_shader *shader);

void hk_cmd_bind_vertex_buffer(struct hk_cmd_buffer *cmd, uint32_t vb_idx,
                               struct hk_addr_range addr_range);

static inline struct hk_descriptor_state *
hk_get_descriptors_state(struct hk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      hk_cmd_mark_gfx_used(cmd);
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      cmd->used_cs = true;
      return &cmd->state.cs.descriptors;
   case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR:
      cmd->used_rt = true;
      return &cmd->rt.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void hk_cmd_buffer_flush_push_descriptors(struct hk_cmd_buffer *cmd,
                                          struct hk_descriptor_state *desc);
void hk_flush_oq_merges(struct hk_cmd_buffer *cmd);
void hk_release_oq_segments(struct hk_cmd_buffer *cmd);

void hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

void hk_cmd_upload_draw_params(struct hk_cmd_buffer *cmd, uint32_t first,
                               uint32_t first_instance);
void hk_cmd_upload_draw_id(struct hk_cmd_buffer *cmd, uint32_t draw_id);
uint64_t hk_cmd_upload_constants(struct hk_cmd_buffer *cmd,
                                 const struct hk_shader *shader,
                                 mesa_shader_stage stage);
uint64_t hk_cmd_upload_group_count(struct hk_cmd_buffer *cmd,
                                   VkDispatchIndirectCommand group_count);
void hk_cmd_print_upload_stats(struct hk_cmd_buffer *cmd);

uint64_t hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);
uint64_t hk_cmd_buffer_upload_compute_root(struct hk_cmd_buffer *cmd,
                                           const struct hk_shader *s);

void hk_reserve_scratch_slow(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_shader *s);

static inline void
hk_reserve_scratch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                   struct hk_shader *s)
{
   /* Not scratch but this is the most convenient place for this... */
   cs->uses_sampler_heap |= s->b.info.uses_sampler_heap;
   if (s->info.stage == MESA_SHADER_FRAGMENT &&
       (s->b.info.uses_txf || s->b.info.uses_sampler_heap ||
        s->b.info.texture_state_count || s->b.info.sampler_state_count ||
        s->info.fs.has_input_attachments || s->info.fs.writes_memory ||
        s->info.writes_external_memory))
      cs->fs_reads_images = true;

   /* G17P and M5 publish a shader's spill frame as thread-private storage in their
    * SPECTPR. There is no helper-program stack, and the kernel rejects a
    * command that names one. */
   if ((s->b.info.scratch_size == 0 && s->b.info.preamble_scratch_size == 0) ||
       agx_chip_native_or_m5(hk_cmd_buffer_device(cmd)->dev.chip))
      return;

   hk_reserve_scratch_slow(cmd, cs, s);
}

/* Whether image barriers of the command buffer order only the vertex work
 * that reads images (hk_sync.h, HK_SYNC_GFX_IMG). */
static inline bool
hk_sync_image_class(const struct hk_cmd_buffer *cmd)
{
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   return agx_chip_native_or_m5(chip);
}

/* AGX2 returns its shader-base-relative USC offset.  G17P returns the absolute
 * 48-bit Ioto program VA consumed by HAL200 VDM state. */
struct agx3_ioto_uniform_range;

bool hk_m5_compute_uniform_dma_ranges(
   struct hk_cmd_buffer *cmd, const struct hk_shader *s, uint64_t root_ptr,
   struct agx3_ioto_uniform_range *ranges, size_t capacity, size_t *count);

int8_t hk_g17p_dma_set_index(const struct hk_shader *s);
uint64_t hk_g17p_dma_set_base(const struct hk_cmd_buffer *cmd,
                              const struct hk_shader *s);

static inline uint64_t
hk_g17p_dma_set_base_from_index(const struct hk_cmd_buffer *cmd, int8_t set_idx)
{
   if (set_idx < 0)
      return 0;

   const uint64_t base = cmd->state.gfx.descriptors.root.sets[set_idx];
   return base ? base : AGX_ZERO_PAGE_ADDRESS;
}

struct agx3_ioto_uniform_range;
bool hk_g17p_dma_ranges(const struct hk_descriptor_state *desc,
                        const struct hk_shader *s, uint64_t root_ptr,
                        struct agx3_ioto_uniform_range *ranges,
                        size_t max_ranges, size_t *count_io,
                        uint8_t *sources);
bool hk_g17p_graphics_uniform_ranges(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   const struct hk_linked_shader *linked, uint64_t root_ptr,
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES],
   size_t *range_count, uint8_t *sources);

uint64_t hk_upload_native_mesh_program(struct hk_cmd_buffer *cmd,
                                      struct hk_shader *s,
                                      struct hk_linked_shader *linked, bool object,
                                      bool task);
uint64_t hk_upload_usc_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                             struct hk_linked_shader *linked);

struct hk_agx2_vs_usc_template {
   uint8_t *buf;
   size_t size;
   size_t draw_params_off;
   size_t draw_id_off;
   unsigned vbo_count;
   bool has_draw_params;
   bool has_draw_id;
};

bool hk_agx2_build_vs_usc_template(struct hk_cmd_buffer *cmd,
                                   struct hk_shader *s,
                                   struct hk_linked_shader *linked,
                                   bool uses_base_param, bool uses_draw_id,
                                   uint8_t *stack_buf, size_t stack_buf_size,
                                   struct hk_agx2_vs_usc_template *out);
uint64_t hk_agx3_try_push_only_vs_program(struct hk_cmd_buffer *cmd,
                                          struct hk_shader *s,
                                          struct hk_linked_shader *linked);
uint64_t hk_agx3_try_blend_const_only_fs_program(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, const struct hk_shader *hw_vs);

void hk_usc_upload_spilled_rt_descs(struct agx_usc_builder *b,
                                    struct hk_cmd_buffer *cmd);

void hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs);

/* Initializes compression metadata during a layout transition
 * (brl_sync_transition_begin()):
 *  - compressed storage images moved out of UNDEFINED on chips where storage
 *    PBEs cannot merge partial writes over stale metadata, and
 *  - compressed images moved out of ZERO_INITIALIZED_EXT on chips where zeroed
 *    metadata does not decode as zero (initializing compressed levels to solid
 *    zero).
 * brl_discard_init_prepare() returns whether the dependency has such an image
 * and takes its first scope; call it before the dependency's hk_sync_barrier(),
 * and brl_discard_init_record() with the returned second scope after it.
 * ax03_src joins the first scope of an AX03 acquire, whose own source stages
 * an ownership transfer ignores: an event wait passes its first scope there
 * when no poll orders the transition after it. */
bool brl_discard_init_prepare(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info, uint8_t ax03_src,
                              uint8_t *dst_kinds);
void brl_discard_init_record(struct hk_cmd_buffer *cmd,
                             const VkDependencyInfo *info, uint8_t dst_kinds);

/* As hk_cdm_cache_flush(), for a flush an application dependency asks for.
 * With `memory`, the flush also has memory scope on G17P and M5: needed for
 * host availability, and for device dependencies once the same memory may be
 * reached through more than one virtual address (hk_cdm_alias_scope()). A
 * trailing strong flush without memory scope is upgraded in place. The caller
 * ensures space for one barrier record. */
void hk_cdm_visibility_flush(struct hk_device *dev, struct hk_cs *cs,
                             bool memory);

/* The AGX3 strong flush record hk_cdm_visibility_flush(dev, cs, memory)
 * appends, for a stream the driver builds outside a command buffer. False
 * where the chip has no grounded encoding. */
bool hk_cdm_pack_visibility_flush(const struct hk_device *dev, bool memory,
                                  uint8_t packed[AGX3_CDM_BARRIER_SIZE]);

/* Whether hk_cdm_visibility_flush(dev, cs, memory) would record anything. */
bool hk_cdm_visibility_flush_needed(const struct hk_device *dev,
                                    const struct hk_cs *cs, bool memory);

void hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                                 struct agx_cdm_launch_word_0_packed launch,
                                 uint32_t usc, struct agx_grid grid,
                                 struct agx_workgroup local_size,
                                 bool allow_defer);

void hk_dispatch_with_usc(struct hk_device *dev, struct hk_cs *cs,
                          struct agx_shader_info *info, uint32_t usc,
                          struct agx_grid grid,
                          struct agx_workgroup local_size);

void hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s, struct agx_grid grid,
                            struct agx_workgroup local_size);

void hk_dispatch_g17p_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_shader *s, struct agx_grid grid,
                             struct agx_workgroup local_size);
void hk_dispatch_g17g_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_shader *s, struct agx_grid grid,
                             struct agx_workgroup local_size);

bool hk_gen1_upload_fragment_query_state(struct hk_cmd_buffer *cmd, bool vertex_stage,
   struct agx3_ioto_uniform_range *range);
bool hk_gen1_upload_rq_uniforms(struct hk_cmd_buffer *cmd, uint32_t *context,
                                unsigned context_words, bool profile,
                                struct agx3_ioto_uniform_range *range);

void hk_g17p_prewarm_linked_compute_shader(struct hk_device *dev,
                                            struct hk_shader *s,
                                            struct hk_linked_shader *linked);
void hk_g17p_linked_compute_cache_finish(struct hk_linked_shader *linked);
void hk_g17p_linked_graphics_cache_finish(struct hk_device *dev,
                                          struct hk_linked_shader *linked);

/*
 * Saved application state around a driver-internal meta operation.  The
 * acceleration-structure builder needs this as much as a blit does: the
 * common build shaders bind their own compute pipeline and push constants,
 * so a build recorded between two application dispatches would otherwise
 * silently clobber them.
 */
struct hk_meta_save {
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
   struct vk_dynamic_graphics_state dynamic;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];
   struct hk_addr_range vb0;
   struct hk_descriptor_set *desc0;
   uint32_t desc0_update_seq;
   /* Nested meta must retain the outer query/conditional-rendering scope. */
   bool in_meta;
   bool has_push_desc0;
   bool push_active0;
   /* Set 0 bound from a descriptor buffer */
   bool buffer_active0;
   uint64_t buffer_set0;
   uint32_t buffer_set_size0;
   enum agx_visibility_mode occlusion;
   /* Where in hk_cmd_buffer::meta_push_saves the saved push set 0 starts */
   uint32_t push_desc0_offset;
   VkQueryPipelineStatisticFlags pipeline_stats_flags;
   uint8_t push[HK_MAX_PUSH_SIZE];
   /* The runtime's record of stages bound from a pipeline. */
   VkShaderStageFlags pipeline_shader_stages;
};

void hk_meta_begin(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
                   VkPipelineBindPoint bind_point);
void hk_meta_end(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
                 VkPipelineBindPoint bind_point);

void hk_cmd_dispatch_rays(struct hk_cmd_buffer *cmd,
                          struct hk_api_shader *shader, uint64_t record_addr,
                          uint64_t group_count_addr, struct agx_grid grid);

void hk_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer,
                               uint32_t invocations_x, uint32_t invocations_y,
                               uint32_t invocations_z);

/* Driver-owned, resident indirect arguments addressed through their primary
 * GPU VA. Sparse application buffers must use the public entrypoint. */
void hk_cmd_dispatch_indirect_addr(VkCommandBuffer command_buffer,
                                   VkDeviceAddress address);

/* Whether a compute launch on this device can take the scratch frame its
 * shader's register spills need. hk_dispatch_g17g_native() carries G18G
 * scratch through g18_compute_resources only when the kernel advertises
 * DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, while hk_dispatch_m5_native()
 * takes it only with the kernel's compute resources (and refuses scratch
 * by this same rule). The compiler only spills to an occupancy cap
 * (optional_spills) where this holds. */
static inline bool
hk_compute_launch_takes_scratch(const struct agx_device *dev)
{
   if (agx_chip_g17_m5(dev->chip))
      return dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   if (dev->chip == AGX_CHIP_G18G)
      return agx_g18_compute_resources(dev);
   return true;
}

static inline void
hk_dispatch_with_local_size(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s, struct agx_grid grid,
                            struct agx_workgroup local_size)
{
   if (agx_is_shader_empty(&s->b))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (dev->dev.chip == AGX_CHIP_G18G) {
      hk_dispatch_g17g_native(cmd, cs, s, grid, local_size);
      return;
   }
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   if (m5 || agx_chip_native_agx3(dev->dev.chip)) {
      if (m5) {
         hk_dispatch_m5_native(cmd, cs, s, grid, local_size);
      } else {
         hk_reserve_scratch(cmd, cs, s);
         hk_dispatch_g17p_native(cmd, cs, s, grid, local_size);
      }
      /* Software graphics stages communicate through memory: VS outputs,
       * geometry counts and XFB bases are consumed by the next dispatch.
       * The application cannot supply barriers between these internal
       * stages. Preserve the AGX2 flush-after-launch contract, including
       * indirect launches, by strengthening the native ordering barrier.
       * Every M5 part needs this as G17P does. On M5 the flush has memory
       * scope (hk_cdm_cache_flush(): 0x6000157c, where G17P writes the plain
       * 0x60001560); without it, tessellated draws of the render CTS fail
       * on the M5 Ultra (G17D). */
      if (s->info.stage != MESA_SHADER_COMPUTE) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_cache_flush(dev, cs);
      }
      return;
   }

   uint64_t uploaded = hk_upload_usc_words(cmd, s, s->only_linked);
   if (uploaded > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint32_t usc = uploaded;

   if (s->info.reads_images || s->b.info.texture_state_count != 0 ||
       s->b.info.sampler_state_count != 0 || s->b.info.uses_sampler_heap ||
       s->b.info.uses_txf || s->info.stage != MESA_SHADER_COMPUTE ||
       cmd->in_meta) {
      cmd->state.cs.cdm_barrier_full_needed = true;
      cmd->state.cs.cdm_stream_has_images = true;
   }

   hk_reserve_scratch(cmd, cs, s);
   hk_dispatch_with_usc(dev, cs, &s->b.info, usc, grid, local_size);
}

void hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                         enum agx_barrier barrier, enum libagx_program idx,
                         void *data, size_t data_size);
void hk_dispatch_precomp_m5(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                            enum agx_barrier barrier, enum libagx_program idx,
                            const void *data, size_t data_size);
bool hk_g18_emit_indirect_launch(
   struct hk_cmd_buffer *cmd, struct hk_cs **target,
   const struct agx3_compute_program *launch, struct agx_grid grid,
   struct agx_workgroup local_size,
   const struct drm_asahi_g18_compute_resources *target_res);
void hk_dispatch_precomp_g17p(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                              enum agx_barrier barrier,
                              enum libagx_program idx, const void *data,
                              size_t data_size);

/* Turn a three/four/five-word indirect argument record into an execution-time
 * conditional record. `barrier` selects the ordered compute stream which must
 * precede its consumer. */
uint64_t hk_apply_conditional_rendering(struct hk_cmd_buffer *cmd,
                                        uint64_t source, uint32_t words,
                                        enum agx_barrier barrier);

#define MESA_DISPATCH_PRECOMP hk_dispatch_precomp

void hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
                    bool after_gfx);
void hk_queue_reset_heap(struct hk_cmd_buffer *cmd, uint64_t heap_addr);
/* Launch libagx_copy_timestamps for count copies in cs, the open
 * timestamp-only compute stream, which is ordered after the stamps they
 * read. */
void hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            const struct hk_stamp_copy *copies,
                            unsigned count);
bool hk_ensure_occlusion_query_for_draw(struct hk_cmd_buffer *cmd);

/* Dispatch the native G17P raw-address fill meta shader into an explicitly
 * selected compute stream.  The target may be the ordinary or post-graphics
 * stream; the latter preserves query-availability ordering. */
void hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                            uint64_t address, uint64_t size, uint32_t value);

/* Poll a naturally aligned 32-bit device address from a native G17P compute
 * stream until it reaches value. */
void hk_g17p_meta_wait_addr(struct hk_cmd_buffer *cmd, uint64_t address,
                            uint32_t value);

void agx_fill_velem_keys(const struct vk_vertex_input_state *vi,
                         uint64_t attribs_read, struct agx_velem_key *keys);

bool hk_needs_index_robustness(struct hk_cmd_buffer *cmd,
                               struct agx_draw *draw,
                               const struct agx_draw *conditional_direct);

bool hk_robust_index_rewrite_admitted(const struct hk_device *dev,
                                      struct agx_draw draw,
                                      enum agx_primitive topology);

struct agx_robustness hk_prolog_robustness(struct hk_device *dev);

bool hk_attachmentless_render(const struct hk_cs *cs);

void hk_attachmentless_vdm_bounds(const struct hk_cs *cs, uint32_t *width_px,
                                  uint32_t *height_px, uint32_t *layers);

bool hk_agx3_decompress_image_level(struct hk_cmd_buffer *cmd,
                                    const struct hk_image *image,
                                    unsigned plane, unsigned level,
                                    unsigned layer, uint32_t layer_count,
                                    bool reset_only, unsigned barrier);

/* VK_KHR_device_address_commands: the buffer and offset that the buffer
 * commands use for the address range. A range that may lie in a sparse
 * buffer (no FULLY_BOUND flag) is the sparse buffer itself, so its read-only
 * shadow and residency map apply. Any other range is a buffer owned by the
 * command buffer, placed at the address. VK_NULL_HANDLE on allocation failure,
 * which is recorded as the command buffer's error. */
VkBuffer hk_address_range_buffer(struct hk_cmd_buffer *cmd, uint64_t address,
                                 uint64_t size_B,
                                 VkAddressCommandFlagsKHR flags,
                                 uint64_t *offset_B);

/* Folds a VkMemoryRangeBarriersInfoKHR into buffer barriers; see
 * hk_cmd_buffer.c. */
VkBufferMemoryBarrier2 *hk_lower_range_barriers(const VkDependencyInfo *in,
                                                VkDependencyInfo *out);
