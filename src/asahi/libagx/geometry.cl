/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "poly/cl/restart.h"
#include "poly/geometry.h"
#include "poly/prim.h"
#include "poly/tessellator.h"
#include "util/macros.h"
#include "util/u_math.h"

KERNEL(1)
libagx_increment_ia(global uint32_t *ia_vertices,
                    global uint32_t *ia_primitives,
                    global uint32_t *vs_invocations, global uint32_t *c_prims,
                    global uint32_t *c_invs, constant uint32_t *draw,
                    enum mesa_prim prim, unsigned verts_per_patch)
{
   poly_increment_ia(ia_vertices, ia_primitives, vs_invocations, c_prims,
                     c_invs, draw, prim, verts_per_patch);
}

static inline void
increment_ia_restart(global uint32_t *ia_vertices,
                     global uint32_t *ia_primitives,
                     global uint32_t *vs_invocations,
                     global uint32_t *c_prims, global uint32_t *c_invs,
                     constant uint32_t *draw, uint64_t index_buffer,
                     uint32_t index_buffer_range_el, uint32_t restart_index,
                     uint32_t index_size_B, enum mesa_prim prim,
                     unsigned verts_per_patch, bool pointers_nonnull,
                     local uint *scratch)
{
   uint tid = cl_global_id.x;
   unsigned count = draw[0];

   uint start = draw[2];
   uint partial = 0;

   /* Count non-restart indices */
   for (uint i = tid; i < count; i += 1024) {
      uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                   start + i, index_size_B);

      if (index != restart_index)
         partial++;
   }

   /* Reduce within each subgroup first, then accumulate across subgroups
    * with a single atomic per subgroup instead of one per thread. */
   uint sg_partial = sub_group_scan_exclusive_add(partial) + partial;
   sg_partial = sub_group_broadcast(sg_partial, get_sub_group_size() - 1u);
   *scratch = 0;
   barrier(CLK_LOCAL_MEM_FENCE);
   if (get_sub_group_local_id() == 0)
      atomic_add(scratch, sg_partial);
   barrier(CLK_LOCAL_MEM_FENCE);

   /* Elect a single thread from the workgroup to increment the counters */
   if (tid == 0) {
      uint count = *scratch * draw[1];
      if (pointers_nonnull) {
         *ia_vertices += count;
         *vs_invocations += count;
      } else {
         poly_increment_counters(ia_vertices, vs_invocations, NULL, count);
      }
   }

   /* TODO: We should vectorize this */
   if ((pointers_nonnull || ia_primitives || c_prims || c_invs) && tid == 0) {
      uint accum = 0;
      int last_restart = -1;
      for (uint i = 0; i < count; ++i) {
         uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                      start + i, index_size_B);

         if (index == restart_index) {
            accum += poly_decomposed_prims_for_vertices_with_tess(
               prim, i - last_restart - 1, verts_per_patch);
            last_restart = i;
         }
      }

      {
         accum += poly_decomposed_prims_for_vertices_with_tess(
            prim, count - last_restart - 1, verts_per_patch);
      }

      uint count = accum * draw[1];
      if (pointers_nonnull) {
         *ia_primitives += count;
         *c_prims += count;
         *c_invs += count;
      } else {
         poly_increment_counters(ia_primitives, c_prims, c_invs, count);
      }
   }
}

KERNEL(1024)
libagx_increment_ia_restart(global uint32_t *ia_vertices,
                            global uint32_t *ia_primitives,
                            global uint32_t *vs_invocations,
                            global uint32_t *c_prims, global uint32_t *c_invs,
                            constant uint32_t *draw, uint64_t index_buffer,
                            uint32_t index_buffer_range_el,
                            uint32_t restart_index, uint32_t index_size_B,
                            enum mesa_prim prim, unsigned verts_per_patch)
{
   local uint scratch;
   increment_ia_restart(ia_vertices, ia_primitives, vs_invocations, c_prims,
                        c_invs, draw, index_buffer, index_buffer_range_el,
                        restart_index, index_size_B, prim, verts_per_patch,
                        false, &scratch);
}

/* Honeykrisp's native G17P path passes the scratch page for every disabled
 * counter and does not expose geometry or tessellation.  All five addresses
 * are therefore valid and non-null, allowing this specialization to avoid
 * pointer-presence reductions while preserving the exact restart accounting. */
KERNEL(1024)
libagx_increment_ia_restart_nonnull(
   global uint32_t *ia_vertices, global uint32_t *ia_primitives,
   global uint32_t *vs_invocations, global uint32_t *c_prims,
   global uint32_t *c_invs, constant uint32_t *draw, uint64_t index_buffer,
   uint32_t index_buffer_range_el, uint32_t restart_index,
   uint32_t index_size_B, enum mesa_prim prim, unsigned verts_per_patch)
{
   local uint scratch;
   increment_ia_restart(ia_vertices, ia_primitives, vs_invocations, c_prims,
                        c_invs, draw, index_buffer, index_buffer_range_el,
                        restart_index, index_size_B, prim, verts_per_patch,
                        true, &scratch);
}

KERNEL(1024)
libagx_unroll_restart(global struct poly_heap *heap, uint64_t index_buffer,
                      constant uint *in_draw, global uint32_t *out_draw,
                      uint32_t max_draws, uint32_t restart_index,
                      uint32_t index_buffer_size_el, uint32_t index_size_log2,
                      uint32_t flatshade_first, uint mode__11)
{
   uint32_t index_size_B = 1 << index_size_log2;
   enum mesa_prim mode = poly_uncompact_prim(mode__11);

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, 1024);
   poly_unroll_restart(out_draw, heap, in_draw, index_buffer,
                       index_buffer_size_el, index_size_B, restart_index,
                       flatshade_first, mode, scratch);
}

/* Unroll primitive restart for MESA_PRIM_PATCHES: each contiguous non-restart
 * run emits floor(subcount / verts_per_patch) complete patches and discards
 * any trailing incomplete control points before a restart or end of draw. */
KERNEL(1024)
libagx_unroll_restart_patches(global struct poly_heap *heap,
                              uint64_t index_buffer, constant uint *in_draw,
                              global uint32_t *out_draw, uint32_t restart_index,
                              uint32_t index_buffer_size_el,
                              uint32_t index_size_log2,
                              uint32_t verts_per_patch)
{
   uint tid = cl_local_id.x;
   uint count = in_draw[0];
   uint index_size_B = 1u << index_size_log2;

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, 1024);

   uintptr_t out_ptr = 0;
   if (tid == 0) {
      uint max_patches = verts_per_patch ? (count / verts_per_patch) : 0;
      uint64_t max_verts = (uint64_t)max_patches * verts_per_patch;
      uint old_heap_bottom_B = 0;
      if (poly_heap_try_alloc_offs(heap, max_verts * index_size_B,
                                   &old_heap_bottom_B)) {
         out_draw[1] = in_draw[1];                       /* instance count */
         out_draw[2] = old_heap_bottom_B / index_size_B; /* index offset */
         out_draw[3] = in_draw[3];                       /* index bias */
         out_draw[4] = in_draw[4];                       /* base instance */
         out_ptr = (uintptr_t)((global uchar *)heap->base + old_heap_bottom_B);
      } else {
         out_draw[0] = 0;
         out_draw[1] = 0;
         out_draw[2] = 0;
         out_draw[3] = 0;
         out_draw[4] = 0;
      }
      if (get_num_sub_groups() > 1)
         *(uintptr_t *)scratch = out_ptr;
   }

   if (get_num_sub_groups() > 1) {
      barrier(CLK_LOCAL_MEM_FENCE);
      out_ptr = *(uintptr_t *)scratch;
   } else {
      out_ptr = sub_group_broadcast(out_ptr, 0);
   }

   if (out_ptr == 0)
      return;

   uintptr_t in_ptr = (uintptr_t)(poly_index_buffer(
      index_buffer, index_buffer_size_el, in_draw[2], index_size_B));
   uint in_range_el =
      poly_index_buffer_range_el(index_buffer_size_el, in_draw[2]);

   uint out_verts = 0;
   uint needle = 0;
   while (needle < count) {
      uint next_restart = needle;
      for (;;) {
         uint idx = next_restart + tid;
         bool restart =
            idx >= count || poly_load_index(in_ptr, in_range_el, idx,
                                            index_size_B) == restart_index;

         uint next_offs = poly_work_group_first_true(restart, scratch);

         next_restart += next_offs;
         if (next_offs < cl_local_size.x)
            break;
      }

      uint subcount = next_restart - needle;
      uint subverts =
         verts_per_patch ? ((subcount / verts_per_patch) * verts_per_patch) : 0;
      for (uint i = tid; i < subverts; i += cl_local_size.x) {
         uint idx = poly_load_index(in_ptr, in_range_el, needle + i,
                                    index_size_B);
         poly_store_index(out_ptr, index_size_B, out_verts + i, idx);
      }

      out_verts += subverts;
      if (next_restart >= count)
         break;
      needle = next_restart + 1;
   }

   if (tid == 0)
      out_draw[0] = out_verts;
}

KERNEL(1)
libagx_gs_setup_indirect(
   uint64_t index_buffer, constant uint *draw,
   global struct poly_vertex_params *vp /* output */,
   global struct poly_geometry_params *p /* output */,
   global struct poly_heap *heap,
   uint64_t vs_outputs /* Vertex (TES) output mask */,
   uint32_t index_size_B /* 0 if no index bffer */,
   uint32_t index_buffer_range_el,
   uint32_t prim /* Input primitive type, enum mesa_prim */,
   int is_prefix_summing, uint max_indices, enum poly_gs_shape shape)
{
   poly_gs_setup_indirect(index_buffer, draw, vp, p, heap,
                          vs_outputs, index_size_B, index_buffer_range_el, prim,
                          is_prefix_summing, max_indices, shape);
}

KERNEL(1024)
libagx_prefix_sum_geom(constant struct poly_geometry_params *p)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->count_buffer, p->input_primitives,
                   p->count_buffer_stride / 4, cl_group_id.x, 1024);
}

KERNEL(1024)
libagx_prefix_sum_tess(global struct poly_tess_params *p, global uint *c_prims,
                       global uint *c_invs, global uint *prims_generated,
                       uint increment_stats__2)
{
   local uint scratch[32];
   /* Each workgroup sums at most 1024 patches of bounded tessellation
    * output. Across groups the index count can exceed 32 bits. */
   uint64_t total = poly_prefix_sum(scratch, p->counts, p->nr_patches,
                                    1 /* words */, 0 /* word */, 1024);

   /* After prefix summing, we know the total # of indices, so allocate the
    * index buffer now. Elect a thread for the allocation.
    */
   if (cl_local_id.x != 0)
      return;

   /* Allocate 4-byte indices */
   uint32_t elsize_B = sizeof(uint32_t);
   uint64_t size_B = total * elsize_B;
   uint alloc_B = 0;
   bool allocated = poly_heap_try_alloc_offs(p->heap, size_B, &alloc_B);
   if (!allocated) {
      total = 0;
      p->nr_patches = 0;
   }
   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + alloc_B);

   /* ...and now we can generate the API indexed draw */
   global uint32_t *desc = p->out_draws;

   desc[0] = (uint)total;        /* count fits the allocated index buffer */
   desc[1] = 1;                  /* instance_count */
   desc[2] = alloc_B / elsize_B; /* start */
   desc[3] = 0;                  /* index_bias */
   desc[4] = 0;                  /* start_instance */

   if (!allocated)
      abort();

   /* If necessary, increment clipper statistics too. This is only used when
    * there's no geometry shader following us. See poly_nir_lower_gs.c for more
    * info on the emulation. We just need to calculate the # of primitives
    * tessellated.
    */
   if (increment_stats__2) {
      uint prims = p->points_mode ? total
                   : p->isolines  ? (total / 2)
                                  : (total / 3);

      poly_increment_counters(c_prims, c_invs, prims_generated, prims);
   }
}
