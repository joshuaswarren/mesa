/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "poly/geometry.h"
#include "poly/tessellator.h"

KERNEL(1)
libagx_tess_setup_indirect(
   global struct poly_tess_params *p,
   global uint32_t *grids /* output: VS then TCS then tess */,
   global struct poly_vertex_params *vp /* output */, global uint32_t *indirect,
   uint64_t in_index_buffer,
   uint32_t in_index_buffer_range_el, uint32_t in_index_size_B,
   uint64_t vertex_outputs /* bitfield */,

   /* Tess control invocation counter if active, else zero */
   global uint32_t *tcs_statistic)
{
   uint count = indirect[0], instance_count = indirect[1];
   unsigned in_patches = count / p->input_patch_size;

   /* TCS invocation counter increments once per-patch */
   if (tcs_statistic) {
      *tcs_statistic += in_patches;
   }

   uint64_t patches = (uint64_t)in_patches * instance_count;
   uint64_t vertices = (uint64_t)count * instance_count;
   uint64_t tcs_words = min(patches, (uint64_t)UINT32_MAX + 1) * p->tcs_stride_el;
   uint vertex_stride = poly_tcs_in_size(1, vertex_outputs);
   /* Each count must fit the downstream 32-bit dispatch and buffer fields. */
   uint64_t alloc = UINT64_MAX;
   if (patches <= UINT32_MAX && vertices <= UINT32_MAX && tcs_words <= UINT32_MAX)
      alloc = tcs_words * 4 + patches * 8 + vertices * vertex_stride;

   uint offset = 0;
   bool allocated = poly_heap_try_alloc_offs(p->heap, alloc, &offset);
   if (!allocated) {
      count = instance_count = in_patches = 0;
      patches = 0;
   }

   unsigned unrolled_patches = patches;
   uint tcs_out_offs = 0;
   uint patch_coord_offs = patches * p->tcs_stride_el * 4;
   uint count_offs = patch_coord_offs + patches * 4;
   uint vb_offs = count_offs + patches * 4;
   global uchar *blob = p->heap->base + offset;

   p->tcs_buffer = (global float *)(blob + tcs_out_offs);
   p->patches_per_instance = in_patches;
   p->coord_allocs = (global uint *)(blob + patch_coord_offs);
   p->nr_patches = unrolled_patches;

   vp->output_buffer = (uintptr_t)(blob + vb_offs);
   vp->outputs = vertex_outputs;
   p->counts = (global uint32_t *)(blob + count_offs);

   if (vp) {
      vp->verts_per_instance = count;
   }

   /* If indexing is enabled, the third word is the offset into the index buffer
    * in elements. Apply that offset now that we have it. For a hardware
    * indirect draw, the hardware would do this for us, but for software input
    * assembly we need to do it ourselves.
    *
    * XXX: Deduplicate?
    */
   if (in_index_size_B) {
      vp->index_buffer =
         poly_index_buffer(in_index_buffer, in_index_buffer_range_el,
                           indirect[2], in_index_size_B);

      vp->index_buffer_range_el =
         poly_index_buffer_range_el(in_index_buffer_range_el, indirect[2]);
   }

   /* VS grid size */
   grids[0] = count;
   grids[1] = instance_count;
   grids[2] = 1;

   /* VS workgroup size */
   grids[3] = 64;
   grids[4] = 1;
   grids[5] = 1;

   /* TCS grid size */
   grids[6] = in_patches * p->output_patch_size;
   grids[7] = instance_count;
   grids[8] = 1;

   /* TCS workgroup size */
   grids[9] = p->output_patch_size;
   grids[10] = 1;
   grids[11] = 1;

   /* Tess grid size */
   grids[12] = unrolled_patches;
   grids[13] = 1;
   grids[14] = 1;

   /* Tess workgroup size */
   grids[15] = 64;
   grids[16] = 1;
   grids[17] = 1;

   /* Gallium also uses this kernel. Preserve its abort notification after
    * initializing the indirect records that follow this dispatch. */
   if (!allocated) {
      p->out_draws[0] = 0;
      abort();
   }
}
