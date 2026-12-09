/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_EARLY_REJECT_H
#define HK_EARLY_REJECT_H

#include <stdbool.h>
#include "vk_graphics_state.h"

/* Stencil is written only with the stencil test enabled, a nonzero write mask
 * and an operation other than KEEP for at least one face (Vulkan 1.4,
 * "Stencil Test"). */
static inline bool
hk_stencil_face_writes(const struct vk_stencil_test_face_state *face)
{
   return face->write_mask &&
          (face->op.fail != VK_STENCIL_OP_KEEP ||
           face->op.pass != VK_STENCIL_OP_KEEP ||
           face->op.depth_fail != VK_STENCIL_OP_KEEP);
}

/* Whether the depth/stencil state is strictly read-only and capable of
 * rejecting fragments before a discarding fragment shader runs. Moving the
 * hardware Z/S test into the prolog is unobservable when neither depth nor
 * stencil writes and no bounds test, occlusion query, invocation statistic, or
 * memory write depends on the test order. */
static inline bool
hk_g17p_ds_allows_read_only_early_reject(
   const struct vk_depth_stencil_state *ds, bool depth_attachment,
   bool stencil_attachment)
{
   if (ds->depth.bounds_test.enable)
      return false;

   /* Depth is written only with the depth test enabled (Vulkan 1.4, "Depth
    * Test"). Check without depth_attachment so hk_g17p_static_no_early_reject()
    * stays strictly consistent when a pipeline omits attachment info. */
   if (ds->depth.test_enable && ds->depth.write_enable)
      return false;

   const bool depth_rejects =
      depth_attachment && ds->depth.test_enable &&
      ds->depth.compare_op != VK_COMPARE_OP_ALWAYS;

   const bool stencil_active = stencil_attachment && ds->stencil.test_enable;
   if (stencil_active && (hk_stencil_face_writes(&ds->stencil.front) ||
                          hk_stencil_face_writes(&ds->stencil.back)))
      return false;

   const bool stencil_rejects =
      stencil_active &&
      (ds->stencil.front.op.compare != VK_COMPARE_OP_ALWAYS ||
       ds->stencil.back.op.compare != VK_COMPARE_OP_ALWAYS);

   return depth_rejects || stencil_rejects;
}

/* AGX3 (native and M5) runs a discarding shader's read-only depth/stencil test
 * in the prolog instead (hk_g17p_read_only_early_reject_in()), with the main
 * part's selector off. Whether a draw takes that path is draw-time state;
 * these pipeline states rule it out for every draw regardless of bound
 * attachments or dynamic overrides. */
static inline bool
hk_g17p_static_no_early_reject(const struct vk_graphics_pipeline_state *state)
{
   if (state->ms != NULL &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) &&
       state->ms->rasterization_samples > 1)
      return true;

   const struct vk_depth_stencil_state *ds = state->ds;
   if (ds == NULL)
      return false;

   if (!BITSET_TEST(state->dynamic,
                    MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE) &&
       ds->depth.bounds_test.enable)
      return true;

   if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) &&
       ds->depth.test_enable && ds->depth.write_enable)
      return true;

   const bool depth_no_reject =
      (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) &&
       !ds->depth.test_enable) ||
      (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) &&
       ds->depth.compare_op == VK_COMPARE_OP_ALWAYS);

   const bool stencil_no_reject =
      (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) &&
       !ds->stencil.test_enable) ||
      (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP) &&
       ds->stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
       ds->stencil.back.op.compare == VK_COMPARE_OP_ALWAYS);

   return depth_no_reject && stencil_no_reject;
}

#endif /* HK_EARLY_REJECT_H */
