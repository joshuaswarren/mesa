/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hk_early_reject.h"
#include "hk_fragment_main_tests.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

static struct vk_depth_stencil_state
base_ds(void)
{
   return (struct vk_depth_stencil_state){
      .depth = {
         .test_enable = true,
         .write_enable = false,
         .compare_op = VK_COMPARE_OP_LESS_OR_EQUAL,
      },
      .stencil = {
         .test_enable = false,
         .front = {
            .op = {
               .fail = VK_STENCIL_OP_KEEP,
               .pass = VK_STENCIL_OP_KEEP,
               .depth_fail = VK_STENCIL_OP_KEEP,
               .compare = VK_COMPARE_OP_EQUAL,
            },
            .write_mask = 0xff,
         },
         .back = {
            .op = {
               .fail = VK_STENCIL_OP_KEEP,
               .pass = VK_STENCIL_OP_KEEP,
               .depth_fail = VK_STENCIL_OP_KEEP,
               .compare = VK_COMPARE_OP_EQUAL,
            },
            .write_mask = 0xff,
         },
      },
   };
}

static void
check_draw_time_cases(void)
{
   struct vk_depth_stencil_state ds = base_ds();

   /* Read-only depth with no stencil. */
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, false));
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, false, false));

   /* Read-only depth + read-only stencil (KEEP ops with nonzero write_mask). */
   ds.stencil.test_enable = true;
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));

   /* Read-only depth + read-only stencil (non-KEEP op but write_mask == 0). */
   ds.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));
   /* Without a stencil attachment, stencil is inactive so depth still rejects. */
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, false));
   ds.stencil.front.write_mask = 0;
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));

   /* Back-face stencil write must also reject early-Z/S hoisting. */
   ds.stencil.back.op.depth_fail = VK_STENCIL_OP_INCREMENT_AND_CLAMP;
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));
   ds.stencil.back.write_mask = 0;
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));

   /* Read-only stencil-only rejection (depth test disabled or ALWAYS). */
   ds = base_ds();
   ds.depth.test_enable = false;
   ds.stencil.test_enable = true;
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, false, true));
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, true, false));

   /* Depth write_enable with depth test disabled does not write depth. */
   ds.depth.write_enable = true;
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));

   /* Depth test ALWAYS + read-only stencil rejecting. */
   ds = base_ds();
   ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;
   ds.stencil.test_enable = true;
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));

   /* Depth ALWAYS + stencil ALWAYS cannot reject anything. */
   ds.stencil.front.op.compare = VK_COMPARE_OP_ALWAYS;
   ds.stencil.back.op.compare = VK_COMPARE_OP_ALWAYS;
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));

   /* Depth writes disable read-only early rejection. */
   ds = base_ds();
   ds.depth.write_enable = true;
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, true, false));
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, false, true));

   /* Depth bounds test disables read-only early rejection. */
   ds = base_ds();
   ds.depth.bounds_test.enable = true;
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds, true, false));
}

/* Exhaustively verify the safety invariant: whenever static_no_early_reject()
 * folds static_tests=true at compile time, no valid draw-time combination of
 * bound attachments or dynamic-state values may activate early rejection. */
static void
check_static_dynamic_consistency(void)
{
   static const VkCompareOp cmp_ops[] = {
      VK_COMPARE_OP_LESS,
      VK_COMPARE_OP_ALWAYS,
   };
   static const VkStencilOp st_ops[] = {
      VK_STENCIL_OP_KEEP,
      VK_STENCIL_OP_REPLACE,
   };

   for (unsigned dyn_mask = 0; dyn_mask < (1u << 6); ++dyn_mask) {
      const bool dyn_dt = (dyn_mask & (1u << 0)) != 0;
      const bool dyn_dw = (dyn_mask & (1u << 1)) != 0;
      const bool dyn_dc = (dyn_mask & (1u << 2)) != 0;
      const bool dyn_db = (dyn_mask & (1u << 3)) != 0;
      const bool dyn_st = (dyn_mask & (1u << 4)) != 0;
      const bool dyn_so = (dyn_mask & (1u << 5)) != 0;

      for (unsigned static_bits = 0; static_bits < (1u << 7); ++static_bits) {
         struct vk_multisample_state ms = {
            .rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
         };
         struct vk_depth_stencil_state sds = base_ds();
         sds.depth.test_enable = (static_bits & (1u << 0)) != 0;
         sds.depth.write_enable = (static_bits & (1u << 1)) != 0;
         sds.depth.compare_op = cmp_ops[(static_bits >> 2) & 1u];
         sds.depth.bounds_test.enable = (static_bits & (1u << 3)) != 0;
         sds.stencil.test_enable = (static_bits & (1u << 4)) != 0;
         sds.stencil.front.op.compare = cmp_ops[(static_bits >> 5) & 1u];
         sds.stencil.back.op.compare = cmp_ops[(static_bits >> 5) & 1u];
         sds.stencil.front.op.pass = st_ops[(static_bits >> 6) & 1u];

         struct vk_graphics_pipeline_state state = {
            .ms = &ms,
            .ds = &sds,
         };
         if (dyn_dt)
            BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
         if (dyn_dw)
            BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
         if (dyn_dc)
            BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP);
         if (dyn_db)
            BITSET_SET(state.dynamic,
                       MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
         if (dyn_st)
            BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);
         if (dyn_so)
            BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP);

         if (!hk_g17p_static_no_early_reject(&state))
            continue;

         /* Try every runtime override permitted by the dynamic bitset. */
         for (unsigned rt = 0; rt < (1u << 8); ++rt) {
            struct vk_depth_stencil_state dds = sds;
            if (dyn_dt)
               dds.depth.test_enable = (rt & (1u << 0)) != 0;
            if (dyn_dw)
               dds.depth.write_enable = (rt & (1u << 1)) != 0;
            if (dyn_dc)
               dds.depth.compare_op = cmp_ops[(rt >> 2) & 1u];
            if (dyn_db)
               dds.depth.bounds_test.enable = (rt & (1u << 3)) != 0;
            if (dyn_st)
               dds.stencil.test_enable = (rt & (1u << 4)) != 0;
            if (dyn_so) {
               dds.stencil.front.op.compare = cmp_ops[(rt >> 5) & 1u];
               dds.stencil.back.op.compare = cmp_ops[(rt >> 5) & 1u];
               dds.stencil.front.op.pass = VK_STENCIL_OP_KEEP;
               dds.stencil.back.op.pass = VK_STENCIL_OP_KEEP;
            }
            const bool z_att = (rt & (1u << 6)) != 0;
            const bool s_att = (rt & (1u << 7)) != 0;
            CHECK(!hk_g17p_ds_allows_read_only_early_reject(&dds, z_att, s_att));
         }
      }
   }

   /* Verify folding still succeeds for common opaque depth-writing pipelines. */
   struct vk_multisample_state ms = {
      .rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
   };
   struct vk_depth_stencil_state sds = base_ds();
   sds.depth.write_enable = true;
   struct vk_graphics_pipeline_state state = {
      .ms = &ms,
      .ds = &sds,
   };
   CHECK(hk_g17p_static_no_early_reject(&state));

   /* Stencil-only read-only pipeline must NOT fold static_tests. */
   sds = base_ds();
   sds.depth.test_enable = false;
   sds.stencil.test_enable = true;
   CHECK(!hk_g17p_static_no_early_reject(&state));
}

/* Regression test: a depth/stencil-only discarding FS with a
 * static_tests_variant switches hk_bound_fs() between the general shader
 * (Draw 1: read-only rejecting stencil -> early-reject eligible) and
 * static_tests_variant (Draw 2: stencil op/writeMask enables writes ->
 * static_tests == true, fs_may_early_reject == false) without setting
 * IS_SHADER_DIRTY(FRAGMENT). Fast-link must refresh whenever the bound
 * variant changes in either direction. */
static void
check_static_tests_variant_switch(void)
{
   struct vk_depth_stencil_state ds = base_ds();
   ds.depth.test_enable = false;
   ds.stencil.test_enable = true;

   /* Draw 1: read-only rejecting stencil -> general shader, early reject on. */
   const bool draw1_static = hk_fragment_main_tests_for_draw(
      1, false, ds.depth.test_enable, ds.depth.write_enable,
      ds.depth.compare_op == VK_COMPARE_OP_ALWAYS, ds.depth.bounds_test.enable,
      ds.stencil.test_enable,
      hk_stencil_face_writes(&ds.stencil.front) ||
         hk_stencil_face_writes(&ds.stencil.back),
      ds.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
         ds.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS);
   CHECK(!draw1_static);
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds, true, true));

   /* Draw 2a: dynamic vkCmdSetStencilOp enables stencil writes -> switches to
    * static_tests_variant and disables early reject. */
   struct vk_depth_stencil_state ds_op = ds;
   ds_op.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
   const bool draw2a_static = hk_fragment_main_tests_for_draw(
      1, false, ds_op.depth.test_enable, ds_op.depth.write_enable,
      ds_op.depth.compare_op == VK_COMPARE_OP_ALWAYS,
      ds_op.depth.bounds_test.enable, ds_op.stencil.test_enable,
      hk_stencil_face_writes(&ds_op.stencil.front) ||
         hk_stencil_face_writes(&ds_op.stencil.back),
      ds_op.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
         ds_op.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS);
   CHECK(draw2a_static);
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds_op, true, true));
   CHECK(draw2a_static != draw1_static);

   /* Draw 2b: dynamic vkCmdSetStencilWriteMask enables writes when op != KEEP. */
   struct vk_depth_stencil_state ds_mask = ds;
   ds_mask.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
   ds_mask.stencil.front.write_mask = 0x0;
   ds_mask.stencil.back.write_mask = 0x0;
   CHECK(!hk_fragment_main_tests_for_draw(
      1, false, ds_mask.depth.test_enable, ds_mask.depth.write_enable,
      ds_mask.depth.compare_op == VK_COMPARE_OP_ALWAYS,
      ds_mask.depth.bounds_test.enable, ds_mask.stencil.test_enable,
      hk_stencil_face_writes(&ds_mask.stencil.front) ||
         hk_stencil_face_writes(&ds_mask.stencil.back),
      ds_mask.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
         ds_mask.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS));
   CHECK(hk_g17p_ds_allows_read_only_early_reject(&ds_mask, true, true));

   ds_mask.stencil.front.write_mask = 0xff;
   CHECK(hk_fragment_main_tests_for_draw(
      1, false, ds_mask.depth.test_enable, ds_mask.depth.write_enable,
      ds_mask.depth.compare_op == VK_COMPARE_OP_ALWAYS,
      ds_mask.depth.bounds_test.enable, ds_mask.stencil.test_enable,
      hk_stencil_face_writes(&ds_mask.stencil.front) ||
         hk_stencil_face_writes(&ds_mask.stencil.back),
      ds_mask.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
         ds_mask.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS));
   CHECK(!hk_g17p_ds_allows_read_only_early_reject(&ds_mask, true, true));
}

int
main(void)
{
   check_draw_time_cases();
   check_static_dynamic_consistency();
   check_static_tests_variant_switch();
   return 0;
}
