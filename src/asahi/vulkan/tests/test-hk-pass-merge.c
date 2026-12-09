/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "asahi/vulkan/hk_pass_merge.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned checks;
#define CHECK(x)                                                              \
   do {                                                                       \
      checks++;                                                               \
      if (!(x)) {                                                             \
         fprintf(stderr, "line %u: %s\n", __LINE__, #x);                      \
         exit(1);                                                             \
      }                                                                       \
   } while (0)

int
main(void)
{
   static const unsigned sample_counts[] = {0, 1, 2, 4, 8, 16};
   static const unsigned sample_sizes[] = {0, 4, 8, 12, 16, 32, 64};

   for (unsigned c = 0; c <= AGX_CHIP_UNKNOWN; ++c) {
      const enum agx_chip chip = (enum agx_chip)c;
      const bool native_or_m5 = agx_chip_native_or_m5(chip);

      CHECK(hk_pass_merge_layout_proof_supported(chip) == native_or_m5);

      for (unsigned si = 0; si < sizeof(sample_counts) / sizeof(sample_counts[0]);
           ++si) {
         const unsigned s = sample_counts[si];
         const bool valid_msaa = (s == 2 || s == 4);

         for (unsigned bi = 0;
              bi < sizeof(sample_sizes) / sizeof(sample_sizes[0]); ++bi) {
            const unsigned b = sample_sizes[bi];
            const bool wide =
               b > AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE;

            /* Generic chip_id = 0 (conservative for reload defect). */
            const bool expect_generic =
               native_or_m5 && valid_msaa &&
               !(wide && agx_chip_uncovered_tile_ms_reload_defect(chip, 0, s));
            CHECK(hk_msaa_pass_merge_supported(chip, 0, s, b) ==
                  expect_generic);
         }
      }
   }

   /* Concrete HAL200 SoCs: 1-8 B/sample merges at 2x and 4x everywhere. */
   static const uint32_t g17p_ids[] = {
      AGX_CHIP_ID_A18_PRO,
      AGX_CHIP_ID_M4_PRO,
      AGX_CHIP_ID_M4_MAX,
   };
   for (unsigned i = 0; i < sizeof(g17p_ids) / sizeof(g17p_ids[0]); ++i) {
      const uint32_t id = g17p_ids[i];
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 0));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 0));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 8));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 8));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 1, 8));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 8, 8));
      /* Wide (> 8 B/sample) respects agx_chip_uncovered_tile_ms_reload_defect:
       * M4 Pro/Max have no 2x reload defect, while 4x and A18 Pro 2x/4x do. */
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 16) ==
            (id != AGX_CHIP_ID_A18_PRO));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 16));
   }

   /* G16G (M4) HAL200: 1-8 B/sample merges at 2x/4x; wide merges at 2x, 4x stays off. */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 4, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 4, 16));

   /* M5 (HAL300): merges 2x/4x at any sample size (no uncovered-tile defect). */
   static const enum agx_chip m5_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned i = 0; i < sizeof(m5_chips) / sizeof(m5_chips[0]); ++i) {
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 2, 8));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 4, 8));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 2, 16));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 4, 32));
      CHECK(!hk_msaa_pass_merge_supported(m5_chips[i], 0, 8, 8));
   }

   /* G15 (M3) AGX3B: 1-8 B/sample merges at 2x/4x; G15S wide merges at 2x,
    * while G15S 4x and G15G/G15C wide stay off. */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0, 4, 8));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15C, 0, 2, 16));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0x6030, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0x6030, 4, 16));

   /* Non-AGX3B/non-M5 chips stay off. */
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G13G, 0, 2, 8));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G14G, 0, 4, 8));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 4, 8));

   /* Attachment-subset pass merging policy across all chips. */
   for (unsigned c = 0; c <= AGX_CHIP_UNKNOWN; ++c) {
      const enum agx_chip chip = (enum agx_chip)c;
      CHECK(hk_pass_merge_subset_supported(chip) == agx_chip_native_or_m5(chip));
   }

   static const int view_tokens[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
   static const enum agx_chip supported_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   static const enum agx_chip unsupported_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G18G,
   };

   /* Build canonical deferred G-Buffer Pass 1: 5 RTs + D32F + S8. */
   struct hk_pass_merge_pass_desc gbuf = {
      .area = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layer_count = 1,
      .view_mask = 0,
      .flags = 0,
      .color_count = 5,
      .samples = 1,
      .whole_attachments = true,
      .zls_precise = true,
      .width = 1920,
      .height = 1080,
   };
   for (unsigned i = 0; i < 5; ++i) {
      gbuf.color[i] = (struct hk_pass_merge_att_desc){
         .iview = &view_tokens[i],
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
      };
   }
   gbuf.depth = (struct hk_pass_merge_att_desc){
      .iview = &view_tokens[8],
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .samples = 1,
   };
   gbuf.stencil = (struct hk_pass_merge_att_desc){
      .iview = &view_tokens[9],
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .samples = 1,
   };

   for (unsigned ci = 0; ci < sizeof(supported_chips) / sizeof(supported_chips[0]); ++ci) {
      const enum agx_chip chip = supported_chips[ci];
      struct hk_pass_merge_subset_result res;

      /* Case 1: 5 RTs + Z + S -> 4 RTs + Z (color subset + drop stencil). */
      struct hk_pass_merge_pass_desc p2 = gbuf;
      p2.color_count = 4;
      for (unsigned i = 0; i < 4; ++i)
         p2.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.color[4] = (struct hk_pass_merge_att_desc){0};
      p2.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p2, &res) == NULL);
      CHECK(res.is_subset);
      CHECK(res.active_color_mask == 0x0f);
      CHECK(res.active_depth && !res.active_stencil);
      CHECK(!res.color_eot_changed && !res.zls_changed && !res.any_resolve);

      /* Case 2: 5 RTs + Z + S -> depth-only (0 RTs + Z, STORE->NONE). */
      struct hk_pass_merge_pass_desc p_zonly = gbuf;
      p_zonly.color_count = 0;
      for (unsigned i = 0; i < 5; ++i)
         p_zonly.color[i] = (struct hk_pass_merge_att_desc){0};
      p_zonly.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_zonly.depth.store_op = VK_ATTACHMENT_STORE_OP_NONE;
      p_zonly.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_zonly, &res) == NULL);
      CHECK(res.is_subset);
      CHECK(res.active_color_mask == 0x00);
      CHECK(res.active_depth && !res.active_stencil);
      CHECK(!res.color_eot_changed && !res.zls_changed);

      /* Case 3: 5 RTs + Z + S -> depth+stencil-only (0 RTs + Z + S). */
      p_zonly.stencil = gbuf.stencil;
      p_zonly.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_zonly, &res) == NULL);
      CHECK(res.is_subset && res.active_color_mask == 0x00 &&
            res.active_depth && res.active_stencil);

      /* Case 4: sparse hole subset (colorAttachmentCount=5 with RT1 & RT3 NULL). */
      struct hk_pass_merge_pass_desc p_hole = gbuf;
      for (unsigned i = 0; i < 5; ++i)
         p_hole.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_hole.color[1] = (struct hk_pass_merge_att_desc){0};
      p_hole.color[3] = (struct hk_pass_merge_att_desc){0};
      p_hole.depth = (struct hk_pass_merge_att_desc){0};
      p_hole.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_hole, &res) == NULL);
      CHECK(res.is_subset && res.active_color_mask == 0x15 &&
            !res.active_depth && !res.active_stencil);

      /* Case 5: subset with STORE -> DONT_CARE on active RT0 triggers EOT rebuild. */
      struct hk_pass_merge_pass_desc p_drop = p2;
      p_drop.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_drop, &res) == NULL);
      CHECK(res.is_subset && res.color_eot_changed && !res.zls_changed);

      /* Case 5b: LOAD_OP_DONT_CARE continuation is allowed when store_op is
       * compatible (and still refuses DONT_CARE -> STORE mismatch). */
      struct hk_pass_merge_pass_desc p_dc = p2;
      p_dc.color[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_dc, &res) == NULL);
      struct hk_pass_merge_pass_desc gbuf_dc_store = gbuf;
      gbuf_dc_store.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_dc_store, &p_dc, &res) != NULL);

      /* Case 6: ordered barrier with ALL resident attachments in attachment-only
       * layouts -> ALLOWED even when descriptor sets are bound! */
      bool lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf, &p2, true, true,
                                                 false, &lp) == NULL);
      CHECK(lp);

      /* Negative 1: ordered barrier where an INACTIVE resident RT (RT4) is in
       * GENERAL layout + descriptor set bound -> MUST REFUSE when att_available,
       * ALLOWED when !att_available! */
      struct hk_pass_merge_pass_desc gbuf_gen = gbuf;
      gbuf_gen.color[4].layout = VK_IMAGE_LAYOUT_GENERAL;
      lp = true;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_gen, &p2, true,
                                                 true, false, &lp) != NULL);
      CHECK(!lp);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_gen, &p2, false,
                                                 true, false, &lp) == NULL);

      /* Negative 2: ordered barrier where an INACTIVE resident stencil is
       * aliasable -> MUST REFUSE when att_available, ALLOWED when !att_available! */
      struct hk_pass_merge_pass_desc gbuf_alias = gbuf;
      gbuf_alias.stencil.aliasable = true;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_alias, &p2, true,
                                                 false, false, &lp) != NULL);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_alias, &p2, false,
                                                 false, false, &lp) == NULL);

      /* Negative 3: ordered barrier where an INACTIVE resident RT has feedback
       * loop flag -> MUST REFUSE unconditionally (even when !att_available)! */
      struct hk_pass_merge_pass_desc gbuf_fb = gbuf;
      gbuf_fb.color[4].flags =
         VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_fb, &p2, true,
                                                 false, false, &lp) != NULL);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_fb, &p2, false,
                                                 false, false, &lp) != NULL);

      /* Negative 4: adding a new attachment not resident in Pass 1 -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_add = gbuf;
      p_add.color_count = 6;
      for (unsigned i = 0; i < 6; ++i) {
         p_add.color[i] = gbuf.color[0];
         p_add.color[i].iview = &view_tokens[i];
         p_add.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      }
      p_add.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_add.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_add, &res) != NULL);

      /* Negative 5: adding depth when Pass 1 had no depth -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc gbuf_noz = gbuf;
      gbuf_noz.depth = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_noz, &p2, &res) != NULL);

      /* Negative 6: attachmentless Pass 2 (0 RTs, no Z, no S) -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_empty = gbuf;
      p_empty.color_count = 0;
      for (unsigned i = 0; i < 5; ++i)
         p_empty.color[i] = (struct hk_pass_merge_att_desc){0};
      p_empty.depth = (struct hk_pass_merge_att_desc){0};
      p_empty.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_empty, &res) != NULL);

      /* Negative 7: LOAD_OP_CLEAR on active subset attachment -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_clr = p2;
      p_clr.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_clr, &res) != NULL);

      /* Negative 8: view mismatch on active subset attachment -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_view = p2;
      p_view.color[2].iview = &view_tokens[7];
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_view, &res) != NULL);

      /* Negative 9: incompatible store op (DONT_CARE -> STORE) -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc gbuf_dc = gbuf;
      gbuf_dc.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_dc, &p2, &res) != NULL);
   }

   /* Unsupported chips MUST refuse subset merges. */
   for (unsigned ci = 0; ci < sizeof(unsupported_chips) / sizeof(unsupported_chips[0]); ++ci) {
      struct hk_pass_merge_pass_desc p2 = gbuf;
      p2.color_count = 4;
      for (unsigned i = 0; i < 4; ++i)
         p2.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.color[4] = (struct hk_pass_merge_att_desc){0};
      p2.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.stencil = (struct hk_pass_merge_att_desc){0};
      struct hk_pass_merge_subset_result res;
      CHECK(hk_pass_merge_eval_subset(unsupported_chips[ci], &gbuf, &p2, &res) != NULL);
   }

   /* Epilog colour remap helper checks (including alpha-to-coverage on RT0). */
   CHECK(hk_pass_merge_effective_color_remap(2, true, false, 2) == 2);
   CHECK(hk_pass_merge_effective_color_remap(-1, true, false, 2) == -1);
   CHECK(hk_pass_merge_effective_color_remap(2, false, false, 2) == -1);
   CHECK(hk_pass_merge_effective_color_remap(0, false, false, 0) == -1);
   CHECK(hk_pass_merge_effective_color_remap(0, false, true, 0) == 0);
   CHECK(hk_pass_merge_effective_color_remap(1, false, true, 1) == -1);

   printf("hk_pass_merge policy: %u checks passed\n", checks);
   return 0;
}
