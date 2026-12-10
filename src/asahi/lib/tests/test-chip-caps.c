/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_chip_caps.h"

#include <stdio.h>

static unsigned failures;
static unsigned checks;

#define CHECK(condition)                                                       \
   do {                                                                        \
      checks++;                                                                \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

#define CHECK_CHIP(condition, chip)                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__,                \
                 agx_chip_name(chip), #condition);                             \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static const unsigned all_caps =
   AGX_CAP_SPARSE_RESIDENCY_3D | AGX_CAP_DESCRIPTOR_BUFFER |
   AGX_CAP_GEN9_2D_COMPRESSION | AGX_CAP_SPARSE_BINDING |
   AGX_CAP_ZLS_FULL_RENDER_BOUNDS | AGX_CAP_NATIVE_MIXED_EPILOG |
   AGX_CAP_PBE_QUEUED_BUFFER_COPY | AGX_CAP_VARYING_OUTPUT_128 |
   AGX_CAP_GEN9_INTERCHANGE | AGX_CAP_CDM_BATCHED_INDIRECT |
   AGX_CAP_CDM_PURE_SSBO_WEAK;

/* Each chip of AGX_CHIPS has exactly one row, and the rows are in its
 * order. */
#define ROW_COUNT(row, caps, chip) +((chip) == AGX_CHIP_##row)
#define ROW_CHIP(row, caps, ...)   AGX_CHIP_##row,
#define ROW_CAPS(row, caps, ...)   (caps),

static void
test_table_covers_every_chip(void)
{
   static const enum agx_chip rows[] = {AGX_CHIP_CAPS(ROW_CHIP)};
   static const unsigned row_caps[] = {AGX_CHIP_CAPS(ROW_CAPS)};

   CHECK(sizeof(rows) / sizeof(rows[0]) == AGX_CHIP_UNKNOWN);

   for (unsigned i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
      CHECK(rows[i] == (enum agx_chip)i);
      /* No row sets a bit outside enum agx_chip_cap. */
      CHECK((row_caps[i] & ~all_caps) == 0);
   }

   for (unsigned i = 0; i < AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      CHECK_CHIP((0 AGX_CHIP_CAPS(ROW_COUNT, c)) == 1, c);
   }
}

/* Unknown chips and values outside the enum have no capability. */
static void
test_unknown_has_none(void)
{
   const int outside[] = {-1, AGX_CHIP_UNKNOWN, AGX_CHIP_UNKNOWN + 1, 255};

   for (unsigned i = 0; i < sizeof(outside) / sizeof(outside[0]); ++i) {
      for (unsigned bit = 0; bit < 32; ++bit)
         CHECK(!agx_chip_has_cap((enum agx_chip)outside[i], 1u << bit));
   }

   /* Asking for no capability is never true. */
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i)
      CHECK(!agx_chip_has_cap((enum agx_chip)i, 0));
}

/* ISA-level helper predicates match the architectural chip sets directly. */
static void
test_isa_predicates(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      const bool agx2 = c == AGX_CHIP_G13G || c == AGX_CHIP_G13X ||
                        c == AGX_CHIP_G14G || c == AGX_CHIP_G14X;
      const bool agx3_single_die =
         c == AGX_CHIP_G15G || c == AGX_CHIP_G15S || c == AGX_CHIP_G15C ||
         c == AGX_CHIP_G16G || c == AGX_CHIP_G17P || c == AGX_CHIP_G17G ||
         c == AGX_CHIP_G17S || c == AGX_CHIP_G17C;
      const bool m5 = c == AGX_CHIP_G17G || c == AGX_CHIP_G17S ||
                      c == AGX_CHIP_G17C || c == AGX_CHIP_G17D;
      CHECK_CHIP(agx_chip_is_agx2(c) == agx2, c);
      CHECK_CHIP(agx_chip_is_agx3_single_die(c) == agx3_single_die, c);
      CHECK_CHIP(agx_chip_g17_m5(c) == m5, c);
   }
}

/* All M5 parts (G17G, G17S, G17C, G17D) share AGX_CAPS_M5, with G17D exposing
 * the full shared M5 capability set directly (no per-SKU exclusion mask) while
 * leaving AGX_CAP_PBE_QUEUED_BUFFER_COPY off until measured. */
static void
test_m5_shared_caps(void)
{
   const unsigned expected_m5 =
      AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |
      AGX_CAP_DESCRIPTOR_BUFFER | AGX_CAP_VARYING_OUTPUT_128;
   const enum agx_chip m5[] = {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
                               AGX_CHIP_G17D};

   CHECK(AGX_CAPS_M5 == expected_m5);
   for (unsigned i = 0; i < sizeof(m5) / sizeof(m5[0]); ++i) {
      const enum agx_chip c = m5[i];
      for (unsigned bit = 1; bit; bit <<= 1) {
         if (!(expected_m5 & bit))
            continue;
         CHECK_CHIP(agx_chip_has_cap(c, bit), c);
      }
      CHECK_CHIP(agx_chip_max_vgt_output_components(c) == 128, c);
      CHECK_CHIP(agx_chip_max_uvs_user_words(c) == 125, c);
      CHECK_CHIP(agx_chip_max_uvs_words(c) == 139, c);
   }

   for (unsigned bit = 1; bit; bit <<= 1) {
      if (!(all_caps & bit))
         continue;
      CHECK_CHIP(agx_chip_has_cap(AGX_CHIP_G17D, bit) ==
                    ((expected_m5 & bit) != 0),
                 AGX_CHIP_G17D);
   }
}

/* AGX_CAP_SPARSE_BINDING is enabled on AGX2, G15G, G15S, G16G, G17P, and M5. Other
 * G15, G16, and G18G parts keep it off until sparse residency is qualified. */
static void
test_sparse_binding(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      const bool expected =
         c == AGX_CHIP_G13G || c == AGX_CHIP_G13X || c == AGX_CHIP_G14G ||
         c == AGX_CHIP_G14X || c == AGX_CHIP_G15G || c == AGX_CHIP_G15S ||
         c == AGX_CHIP_G16G ||
         c == AGX_CHIP_G17P || c == AGX_CHIP_G17G || c == AGX_CHIP_G17S ||
         c == AGX_CHIP_G17C || c == AGX_CHIP_G17D;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_SPARSE_BINDING) == expected, c);
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_SPARSE_RESIDENCY_3D) == expected,
                 c);
   }
}

/* AGX_CAP_ZLS_FULL_RENDER_BOUNDS is carried by the G18G render-submit ABI
 * that validates packed ZLS dimensions against the render command bounds. */
static void
test_zls_full_render_bounds(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_ZLS_FULL_RENDER_BOUNDS) ==
                    (c == AGX_CHIP_G18G),
                 c);
   }
}

/* AGX_CAP_NATIVE_MIXED_EPILOG is set where the native1130 single-sample
 * fragment epilog encoding has been verified (G18G). */
static void
test_native_mixed_epilog(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_NATIVE_MIXED_EPILOG) ==
                    (c == AGX_CHIP_G18G),
                 c);
   }
}

/* AGX_CAP_PBE_QUEUED_BUFFER_COPY is enabled on G15G, G15S, G16G, G17P, G17C,
 * G17G, G17S, and G18G, where queued >= 32 MiB PBE buffer copies have been
 * hardware-qualified (the 5-core A18 Pro is excluded by a core count in
 * Borealis, not by this row); other SKUs stay off until measured. */
static void
test_pbe_queued_buffer_copy(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_PBE_QUEUED_BUFFER_COPY) ==
                    (c == AGX_CHIP_G15G || c == AGX_CHIP_G15S || c == AGX_CHIP_G16G ||
                     c == AGX_CHIP_G17P || c == AGX_CHIP_G17C || c == AGX_CHIP_G17G ||
                     c == AGX_CHIP_G17S || c == AGX_CHIP_G18G),
                 c);
   }
}

/* AGX_CAP_GEN9_INTERCHANGE is enabled on G15G, G15S, G16G, and G17P without
 * widening AGX_CAP_GEN9_2D_COMPRESSION (2D depth compression). */
static void
test_gen9_interchange(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_GEN9_INTERCHANGE) ==
                    (c == AGX_CHIP_G15G || c == AGX_CHIP_G15S ||
                     c == AGX_CHIP_G16G || c == AGX_CHIP_G17P),
                 c);
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_GEN9_2D_COMPRESSION) ==
                    (c == AGX_CHIP_G15G || c == AGX_CHIP_G15S ||
                     c == AGX_CHIP_G16G || c == AGX_CHIP_G17P),
                 c);
   }
}

/* AGX_CAP_VARYING_OUTPUT_128 is enabled on G15G, G15S, G16G, G17P, M5, and
 * G18G (128 components, 125 user UVS words, 139 total UVS words). Other chips
 * keep the 116-component / 128-word cap until verified on their hardware. */
static void
test_varying_output_128(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      const bool expected =
         c == AGX_CHIP_G15G || c == AGX_CHIP_G15S || c == AGX_CHIP_G16G ||
         c == AGX_CHIP_G17P ||
         c == AGX_CHIP_G17G || c == AGX_CHIP_G17S || c == AGX_CHIP_G17C ||
         c == AGX_CHIP_G17D || c == AGX_CHIP_G18G;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_VARYING_OUTPUT_128) == expected, c);
      CHECK_CHIP(agx_chip_max_vgt_output_components(c) == (expected ? 128 : 116),
                 c);
      CHECK_CHIP(agx_chip_max_uvs_user_words(c) == (expected ? 125 : 124), c);
      CHECK_CHIP(agx_chip_max_uvs_words(c) == (expected ? 139 : 128), c);
   }
}

/* AGX_CAP_CDM_BATCHED_INDIRECT is enabled on G15S, G16G, and G17P where batched
 * indirect compute grid-helper launches have been hardware-qualified; other
 * chips stay off until verified. */
static void
test_cdm_batched_indirect(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_CDM_BATCHED_INDIRECT) ==
                    (c == AGX_CHIP_G15S || c == AGX_CHIP_G16G || c == AGX_CHIP_G17P),
                 c);
   }
}

/* AGX_CAP_CDM_PURE_SSBO_WEAK is enabled on G15S, G16G, G17P, and G17G where
 * pure compute-stream SSBO dependencies have been hardware-qualified under the
 * weak 0x60000160 ordering record; other chips stay off until verified. */
static void
test_cdm_pure_ssbo_weak(void)
{
   for (unsigned i = 0; i <= AGX_CHIP_UNKNOWN; ++i) {
      const enum agx_chip c = (enum agx_chip)i;
      CHECK_CHIP(agx_chip_has_cap(c, AGX_CAP_CDM_PURE_SSBO_WEAK) ==
                    (c == AGX_CHIP_G15S || c == AGX_CHIP_G16G ||
                     c == AGX_CHIP_G17P || c == AGX_CHIP_G17G),
                 c);
   }
}

int
main(void)
{
   test_table_covers_every_chip();
   test_unknown_has_none();
   test_isa_predicates();
   test_m5_shared_caps();
   test_sparse_binding();
   test_zls_full_render_bounds();
   test_native_mixed_epilog();
   test_pbe_queued_buffer_copy();
   test_gen9_interchange();
   test_varying_output_128();
   test_cdm_batched_indirect();
   test_cdm_pure_ssbo_weak();

   if (failures) {
      fprintf(stderr, "agx_chip_caps: %u of %u checks failed\n", failures,
              checks);
      return 1;
   }

   printf("agx_chip_caps: all %u checks passed\n", checks);
   return 0;
}
