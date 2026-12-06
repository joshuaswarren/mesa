/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_code_container_core.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int
check_program(const char *label, bool fragment, bool sampled_fragment,
              const uint8_t *prefix, size_t prefix_size)
{
   uint8_t actual[AGX3_CONTAINER_CONSTANT_PROGRAM_SIZE];
   memset(actual, 0xa5, sizeof(actual));
   agx3_build_container_constant_program(actual, fragment, sampled_fragment);

   if (memcmp(actual, prefix, prefix_size) != 0)
      goto mismatch;
   for (size_t offset = prefix_size; offset < sizeof(actual); offset += 2) {
      if (actual[offset] != 0x06 || actual[offset + 1] != 0x00)
         goto mismatch;
   }

   return 0;

mismatch:
   fprintf(stderr, "%s G17P container program mismatch\n", label);
   return 1;
}

static int
check_auxiliary_block(void)
{
   /* Apple 32023.917's 128-byte RT0 EOT compiler text comprises a 64-byte
    * constant program plus this 64-byte main (the prefix is tested above).
    * It must not become a raw LDSHDR entry at allocation +0x40. */
   static const uint8_t eot_main[64] = {
      0x3c, 0xa0, 0x10, 0x06, 0x2c, 0xa1, 0x10, 0x26,
      0x0b, 0x00, 0x00, 0x00, 0x1b, 0x00, 0x00, 0x00,
      0x97, 0x05, 0x54, 0x04, 0x00, 0x00, 0x00, 0x00,
      0x50, 0x50, 0x10, 0x00, 0x0b, 0x07, 0x2f, 0x00,
      0x42, 0x20, 0x00, 0x08, 0x00, 0x00, 0x1b, 0x05,
      0x2f, 0x00, 0x42, 0x40, 0x00, 0x08, 0x00, 0x00,
      0x57, 0x40, 0x54, 0x00, 0x00, 0x00, 0x00, 0x80,
      0xaa, 0x75, 0x02, 0x00, 0x0e, 0x00, 0x00, 0x00,
   };
   uint8_t constant[64], image[0x101];
   agx3_build_container_constant_program(constant, true, false);
   memset(image, 0xa5, sizeof(image));
   if (agx3_code_block_size(128) != 0x100 ||
       !agx3_build_code_block(image, sizeof(image), eot_main, sizeof(eot_main),
                               128, constant, true) ||
       memcmp(image, (uint8_t[]){0, 1, 0, 0}, 4) ||
       memcmp(image + 0x40, constant, 64) ||
       memcmp(image + 0x80, eot_main, 64) || image[0x100] != 0xa5)
      return fprintf(stderr, "EOT CODE block framing mismatch\n"), 1;
   for (unsigned i = 0xc0; i < 0x100; ++i) {
      if (image[i] != 0)
         return fprintf(stderr, "EOT fetch padding is not zero\n"), 1;
   }

   /* A raw clear body has no compiler constant prefix. Fill that prefix
    * without moving the main relative to the shared CODE block contract. */
   memset(image, 0xa5, sizeof(image));
   if (agx3_code_block_size(65) != 0x100 ||
       !agx3_build_code_block(image, sizeof(image), eot_main, 63, 63, NULL, true) ||
       memcmp(image + 0x40, constant, 64) ||
       memcmp(image + 0x80, eot_main, 63) || image[0xbf] != 0 ||
       image[0xc0] != 0xa5 ||
       agx3_code_block_size(0) || agx3_code_block_size(SIZE_MAX) ||
       agx3_code_block_size(UINT32_MAX - 0xbf) != UINT32_C(0xffffffc0) ||
       agx3_code_block_size(UINT32_MAX - 0xbe) != 0 ||
       agx3_build_code_block(image, 0xbf, eot_main, 64, 64, constant, true) ||
       agx3_build_code_block(image, sizeof(image), eot_main, 64, 63, constant,
                               true))
      return fprintf(stderr, "auxiliary CODE block bounds mismatch\n"), 1;

   /* NULL guards must be no-ops rather than dereferencing NULL. */
   for (unsigned v = 0; v < 4; ++v)
      agx3_build_container_constant_program(NULL, v & 1, v & 2);
   agx3_build_container_stop_program_agx3d(NULL);

   /* Positive check for AGX3D stop program with surrounding canary bytes. */
   {
      uint8_t guarded[AGX3_CONTAINER_CONSTANT_PROGRAM_SIZE + 2];
      memset(guarded, 0xa5, sizeof(guarded));
      agx3_build_container_stop_program_agx3d(guarded + 1);
      if (guarded[0] != 0xa5 || guarded[sizeof(guarded) - 1] != 0xa5 ||
          guarded[1] != 0x08 || guarded[2] != 0x04)
         return fprintf(stderr, "AGX3D stop program header mismatch\n"), 1;
      for (size_t off = 2; off < AGX3_CONTAINER_CONSTANT_PROGRAM_SIZE; off += 2) {
         if (guarded[1 + off] != 0x08 || guarded[2 + off] != 0x00)
            return fprintf(stderr, "AGX3D stop program pad mismatch\n"), 1;
      }
   }

   /* Fail-closed checks must leave image untouched. */
   {
      uint8_t saved[sizeof(image)];
      memset(image, 0x5c, sizeof(image));
      memcpy(saved, image, sizeof(saved));
      if (agx3_build_code_block(NULL, sizeof(image), eot_main, 64, 64, constant,
                                true) ||
          agx3_build_code_block(image, sizeof(image), NULL, 64, 64, constant,
                                true) ||
          agx3_build_code_block(image, sizeof(image), eot_main, 0, 64, constant,
                                true) ||
          agx3_build_code_block(image, sizeof(image), eot_main, 64,
                                UINT32_MAX - 0xbe, constant, true) ||
          agx3_build_code_block(image, 0xbf, eot_main, 64, 64, constant,
                                true) ||
          memcmp(image, saved, sizeof(saved)) != 0)
         return fprintf(stderr, "CODE block fail-closed mutation\n"), 1;
   }

   /* Overlapping image/main/constant_program geometries: forward overlap,
    * exact in-place, backward overlap, constant_program inside image, and
    * constant_program == main must all match the non-overlapping reference. */
   {
      uint8_t custom_const[AGX3_CONTAINER_CONSTANT_PROGRAM_SIZE];
      for (unsigned i = 0; i < sizeof(custom_const); ++i)
         custom_const[i] = (uint8_t)(0x80u + i);

      uint8_t ref[0x100], ref_default[0x100], ref_short[0x100];
      if (!agx3_build_code_block(ref, sizeof(ref), eot_main, 64, 128,
                                 custom_const, true) ||
          !agx3_build_code_block(ref_default, sizeof(ref_default), eot_main, 64,
                                 128, NULL, true) ||
          !agx3_build_code_block(ref_short, sizeof(ref_short), eot_main, 63,
                                 128, custom_const, true))
         return fprintf(stderr, "CODE block reference build failed\n"), 1;

      static const size_t main_offsets[] = {0x00, 0x20, 0x40, 0x60, 0x80, 0x90, 0xa0};
      for (size_t i = 0; i < sizeof(main_offsets) / sizeof(main_offsets[0]); ++i) {
         uint8_t buf[0x101];
         memset(buf, 0xa5, sizeof(buf));
         memcpy(buf + main_offsets[i], eot_main, 64);
         if (!agx3_build_code_block(buf, 0x100, buf + main_offsets[i], 64, 128,
                                    custom_const, true) ||
             memcmp(buf, ref, 0x100) != 0 || buf[0x100] != 0xa5)
            return fprintf(stderr, "CODE block main overlap off=0x%zx failed\n",
                           main_offsets[i]), 1;

         memset(buf, 0xa5, sizeof(buf));
         memcpy(buf + main_offsets[i], eot_main, 64);
         if (!agx3_build_code_block(buf, 0x100, buf + main_offsets[i], 64, 128,
                                    NULL, true) ||
             memcmp(buf, ref_default, 0x100) != 0 || buf[0x100] != 0xa5)
            return fprintf(stderr, "CODE block default-const overlap off=0x%zx failed\n",
                           main_offsets[i]), 1;

         /* Non-64B-aligned backward/forward overlap with trailing zero pad. */
         memset(buf, 0xa5, sizeof(buf));
         memcpy(buf + main_offsets[i], eot_main, 63);
         if (!agx3_build_code_block(buf, 0x100, buf + main_offsets[i], 63, 128,
                                    custom_const, true) ||
             memcmp(buf, ref_short, 0x100) != 0 || buf[0x100] != 0xa5)
            return fprintf(stderr, "CODE block short main overlap off=0x%zx failed\n",
                           main_offsets[i]), 1;
      }

      static const size_t const_offsets[] = {0x00, 0x20, 0x40, 0x80, 0xa0};
      for (size_t i = 0; i < sizeof(const_offsets) / sizeof(const_offsets[0]); ++i) {
         uint8_t buf[0x101];
         memset(buf, 0xa5, sizeof(buf));
         memcpy(buf + const_offsets[i], custom_const, sizeof(custom_const));
         if (!agx3_build_code_block(buf, 0x100, eot_main, 64, 128,
                                    buf + const_offsets[i], true) ||
             memcmp(buf, ref, 0x100) != 0 || buf[0x100] != 0xa5)
            return fprintf(stderr, "CODE block const overlap off=0x%zx failed\n",
                           const_offsets[i]), 1;
      }

      /* constant_program == main, both inside image. */
      {
         uint8_t ref_same[0x100], buf[0x101];
         if (!agx3_build_code_block(ref_same, sizeof(ref_same), eot_main, 64,
                                    128, eot_main, true))
            return fprintf(stderr, "CODE block same-src ref failed\n"), 1;
         memset(buf, 0xa5, sizeof(buf));
         memcpy(buf + 0x50, eot_main, 64);
         if (!agx3_build_code_block(buf, 0x100, buf + 0x50, 64, 128, buf + 0x50,
                                    true) ||
             memcmp(buf, ref_same, 0x100) != 0 || buf[0x100] != 0xa5)
            return fprintf(stderr, "CODE block same-src overlap failed\n"), 1;
      }

      /* Adjacent non-overlapping buffers: const immediately before image,
       * main immediately after image. */
      {
         uint8_t arena[64 + 0x100 + 64];
         memset(arena, 0xa5, sizeof(arena));
         memcpy(arena, custom_const, 64);
         memcpy(arena + 64 + 0x100, eot_main, 64);
         if (!agx3_build_code_block(arena + 64, 0x100, arena + 64 + 0x100, 64,
                                    128, arena, true) ||
             memcmp(arena + 64, ref, 0x100) != 0 ||
             memcmp(arena, custom_const, 64) != 0 ||
             memcmp(arena + 64 + 0x100, eot_main, 64) != 0)
            return fprintf(stderr, "CODE block adjacent spans failed\n"), 1;
      }
   }

   /* G18G container lead positive and fail-closed checks. */
   {
      uint8_t g18[AGX3_G18G_CONTAINER_LEAD_SIZE + 1];
      uint8_t saved[AGX3_G18G_CONTAINER_LEAD_SIZE + 1];
      memset(g18, 0xa5, sizeof(g18));
      memcpy(saved, g18, sizeof(saved));
      if (agx3_build_g18g_container_lead(NULL, sizeof(g18)) ||
          agx3_build_g18g_container_lead(g18, AGX3_G18G_CONTAINER_LEAD_SIZE - 1) ||
          memcmp(g18, saved, sizeof(saved)) != 0)
         return fprintf(stderr, "G18G lead fail-closed check failed\n"), 1;
      if (!agx3_build_g18g_container_lead(g18, AGX3_G18G_CONTAINER_LEAD_SIZE) ||
          g18[0] != 0x40 || g18[1] != 0x06 ||
          g18[AGX3_G18G_CONTAINER_LEAD_SIZE] != 0xa5)
         return fprintf(stderr, "G18G lead positive check failed\n"), 1;
   }
   return 0;
}

int
main(void)
{
   uint8_t m5_lead[0x341], previous[0x341];
   memset(m5_lead, 0xa5, sizeof(m5_lead));
   if (!agx3_build_m5_container_lead(m5_lead, sizeof(m5_lead), 1) ||
       memcmp(m5_lead, (uint8_t[]){0x40, 3, 0, 0}, 4) ||
       memcmp(m5_lead + 0x100, m5_lead + 0x200, 0x100) ||
       memcmp(m5_lead + 0x100,
              (uint8_t[]){0x5e,0,0x33,0x0e,0,0,0,0,0,0,6,0,6,0,6,0}, 16) ||
       memcmp(m5_lead + 0x190,
              (uint8_t[]){0x5e,0x40,0x11,0x0e,0,0,0,0,0,0,6,0,6,0,6,0}, 16) ||
       memcmp(m5_lead + 0x1a0,
              (uint8_t[]){7,0,0x10,0x0f,0,0,0x27,0,4,0,0x20,0,0xa5,0x0a,6,0}, 16) ||
       memcmp(m5_lead + 0x1a0, m5_lead + 0x1b0, 16) ||
       m5_lead[0x340] != 0xa5)
      return fprintf(stderr, "M5 container lead mismatch\n"), 1;
   memcpy(previous, m5_lead, sizeof(previous));
   if (agx3_build_m5_container_lead(m5_lead, 0x33f, 1) ||
       agx3_build_m5_container_lead(NULL, sizeof(m5_lead), 1) ||
       memcmp(previous, m5_lead, sizeof(previous)))
      return fprintf(stderr, "M5 container bounds mismatch\n"), 1;

   /* Cluster counts >= 86 have lead sizes > UINT16_MAX (86 * 0x300 + 0x40 =
    * 0x10240); the 32-bit LE size header must preserve bytes 2..3. */
   const unsigned wide_clusters = 86;
   const size_t wide_size = (size_t)wide_clusters * 0x300u + 0x40u;
   uint8_t *wide_lead = malloc(wide_size + 1);
   if (!wide_lead)
      return fprintf(stderr, "M5 wide lead alloc failed\n"), 1;
   memset(wide_lead, 0xa5, wide_size + 1);
   const bool wide_ok =
      !agx3_build_m5_container_lead(wide_lead, wide_size - 1, wide_clusters) &&
      agx3_build_m5_container_lead(wide_lead, wide_size + 1, wide_clusters) &&
      !memcmp(wide_lead, (uint8_t[]){0x40, 0x02, 0x01, 0x00}, 4) &&
      !memcmp(wide_lead + agx3_m5_container_group_offset(wide_clusters, false),
              m5_lead + 0x100, 0x100) &&
      !memcmp(wide_lead + agx3_m5_container_group_offset(wide_clusters, true) +
                 (size_t)(wide_clusters - 1) * 0x100u,
              m5_lead + 0x100, 0x100) &&
      wide_lead[wide_size] == 0xa5;
   free(wide_lead);
   if (!wide_ok)
      return fprintf(stderr, "M5 wide container lead mismatch\n"), 1;

   /* Apple Metal 32023.917, applegpu_g17p, one device-buffer float2 load and
    * one position output.  The nested vertex __TEXT,__text starts with this
    * exact pre-entry program and puts its main entry at +0x40. */
   static const uint8_t vertex_compute_prefix[] = {
      0x03, 0x00, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00,
      0x60, 0x00, 0x0e, 0x00, 0x00, 0x00,
   };

   /* The matched constant-colour/no-varying fragment object instead has a
    * bare stop followed by the same 0x0006 fill up to its +0x40 main entry. */
   static const uint8_t fragment_prefix[] = {
      0x0e, 0x00, 0x00, 0x00,
   };

   /* Fresh G17P Metal pipelines using either implicit or explicit texture
    * sampling carry this exact COPY.ep1 self-copy before END.  The matching
    * interpolated-colour and derivative-only pipelines retain bare END, so
    * this is selected from the compiled SMP instruction, not FS stage alone. */
   static const uint8_t sampled_fragment_prefix[] = {
      0x03, 0x00, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00,
      0x20, 0x00, 0x0e, 0x00, 0x00, 0x00,
   };

   return check_program("vertex/compute", false, false, vertex_compute_prefix,
                        sizeof(vertex_compute_prefix)) ||
          check_program("fragment", true, false, fragment_prefix,
                        sizeof(fragment_prefix)) ||
          check_program("sampled fragment", true, true,
                        sampled_fragment_prefix,
                        sizeof(sampled_fragment_prefix)) ||
          check_auxiliary_block();
}
