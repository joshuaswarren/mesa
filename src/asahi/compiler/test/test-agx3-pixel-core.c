/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Byte-exact replay of Apple's own pixwait / pixrel encodings.
 *
 * Every expected byte string below was decoded out of Apple's offline
 * translator output for the fragment probe corpus
 * (research/gpu/isa-re/gen-x/tileops/corpus/tile{1,2,3,4}), AGX3b from the
 * g15g + g16g targets (identical) and AGX3c from g17s. If this core ever
 * stops reproducing them it is emitting something Apple never emitted.
 */

#include "agx3_pixel_core.h"

#include <stdio.h>
#include <string.h>

static unsigned failures;
static unsigned checks;

static void
expect(const char *what, bool ok, const uint8_t *bytes, const uint8_t *len,
       const char *expected_hex)
{
   char got[2 * AGX3_PIXEL_MAX_LENGTH + 1] = {0};

   checks++;

   if (!ok) {
      fprintf(stderr, "%s: refused\n", what);
      failures++;
      return;
   }

   for (unsigned i = 0; i < *len; ++i)
      snprintf(got + 2 * i, 3, "%02x", bytes[i]);

   if (strcmp(got, expected_hex) != 0) {
      fprintf(stderr, "%s: got %s, expected %s\n", what, got, expected_hex);
      failures++;
   }
}

static void
expect_refused(const char *what, bool ok)
{
   checks++;
   if (ok) {
      fprintf(stderr, "%s: accepted, expected refusal\n", what);
      failures++;
   }
}

int
main(void)
{
   uint8_t b[AGX3_PIXEL_MAX_LENGTH];
   uint8_t len;

   expect("AGX3b colour entry",
          agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3B, b, &len), b, &len,
          "870254000600");
   expect("M5 native colour entry",
          agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3C, b, &len), b, &len,
          "073000050000");
   expect_refused("AGX2 colour entry",
                  agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX2, b, &len));

   /* metal-nt -arch applegpu_g17p fragment storing the result of
    * atomic_fetch_add_explicit(): class 4 without the colour selector
    * before the atomic, a barrier after its reload. */
   expect("AGX3b returning-atomic class",
          agx3_pixel_atomic_acquire(AGX_ISA_ENCODING_AGX3B, b, &len), b, &len,
          "870254040000");
   expect("AGX3b returning-atomic barrier",
          agx3_pixel_atomic_barrier(AGX_ISA_ENCODING_AGX3B, b, &len), b, &len,
          "070454c40800");
   expect_refused("AGX3c returning-atomic barrier",
                  agx3_pixel_atomic_barrier(AGX_ISA_ENCODING_AGX3C, b, &len));

   /* Native multi-RT shaders allocate two pixel classes per tile partition.
    * Prove the architectural mapping independently of any workload layout. */
   static const struct {
      uint32_t read, write, combined;
   } partitions[] = {
      {8, 4, 12}, {32, 16, 48}, {128, 64, 192},
   };
   for (unsigned i = 0; i < sizeof(partitions) / sizeof(partitions[0]); ++i) {
      uint32_t read = 0, write = 0, combined = 0;
      if (!agx3_pixel_colour_partition_classes(i, &read, &write, &combined) ||
          read != partitions[i].read || write != partitions[i].write ||
          combined != partitions[i].combined) {
         fprintf(stderr, "FAIL colour partition %u classes\n", i);
         failures++;
      }
   }
   {
      uint32_t read = 0, write = 0, combined = 0;
      if (agx3_pixel_colour_partition_classes(3, &read, &write, &combined)) {
         fprintf(stderr, "FAIL unwitnessed colour partition accepted\n");
         failures++;
      }
   }

   /* AGX3b pixwait: the writeout mask passes straight through, and f34
    * separates the colour classes from the depth/coverage class. */
   static const struct {
      uint32_t writeout;
      const char *hex;
   } b_wait[] = {
      {1, "870254010000"},   {4, "870254040800"},   {8, "870254080800"},
      {12, "8702540c0800"},  {16, "870254100800"},  {32, "870254200800"},
      {48, "870254300800"},  {60, "8702543c0800"},  {64, "870254400800"},
      {128, "870254800800"}, {192, "870254c00800"},
      /* Every class of partitions 0..2 at once: 2x/4x store-only fragments
       * of three to eight targets. */
      {252, "870254fc0800"},
   };

   for (unsigned i = 0; i < sizeof(b_wait) / sizeof(b_wait[0]); ++i) {
      const bool ok = agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B,
                                      b_wait[i].writeout, 0, b, &len);
      expect("AGX3b pixwait", ok, b, &len, b_wait[i].hex);
   }

   /* AGX3b pixwait carrying scoreboard waits on slots 1 and 2. */
   expect("AGX3b pixwait wait{1,2}",
          agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B, 1, 0x3, b, &len), b, &len,
          "873254010000");

   /* AGX3b pixrel: descriptor = (last ? 0x200 : 0) | writeout. */
   static const struct {
      uint32_t writeout;
      bool last;
      const char *hex;
   } b_rel[] = {
      {1, false, "070254010000"},  {48, false, "070254300000"},
      {192, false, "070254c00000"}, {0, true, "070254000200"},
      {1, true, "070254010200"},   {12, true, "0702540c0200"},
      {48, true, "070254300200"},  {60, true, "0702543c0200"},
      {192, true, "070254c00200"}, {252, true, "070254fc0200"},
   };

   for (unsigned i = 0; i < sizeof(b_rel) / sizeof(b_rel[0]); ++i) {
      const bool ok =
         agx3_pixel_release(AGX_ISA_ENCODING_AGX3B, b_rel[i].writeout,
                            b_rel[i].last, 0, b, &len);
      expect("AGX3b pixrel", ok, b, &len, b_rel[i].hex);
   }

   /* AGX3c pixwait / pixrel, same roles over the wider encoding. */
   static const struct {
      uint32_t writeout;
      const char *hex;
   } c_wait[] = {
      {4, "274000050000"},
      {12, "674000050000"},
      {16, "874000050000"},
      {48, "874100050000"},
   };

   for (unsigned i = 0; i < sizeof(c_wait) / sizeof(c_wait[0]); ++i) {
      const bool ok = agx3_pixel_wait(AGX_ISA_ENCODING_AGX3C,
                                      c_wait[i].writeout, 0, b, &len);
      expect("AGX3c pixwait", ok, b, &len, c_wait[i].hex);
   }

   static const struct {
      uint32_t writeout;
      bool last;
      const char *hex;
   } c_rel[] = {
      {12, true, "671000040000"},
      {1, false, "0f0000040000"},
      {48, false, "870100040000"},
      {192, false, "070600040000"},
   };

   for (unsigned i = 0; i < sizeof(c_rel) / sizeof(c_rel[0]); ++i) {
      const bool ok =
         agx3_pixel_release(AGX_ISA_ENCODING_AGX3C, c_rel[i].writeout,
                            c_rel[i].last, 0, b, &len);
      expect("AGX3c pixrel", ok, b, &len, c_rel[i].hex);
   }

   /* Fail-closed: unwitnessed masks, the f15-gated entry form, out-of-range
    * scoreboard slots, and AGX2 all stay refused. */
   expect_refused("pixwait writeout 2",
                  agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B, 2, 0, b, &len));
   expect_refused("pixwait writeout 0",
                  agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B, 0, 0, b, &len));
   expect_refused("pixwait entry gate 512",
                  agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B, 512, 0, b, &len));
   expect_refused("pixwait slot 7 on AGX3b",
                  agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B, 1, 0x40, b, &len));
   expect_refused("pixwait on AGX2",
                  agx3_pixel_wait(AGX_ISA_ENCODING_AGX2, 1, 0, b, &len));
   expect_refused("pixrel writeout 4",
                  agx3_pixel_release(AGX_ISA_ENCODING_AGX3B, 4, false, 0, b,
                                     &len));
   expect_refused("pixrel on AGX2", agx3_pixel_release(AGX_ISA_ENCODING_AGX2,
                                                       1, false, 0, b, &len));

   /* AGX3c zs-unreleased colour entry positive and negative controls. */
   expect("AGX3c zs-unreleased colour entry",
          agx3_pixel_colour_entry_zs_unreleased(AGX_ISA_ENCODING_AGX3C, b,
                                                &len),
          b, &len, "077000050000");
   expect_refused("AGX3b zs-unreleased colour entry",
                  agx3_pixel_colour_entry_zs_unreleased(AGX_ISA_ENCODING_AGX3B,
                                                        b, &len));

   /* Adjacent non-overlapping out/len positive controls (len immediately
    * before and immediately after out[AGX3_PIXEL_MAX_LENGTH]). */
   {
      struct {
         uint8_t len_before;
         uint8_t out[AGX3_PIXEL_MAX_LENGTH];
         uint8_t len_after;
      } adj;
      memset(&adj, 0x5a, sizeof(adj));
      expect("adjacent len before out",
             agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3B, adj.out,
                                     &adj.len_before),
             adj.out, &adj.len_before, "870254000600");
      checks++;
      if (adj.len_after != 0x5a) {
         fprintf(stderr, "adjacent len before out: clobbered trailing byte\n");
         failures++;
      }

      memset(&adj, 0x5a, sizeof(adj));
      expect("adjacent len after out",
             agx3_pixel_wait(AGX_ISA_ENCODING_AGX3C, 12, 0, adj.out,
                             &adj.len_after),
             adj.out, &adj.len_after, "674000050000");
      checks++;
      if (adj.len_before != 0x5a) {
         fprintf(stderr, "adjacent len after out: clobbered leading byte\n");
         failures++;
      }
   }

   /* Overlapping out/len must fail closed without mutating either pointer
    * across all six encoders and every byte offset in out[0..5]. */
   {
      const uint8_t sentinel[AGX3_PIXEL_MAX_LENGTH] = {
         0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
      };
      for (unsigned k = 0; k < AGX3_PIXEL_MAX_LENGTH; ++k) {
         uint8_t buf[AGX3_PIXEL_MAX_LENGTH];

         memcpy(buf, sentinel, sizeof(buf));
         checks++;
         if (agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3B, buf, &buf[k]) ||
             memcmp(buf, sentinel, sizeof(buf)) != 0) {
            fprintf(stderr, "colour_entry overlap k=%u failed\n", k);
            failures++;
         }

         memcpy(buf, sentinel, sizeof(buf));
         checks++;
         if (agx3_pixel_colour_entry_zs_unreleased(AGX_ISA_ENCODING_AGX3C, buf,
                                                   &buf[k]) ||
             memcmp(buf, sentinel, sizeof(buf)) != 0) {
            fprintf(stderr, "colour_entry_zs_unreleased overlap k=%u failed\n",
                    k);
            failures++;
         }

         memcpy(buf, sentinel, sizeof(buf));
         checks++;
         if (agx3_pixel_atomic_acquire(AGX_ISA_ENCODING_AGX3B, buf, &buf[k]) ||
             memcmp(buf, sentinel, sizeof(buf)) != 0) {
            fprintf(stderr, "atomic_acquire overlap k=%u failed\n", k);
            failures++;
         }

         memcpy(buf, sentinel, sizeof(buf));
         checks++;
         if (agx3_pixel_atomic_barrier(AGX_ISA_ENCODING_AGX3B, buf, &buf[k]) ||
             memcmp(buf, sentinel, sizeof(buf)) != 0) {
            fprintf(stderr, "atomic_barrier overlap k=%u failed\n", k);
            failures++;
         }

         memcpy(buf, sentinel, sizeof(buf));
         checks++;
         if (agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B, 12, 0, buf, &buf[k]) ||
             memcmp(buf, sentinel, sizeof(buf)) != 0) {
            fprintf(stderr, "pixwait overlap k=%u failed\n", k);
            failures++;
         }

         memcpy(buf, sentinel, sizeof(buf));
         checks++;
         if (agx3_pixel_release(AGX_ISA_ENCODING_AGX3B, 12, true, 0, buf,
                                &buf[k]) ||
             memcmp(buf, sentinel, sizeof(buf)) != 0) {
            fprintf(stderr, "pixrel overlap k=%u failed\n", k);
            failures++;
         }
      }

      /* NULL out or len must fail closed without mutating the non-NULL peer. */
      uint8_t buf[AGX3_PIXEL_MAX_LENGTH];
      uint8_t l = 0x77;
      memcpy(buf, sentinel, sizeof(buf));
      expect_refused("colour_entry NULL len",
                     agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3B, buf,
                                             NULL));
      expect_refused("colour_entry NULL out",
                     agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3B, NULL, &l));
      expect_refused("zs_unreleased NULL len",
                     agx3_pixel_colour_entry_zs_unreleased(
                        AGX_ISA_ENCODING_AGX3C, buf, NULL));
      expect_refused("atomic_acquire NULL out",
                     agx3_pixel_atomic_acquire(AGX_ISA_ENCODING_AGX3B, NULL,
                                               &l));
      expect_refused("atomic_barrier NULL len",
                     agx3_pixel_atomic_barrier(AGX_ISA_ENCODING_AGX3B, buf,
                                               NULL));
      expect_refused("pixwait NULL out",
                     agx3_pixel_wait(AGX_ISA_ENCODING_AGX3B, 12, 0, NULL, &l));
      expect_refused("pixrel NULL len",
                     agx3_pixel_release(AGX_ISA_ENCODING_AGX3B, 12, true, 0,
                                        buf, NULL));
      checks++;
      if (memcmp(buf, sentinel, sizeof(buf)) != 0 || l != 0x77) {
         fprintf(stderr, "NULL out/len mutated non-NULL peer\n");
         failures++;
      }
   }

   /* Partition-class output aliasing and NULL checks must fail without
    * mutating any output. */
   {
      uint32_t a = 0x11111111u, c = 0x22222222u;
      checks++;
      if (agx3_pixel_colour_partition_classes(0, &a, &a, &c) ||
          a != 0x11111111u || c != 0x22222222u) {
         fprintf(stderr, "partition_classes read==write failed\n");
         failures++;
      }
      checks++;
      if (agx3_pixel_colour_partition_classes(1, &a, &c, &a) ||
          a != 0x11111111u || c != 0x22222222u) {
         fprintf(stderr, "partition_classes read==combined failed\n");
         failures++;
      }
      checks++;
      if (agx3_pixel_colour_partition_classes(2, &a, &c, &c) ||
          a != 0x11111111u || c != 0x22222222u) {
         fprintf(stderr, "partition_classes write==combined failed\n");
         failures++;
      }
      checks++;
      if (agx3_pixel_colour_partition_classes(0, &a, &a, &a) ||
          a != 0x11111111u) {
         fprintf(stderr, "partition_classes all-aliased failed\n");
         failures++;
      }
      checks++;
      if (agx3_pixel_colour_partition_classes(0, NULL, &a, &c) ||
          agx3_pixel_colour_partition_classes(0, &a, NULL, &c) ||
          agx3_pixel_colour_partition_classes(0, &a, &c, NULL) ||
          a != 0x11111111u || c != 0x22222222u) {
         fprintf(stderr, "partition_classes NULL output failed\n");
         failures++;
      }
   }

   if (failures) {
      fprintf(stderr, "agx3_pixel_core: %u/%u checks failed\n", failures,
              checks);
      return 1;
   }

   printf("agx3_pixel_core: all %u checks passed\n", checks);
   return 0;
}
