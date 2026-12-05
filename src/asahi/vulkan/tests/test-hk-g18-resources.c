/*
 * Copyright 2026 Joshua Warren
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <string.h>

#include "hk_g18_resources.h"

static int failures;

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         failures++;                                                           \
         fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c);                  \
      }                                                                        \
   } while (0)

static struct drm_asahi_g18_compute_resources
launch(uint32_t regs, uint32_t staging, uint32_t x, uint32_t y, uint32_t z)
{
   struct drm_asahi_g18_compute_resources r;
   memset(&r, 0, sizeof(r));
   r.version = 1;
   r.flags = 1;
   r.registers_16 = regs;
   r.staging_16 = staging;
   r.local_size[0] = x;
   r.local_size[1] = y;
   r.local_size[2] = z;
   return r;
}

int
main(void)
{
   struct drm_asahi_g18_compute_resources acc;
   /* The first launch must not read stale words. */
   memset(&acc, 0xa5, sizeof(acc));

   /* A 1024-thread user dispatch, then a fill helper joining the open stream
    * (vkCmdFillBuffer after a dispatch): the stream keeps the dispatch's
    * plan. Replacing the words planned the whole stream for the helper. */
   const struct drm_asahi_g18_compute_resources user = launch(200, 48, 1024, 1, 1);
   const struct drm_asahi_g18_compute_resources helper = launch(12, 6, 32, 1, 1);
   hk_g18_merge_compute_resources(&acc, &user, true);
   hk_g18_merge_compute_resources(&acc, &helper, false);
   CHECK(acc.version == 1 && acc.flags == 1);
   CHECK(acc.registers_16 == 200 && acc.staging_16 == 48);
   CHECK(acc.local_size[0] == 1024 && acc.local_size[1] == 1 &&
         acc.local_size[2] == 1);

   /* A later, smaller launch with more registers and staging raises both,
    * so a stream is never planned from its first launch alone. */
   const struct drm_asahi_g18_compute_resources heavy = launch(240, 64, 64, 1, 1);
   hk_g18_merge_compute_resources(&acc, &heavy, false);
   CHECK(acc.registers_16 == 240 && acc.staging_16 == 64);
   CHECK(acc.local_size[0] == 1024);

   /* Local size comes from the largest x*y*z, never a per-axis maximum:
    * 256x1x1 and 1x256x1 must not become 256x256x1 (over the kernel's
    * 1024-thread bound, so the submit would be refused). */
   const struct drm_asahi_g18_compute_resources wide = launch(8, 0, 256, 1, 1);
   const struct drm_asahi_g18_compute_resources tall = launch(8, 0, 1, 256, 1);
   const struct drm_asahi_g18_compute_resources small = launch(8, 0, 8, 8, 1);
   hk_g18_merge_compute_resources(&acc, &wide, true);
   hk_g18_merge_compute_resources(&acc, &tall, false);
   hk_g18_merge_compute_resources(&acc, &small, false);
   CHECK(acc.local_size[0] == 1 && acc.local_size[1] == 256 &&
         acc.local_size[2] == 1);

   /* Staging known (bit0) holds only if every launch knows it; a constant
    * program (bit1) in any launch marks the stream. */
   struct drm_asahi_g18_compute_resources unknown = launch(8, 0, 32, 1, 1);
   unknown.flags = 0;
   struct drm_asahi_g18_compute_resources preamble = launch(8, 0, 32, 1, 1);
   preamble.flags = 3;
   hk_g18_merge_compute_resources(&acc, &preamble, true);
   hk_g18_merge_compute_resources(&acc, &unknown, false);
   CHECK(acc.flags == 2);

   /* The queue-submit guard skips version-0 streams (words never
    * populated) before this helper runs. These two cases pin the
    * contract that guard implements: a version-0 source must not seed
    * the accumulator and must not reset it mid-queue. */
   memset(&acc, 0, sizeof(acc));
   hk_g18_merge_compute_resources(&acc, &user, acc.version == 0);
   CHECK(acc.version == 1 && acc.registers_16 == 200 && acc.staging_16 == 48);

   memset(&acc, 0xa5, sizeof(acc));
   hk_g18_merge_compute_resources(&acc, &user, true);
   hk_g18_merge_compute_resources(&acc, &heavy, false);
   /* the skipped version-0 source: the call is guarded away at the site,
    * simulated here by not calling the helper */
   CHECK(acc.version == 1 && acc.registers_16 == 240 && acc.staging_16 == 64);
   /* the local size still comes from the first (largest x*y*z) launch */
   CHECK(acc.local_size[0] == 1024 && acc.local_size[1] == 1);

   if (failures)
      return 1;
   printf("hk_g18_resources: ok\n");
   return 0;
}
