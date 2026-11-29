/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The M5 intersector SCS layout helpers agree with the kernel's
 * ScratchRequest: section ends, the 24-bit driver-end limit and the packed
 * field positions.
 */
#include <assert.h>
#include <stdio.h>

#include "hk_m5_rt.h"

int
main(void)
{
   const struct hk_m5_rt_layout l = {
      .cliques = 96, .depth = 64, .levels = 1, .user_B = 0, .driver_B = 128,
   };
   const uint64_t packed = hk_m5_rt_pack_layout(&l);
   assert(packed == UINT64_C(0x0080000060010040));
   uint32_t stacks, driver, total;
   assert(hk_m5_rt_layout_ends(packed, &stacks, &driver, &total));
   assert(stacks == 0x68000u + 3072u * 64u * 8u);
   assert(driver == stacks + 3072u * 128u);
   assert(total == driver + 96u * 256u);

   /* Two or more levels keep one extra level record per clique. */
   const struct hk_m5_rt_layout l2 = {
      .cliques = 4, .depth = 8, .levels = 2, .user_B = 16, .driver_B = 32,
   };
   assert(hk_m5_rt_layout_ends(hk_m5_rt_pack_layout(&l2), &stacks, &driver,
                               &total));
   assert(total == driver + 4u * 256u * 3u + 128u * 16u);

   /* The kernel refuses a driver end past 24 bits, and no cliques at all
    * means no SCS. */
   const struct hk_m5_rt_layout big = {
      .cliques = 255, .depth = 4096, .levels = 1, .driver_B = 0,
   };
   assert(!hk_m5_rt_layout_ends(hk_m5_rt_pack_layout(&big), &stacks, &driver,
                                &total));
   const struct hk_m5_rt_layout none = {.depth = 8};
   assert(!hk_m5_rt_layout_ends(hk_m5_rt_pack_layout(&none), &stacks, &driver,
                                &total));
   printf("ok\n");
   return 0;
}
