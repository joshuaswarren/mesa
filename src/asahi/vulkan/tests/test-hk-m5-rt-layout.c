/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The M5 intersector SCS layout helpers agree with the kernel's
 * ScratchRequest: section ends, the 24-bit driver-end limit and the packed
 * field positions.
 */
#include <stdio.h>
#include <stdlib.h>

#include "agx_compile.h"
#include "hk_m5_rt.h"

#define CHECK(cond)                                                               do {                                                                              if (!(cond)) {                                                                    fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,                      #cond);                                                                return 1;                                                                   }                                                                           } while (0)

int
main(void)
{
   /* Shipped M5 layout: 28 cliques (896 thread slots), depth 232, 1 level,
    * 512 B driver payload. Verify it stays within the occupancy ceiling. */
   CHECK(HK_M5_RT_SHIPPED_CLIQUES == 28u);
   CHECK(HK_M5_RT_SHIPPED_CLIQUES * 32u <=
         agx_occupancy_for_register_count(1).max_threads);
   const struct hk_m5_rt_layout shipped = {
      .cliques = HK_M5_RT_SHIPPED_CLIQUES,
      .depth = 232,
      .levels = 1,
      .user_B = 0,
      .driver_B = HK_M5_RT_S10_STRIDE_B,
   };
   const uint64_t shipped_packed = hk_m5_rt_pack_layout(&shipped);
   CHECK(shipped_packed == UINT64_C(0x020000001c0100e8));
   uint32_t stacks, driver, total;
   CHECK(hk_m5_rt_layout_ends(shipped_packed, &stacks, &driver, &total));
   CHECK(stacks == 0x68000u + HK_M5_RT_SHIPPED_CLIQUES * 32u * 232u * 8u);
   CHECK(driver == stacks + HK_M5_RT_SHIPPED_CLIQUES * 32u * 512u);
   CHECK(driver <= 0xffffffu);
   CHECK(total == driver + HK_M5_RT_SHIPPED_CLIQUES * 256u);

   const struct hk_m5_rt_layout l = {
      .cliques = 96, .depth = 64, .levels = 1, .user_B = 0, .driver_B = 128,
   };
   const uint64_t packed = hk_m5_rt_pack_layout(&l);
   CHECK(packed == UINT64_C(0x0080000060010040));
   CHECK(hk_m5_rt_layout_ends(packed, &stacks, &driver, &total));
   CHECK(stacks == 0x68000u + 3072u * 64u * 8u);
   CHECK(driver == stacks + 3072u * 128u);
   CHECK(total == driver + 96u * 256u);

   /* Two or more levels keep one extra level record per clique. */
   const struct hk_m5_rt_layout l2 = {
      .cliques = 4, .depth = 8, .levels = 2, .user_B = 16, .driver_B = 32,
   };
   CHECK(hk_m5_rt_layout_ends(hk_m5_rt_pack_layout(&l2), &stacks, &driver,
                              &total));
   CHECK(total == driver + 4u * 256u * 3u + 128u * 16u);

   /* The kernel refuses a driver end past 24 bits, and no cliques at all
    * means no SCS. */
   const struct hk_m5_rt_layout big = {
      .cliques = 255, .depth = 4096, .levels = 1, .driver_B = 0,
   };
   CHECK(!hk_m5_rt_layout_ends(hk_m5_rt_pack_layout(&big), &stacks, &driver,
                               &total));
   const struct hk_m5_rt_layout none = {.depth = 8};
   CHECK(!hk_m5_rt_layout_ends(hk_m5_rt_pack_layout(&none), &stacks, &driver,
                               &total));
   printf("ok\n");
   return 0;
}
