/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The M5 intersector SCS layout helpers agree with the kernel's
 * ScratchRequest: section ends, the 24-bit driver-end limit and the packed
 * field positions.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_compile.h"
#include "hk_m5_rt.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #cond);                                                       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static int
check_m5_rt_layout_pack_overflow(void)
{
   /* Out-of-range fields must NOT silently truncate into valid-looking packed
    * layouts (e.g. cliques=257 -> 1 or depth=0x10008 -> 8). */
   const struct hk_m5_rt_layout bad_layouts[] = {
      {.cliques = 256, .depth = 8, .levels = 1, .user_B = 0, .driver_B = 32},
      {.cliques = 257, .depth = 8, .levels = 1, .user_B = 0, .driver_B = 32},
      {.cliques = 4, .depth = 0x10008, .levels = 1, .user_B = 0, .driver_B = 32},
      {.cliques = 4, .depth = 8, .levels = 0x101, .user_B = 0, .driver_B = 32},
      {.cliques = 4, .depth = 8, .levels = 1, .user_B = 0x10010, .driver_B = 32},
      {.cliques = 4, .depth = 8, .levels = 1, .user_B = 0, .driver_B = 0x10020},
      {.cliques = 0, .depth = 8, .levels = 1, .user_B = 0, .driver_B = 32},
   };
   uint32_t stacks = 0xdead0001u, driver = 0xdead0002u, total = 0xdead0003u;
   for (unsigned i = 0; i < sizeof(bad_layouts) / sizeof(bad_layouts[0]); ++i) {
      const uint64_t packed = hk_m5_rt_pack_layout(&bad_layouts[i]);
      CHECK(packed == 0);
      CHECK(!hk_m5_rt_layout_ends(packed, &stacks, &driver, &total));
      CHECK(stacks == 0xdead0001u && driver == 0xdead0002u &&
            total == 0xdead0003u);
   }

   /* Window threads must reject clique counts exceeding the 8-bit field or
    * overflowing uint32_t multiplication. */
   struct hk_m5_rt rt = {.enabled = true, .layout = {.cliques = 0x08000001u}};
   CHECK(hk_m5_rt_window_threads(&rt) == 0);
   rt.layout.cliques = 256u;
   CHECK(hk_m5_rt_window_threads(&rt) == 0);

   /* Positive boundary controls: max valid 8-bit/16-bit fields within the
    * 24-bit driver-end limit must pack and decode cleanly. */
   const struct hk_m5_rt_layout max_cliques = {
      .cliques = 255, .depth = 240, .levels = 255, .user_B = 65535, .driver_B = 10,
   };
   const uint64_t packed_mc = hk_m5_rt_pack_layout(&max_cliques);
   CHECK(packed_mc != 0);
   CHECK(hk_m5_rt_layout_ends(packed_mc, &stacks, &driver, &total));
   CHECK(stacks == 0x68000u + 255u * 32u * 240u * 8u);
   CHECK(driver == stacks + 255u * 32u * 10u);
   CHECK(driver <= 0xffffffu);
   CHECK(total == driver + 255u * 256u * 256u + 255u * 32u * 65535u);

   const struct hk_m5_rt_layout max_driver_b = {
      .cliques = 1, .depth = 50000, .levels = 255, .user_B = 65535, .driver_B = 65535,
   };
   const uint64_t packed_md = hk_m5_rt_pack_layout(&max_driver_b);
   CHECK(packed_md != 0);
   CHECK(hk_m5_rt_layout_ends(packed_md, &stacks, &driver, &total));
   CHECK(driver <= 0xffffffu);

   rt.layout.cliques = 255u;
   CHECK(hk_m5_rt_window_threads(&rt) == 255u * 32u);
   rt.enabled = false;
   CHECK(hk_m5_rt_window_threads(&rt) == 0);
   return 0;
}

static int
check_m5_rt_layout_nulls(void)
{
   const struct hk_m5_rt_layout *volatile null_layout = NULL;
   const struct hk_m5_rt *volatile null_rt = NULL;
   uint32_t *volatile null_u32 = NULL;

   CHECK(hk_m5_rt_pack_layout(null_layout) == 0);
   CHECK(hk_m5_rt_window_threads(null_rt) == 0);

   const struct hk_m5_rt_layout valid = {
      .cliques = 4, .depth = 8, .levels = 2, .user_B = 16, .driver_B = 32,
   };
   const uint64_t packed = hk_m5_rt_pack_layout(&valid);
   CHECK(packed != 0);

   /* Optional NULL outputs must succeed without crashing. */
   CHECK(hk_m5_rt_layout_ends(packed, null_u32, null_u32, null_u32));
   uint32_t stacks = 0, driver = 0, total = 0;
   CHECK(hk_m5_rt_layout_ends(packed, &stacks, null_u32, null_u32));
   CHECK(stacks == 0x68000u + 4u * 32u * 8u * 8u);
   CHECK(hk_m5_rt_layout_ends(packed, null_u32, &driver, null_u32));
   CHECK(driver == stacks + 4u * 32u * 32u);
   CHECK(hk_m5_rt_layout_ends(packed, null_u32, null_u32, &total));
   CHECK(total == driver + 4u * 256u * 3u + 128u * 16u);

   /* Invalid layout with NULL/non-NULL outputs must fail without mutating. */
   uint32_t sentinel = 0x12345678u;
   CHECK(!hk_m5_rt_layout_ends(0, &sentinel, null_u32, null_u32));
   CHECK(sentinel == 0x12345678u);
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "--check-m5-rt-layout-pack-overflow"))
      return check_m5_rt_layout_pack_overflow();
   if (argc > 1 && !strcmp(argv[1], "--check-m5-rt-layout-nulls"))
      return check_m5_rt_layout_nulls();
   /* Shipped M5 layout: 40 cliques (1280 thread slots), depth 232, 1 level,
    * 128 B driver payload. Verify it covers the full 1024-thread workgroup
    * occupancy ceiling, stays within the 12-bit Stage-B ray_id cap (128
    * cliques = 4096 threads), and stays within the 24-bit driver-end limit. */
   CHECK(HK_M5_RT_SHIPPED_CLIQUES == 40u);
   CHECK(HK_M5_RT_SHIPPED_CLIQUES * 32u >=
         agx_occupancy_for_register_count(1).max_threads);
   CHECK(HK_M5_RT_SHIPPED_CLIQUES <= 128u);
   const struct hk_m5_rt_layout shipped = {
      .cliques = HK_M5_RT_SHIPPED_CLIQUES,
      .depth = 232,
      .levels = 1,
      .user_B = 0,
      .driver_B = HK_M5_RT_S10_STRIDE_B,
   };
   const uint64_t shipped_packed = hk_m5_rt_pack_layout(&shipped);
   CHECK(shipped_packed == UINT64_C(0x00800000280100e8));
   uint32_t stacks, driver, total;
   CHECK(hk_m5_rt_layout_ends(shipped_packed, &stacks, &driver, &total));
   CHECK(stacks == 0x68000u + HK_M5_RT_SHIPPED_CLIQUES * 32u * 232u * 8u);
   CHECK(driver == stacks + HK_M5_RT_SHIPPED_CLIQUES * 32u * 128u);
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
   if (check_m5_rt_layout_pack_overflow())
      return 1;
   if (check_m5_rt_layout_nulls())
      return 1;
   printf("ok\n");
   return 0;
}
