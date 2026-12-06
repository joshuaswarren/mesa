/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_tile_core.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static unsigned checks;

static bool
all_bytes_eq(const uint8_t *buf, size_t n, uint8_t val)
{
   for (size_t i = 0; i < n; ++i) {
      if (buf[i] != val)
         return false;
   }
   return true;
}

static void
test_positive_controls(void)
{
   /* AGX3B / AGX3C / AGX3D tile store, load, explicit store, lifetime store,
    * mixed load, and pixinfo. */
   {
      uint8_t out[AGX3_TILE_MAX_LENGTH] = {0};
      uint8_t len = 0;

      assert(agx3_tile_store(AGX_ISA_ENCODING_AGX3B, 0, AGX3_TILE_W8, 15, 0,
                             AGX3_TILE_SAMPLE_1X, 0, out, &len));
      assert(len == 12);
      checks++;

      assert(agx3_tile_store(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8, 15, 0,
                             AGX3_TILE_SAMPLE_1X, 0, out, &len));
      assert(len == 14);
      checks++;

#ifdef AGX3_HAVE_AGX3D_TABLE
      assert(agx3_tile_store(AGX_ISA_ENCODING_AGX3D, 0, AGX3_TILE_W8, 15, 0,
                             AGX3_TILE_SAMPLE_1X, 0, out, &len));
      assert(len == 14);
      checks++;
#endif

      assert(agx3_tile_load(AGX_ISA_ENCODING_AGX3B, 0, AGX3_TILE_W32, 6, 15, 16,
                            AGX3_TILE_SAMPLE_1X, 0, true, false, out, &len));
      assert(len == 12);
      checks++;

      assert(agx3_tile_load(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8, 8, 1, 0,
                            AGX3_TILE_SAMPLE_1X, 0, true, true, out, &len));
      assert(len == 14);
      checks++;

      assert(agx3_tile_store_explicit(AGX_ISA_ENCODING_AGX3B, 0, AGX3_TILE_W8,
                                      15, 0, 8, true, out, &len));
      assert(len == 12);
      checks++;

      assert(agx3_tile_store_lifetime(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8,
                                      15, 0, AGX3_TILE_SAMPLE_1X, 0, true, out,
                                      &len));
      assert(len == 14);
      checks++;

      assert(agx3_tile_load_g18_mixed(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W16,
                                      1, 7, 0, AGX3_TILE_SAMPLE_1X, true, true,
                                      out, &len));
      assert(len == 14);
      checks++;

      assert(agx3_pixinfo(AGX_ISA_ENCODING_AGX3B, 2, 1, 6, 0, out, &len));
      assert(len == 14);
      checks++;
   }

   /* Block store compute across all three index kinds. */
   {
      const enum agx3_block_store_index kinds[3] = {
         AGX3_BLOCK_STORE_INDEX_IMMEDIATE,
         AGX3_BLOCK_STORE_INDEX_UNIFORM,
         AGX3_BLOCK_STORE_INDEX_REGISTER,
      };
      for (unsigned i = 0; i < 3; ++i) {
         const struct agx3_block_store_desc d = {
            .x = 8,
            .y = 10,
            .x_kill = true,
            .y_kill = false,
            .lane_class = 3,
            .base_uniform = 12,
            .index_kind = kinds[i],
            .index = 4,
            .index_kill = kinds[i] == AGX3_BLOCK_STORE_INDEX_REGISTER,
         };
         uint8_t out[AGX3_BLOCK_STORE_MAX_LENGTH] = {0};
         size_t len = 0;
         assert(agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &d, out, &len));
         assert(len == 32);
         checks++;
      }
   }

   /* M5 MRT EOT generator across 1..8 targets. */
   {
      const uint8_t selectors[8] = {
         0x75, 0x15, 0x35, 0x55, 0x95, 0x75, 0x15, 0x35,
      };
      for (unsigned targets = 1; targets <= 8; ++targets) {
         uint8_t out[AGX3_M5_MRT_EOT_MAX_LENGTH] = {0};
         size_t written = 0;
         assert(agx3_m5_mrt_eot_generate_layered(targets, selectors, false,
                                                 true, out, sizeof(out),
                                                 &written));
         assert(written > 0 && written <= sizeof(out));
         checks++;
      }
   }
}

static void
test_block_store_aliasing_and_validation(void)
{
   const struct agx3_block_store_desc valid = {
      .x = 8,
      .y = 10,
      .x_kill = true,
      .y_kill = true,
      .lane_class = 3,
      .base_uniform = 12,
      .index_kind = AGX3_BLOCK_STORE_INDEX_REGISTER,
      .index = 12,
      .index_kill = true,
   };

   uint8_t ref_out[AGX3_BLOCK_STORE_MAX_LENGTH] = {0};
   size_t ref_len = 0;
   assert(agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &valid, ref_out,
                                   &ref_len));
   assert(ref_len == 32);
   checks++;

   /* Negative control 1: out overlapping len must be rejected without
    * mutating *len or overflowing out. */
   {
      union {
         uint8_t out[AGX3_BLOCK_STORE_MAX_LENGTH];
         struct {
            uint64_t pad;
            size_t len;
         } aliased;
      } u;
      memset(&u, 0xa5, sizeof(u));
      u.aliased.len = 0x55;
      assert(!agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &valid, u.out,
                                       &u.aliased.len));
      assert(u.aliased.len == 0x55);
      assert(all_bytes_eq(u.out, 8, 0xa5));
      checks++;
   }

   /* Negative control 2: d aliasing out must still snapshot d and produce
    * identical bytes to the non-aliased reference. */
   {
      union {
         struct agx3_block_store_desc d;
         uint8_t out[AGX3_BLOCK_STORE_MAX_LENGTH];
      } u;
      memset(&u, 0, sizeof(u));
      u.d = valid;
      size_t got_len = 0;
      assert(agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &u.d, u.out,
                                      &got_len));
      assert(got_len == ref_len);
      assert(memcmp(u.out, ref_out, ref_len) == 0);
      checks++;
   }

   /* Negative control 3: index_kill on non-register index kinds must fail
    * without clobbering out or len. */
   {
      const enum agx3_block_store_index non_reg[2] = {
         AGX3_BLOCK_STORE_INDEX_IMMEDIATE,
         AGX3_BLOCK_STORE_INDEX_UNIFORM,
      };
      for (unsigned i = 0; i < 2; ++i) {
         struct agx3_block_store_desc bad = valid;
         bad.index_kind = non_reg[i];
         bad.index = 4;
         bad.index_kill = true;

         uint8_t out[AGX3_BLOCK_STORE_MAX_LENGTH];
         memset(out, 0x5a, sizeof(out));
         size_t len = 99;
         assert(!agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &bad, out,
                                          &len));
         assert(len == 99 && all_bytes_eq(out, sizeof(out), 0x5a));
         checks++;
      }
   }

   /* Negative control 4: invalid index_kind must fail transactionally without
    * partially writing out or resetting len. */
   {
      struct agx3_block_store_desc bad = valid;
      bad.index_kind = (enum agx3_block_store_index)99;
      bad.index_kill = false;

      uint8_t out[AGX3_BLOCK_STORE_MAX_LENGTH];
      memset(out, 0x5a, sizeof(out));
      size_t len = 77;
      assert(!agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &bad, out,
                                       &len));
      assert(len == 77 && all_bytes_eq(out, sizeof(out), 0x5a));
      checks++;
   }

   /* NULL guards. */
   {
      uint8_t out[AGX3_BLOCK_STORE_MAX_LENGTH];
      size_t len = 11;
      assert(!agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, NULL, out, &len));
      assert(len == 11);
      assert(!agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &valid, NULL, &len));
      assert(len == 11);
      assert(!agx3_block_store_compute(AGX_ISA_ENCODING_AGX3B, &valid, out, NULL));
      checks += 3;
   }
}

static void
test_mrt_eot_aliasing_and_guards(void)
{
   const uint8_t selectors[2] = {0x75, 0x15};
   uint8_t ref[AGX3_M5_MRT_EOT_MAX_LENGTH] = {0};
   size_t ref_len = 0;
   assert(agx3_m5_mrt_eot_generate_sample_mask(2, selectors, 0, false, ref,
                                               sizeof(ref), &ref_len));
   assert(ref_len > 0);
   checks++;

   /* Negative control 5: output overlapping written must be rejected without
    * corrupting written or output. */
   {
      union {
         uint8_t out[AGX3_M5_MRT_EOT_MAX_LENGTH];
         size_t written;
      } u;
      memset(&u, 0x5a, sizeof(u));
      u.written = 123;
      assert(!agx3_m5_mrt_eot_generate_sample_mask(2, selectors, 0, false,
                                                   u.out, sizeof(u.out),
                                                   &u.written));
      assert(u.written == 123);
      assert(!agx3_m5_mrt_eot_generate_layered(2, selectors, false, false,
                                               u.out, sizeof(u.out),
                                               &u.written));
      assert(u.written == 123);
      checks += 2;
   }

   /* selectors overlapping output is staged safely and matches reference. */
   {
      uint8_t buf[AGX3_M5_MRT_EOT_MAX_LENGTH];
      memset(buf, 0, sizeof(buf));
      buf[0] = 0x75;
      buf[1] = 0x15;
      size_t got_len = 0;
      assert(agx3_m5_mrt_eot_generate_sample_mask(2, buf, 0, false, buf,
                                                  sizeof(buf), &got_len));
      assert(got_len == ref_len && memcmp(buf, ref, ref_len) == 0);
      checks++;
   }
}

static void
test_single_instr_aliasing_and_sample_guards(void)
{
   /* Negative control 6: len overlapping out[0] or tail out[12] inside the
    * 14-byte AGX3_TILE_MAX_LENGTH buffer must be rejected without clobbering
    * out or len. */
   const size_t offsets[2] = {0, 12};
   for (unsigned i = 0; i < 2; ++i) {
      const size_t off = offsets[i];
      uint8_t out[AGX3_TILE_MAX_LENGTH];

      memset(out, 0x5a, sizeof(out));
      out[off] = 0x33;
      assert(!agx3_tile_store(AGX_ISA_ENCODING_AGX3B, 0, AGX3_TILE_W8, 15, 0,
                              AGX3_TILE_SAMPLE_1X, 0, out, &out[off]));
      assert(out[off] == 0x33 && out[off == 0 ? 1 : 0] == 0x5a);
      checks++;

      memset(out, 0x5a, sizeof(out));
      out[off] = 0x33;
      assert(!agx3_tile_store_explicit(AGX_ISA_ENCODING_AGX3B, 0, AGX3_TILE_W8,
                                       15, 0, 8, true, out, &out[off]));
      assert(out[off] == 0x33 && out[off == 0 ? 1 : 0] == 0x5a);
      checks++;

      memset(out, 0x5a, sizeof(out));
      out[off] = 0x33;
      assert(!agx3_tile_load(AGX_ISA_ENCODING_AGX3B, 0, AGX3_TILE_W32, 6, 15,
                             16, AGX3_TILE_SAMPLE_1X, 0, true, false, out,
                             &out[off]));
      assert(out[off] == 0x33 && out[off == 0 ? 1 : 0] == 0x5a);
      checks++;

      memset(out, 0x5a, sizeof(out));
      out[off] = 0x33;
      assert(!agx3_pixinfo(AGX_ISA_ENCODING_AGX3B, 2, 1, 6, 0, out, &out[off]));
      assert(out[off] == 0x33 && out[off == 0 ? 1 : 0] == 0x5a);
      checks++;

      memset(out, 0x5a, sizeof(out));
      out[off] = 0x33;
      assert(!agx3_tile_store_lifetime(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8,
                                       15, 0, AGX3_TILE_SAMPLE_1X, 0, true, out,
                                       &out[off]));
      assert(out[off] == 0x33 && out[off == 0 ? 1 : 0] == 0x5a);
      checks++;

      memset(out, 0x5a, sizeof(out));
      out[off] = 0x33;
      assert(!agx3_tile_load_g18_mixed(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W16,
                                       1, 7, 0, AGX3_TILE_SAMPLE_1X, true, true,
                                       out, &out[off]));
      assert(out[off] == 0x33 && out[off == 0 ? 1 : 0] == 0x5a);
      checks++;
   }

   /* Negative control 7: immediate sample with g17_register set must be
    * rejected across every tile store/load entry point without clobbering
    * out or len. */
   {
      struct agx3_tile_sample bad = AGX3_TILE_SAMPLE_1X;
      bad.g17_register = true;
      uint8_t out[AGX3_TILE_MAX_LENGTH];
      uint8_t len = 0x44;

      memset(out, 0x5a, sizeof(out));
      assert(!agx3_tile_store(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8, 15, 0,
                              bad, 0, out, &len));
      assert(len == 0x44 && all_bytes_eq(out, sizeof(out), 0x5a));
      checks++;

      assert(!agx3_tile_store_f13(AGX_ISA_ENCODING_AGX3B, 0, AGX3_TILE_W8, 15,
                                  0, bad, 0, false, out, &len));
      assert(len == 0x44 && all_bytes_eq(out, sizeof(out), 0x5a));
      checks++;

      assert(!agx3_tile_load(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8, 8, 1, 0,
                             bad, 0, true, true, out, &len));
      assert(len == 0x44 && all_bytes_eq(out, sizeof(out), 0x5a));
      checks++;

      assert(!agx3_tile_store_lifetime(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8,
                                       15, 0, bad, 0, true, out, &len));
      assert(len == 0x44 && all_bytes_eq(out, sizeof(out), 0x5a));
      checks++;

      assert(!agx3_tile_load_g18_mixed(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W16,
                                       1, 7, 0, bad, true, true, out, &len));
      assert(len == 0x44 && all_bytes_eq(out, sizeof(out), 0x5a));
      checks++;
   }

   /* Transactional error preservation on invalid arguments. */
   {
      uint8_t out[AGX3_TILE_MAX_LENGTH];
      uint8_t len = 0x77;
      memset(out, 0x5a, sizeof(out));
      assert(!agx3_pixinfo(AGX_ISA_ENCODING_AGX3C, 2, 1, 6, 0, out, &len));
      assert(len == 0x77 && all_bytes_eq(out, sizeof(out), 0x5a));
      assert(!agx3_tile_store_explicit(AGX_ISA_ENCODING_AGX3C, 0, AGX3_TILE_W8,
                                       15, 0, 8, true, out, &len));
      assert(len == 0x77 && all_bytes_eq(out, sizeof(out), 0x5a));
      checks += 2;
   }
}

int
main(void)
{
   test_positive_controls();
   test_block_store_aliasing_and_validation();
   test_mrt_eot_aliasing_and_guards();
   test_single_instr_aliasing_and_sample_guards();
   printf("agx3_tile_core: all %u checks passed\n", checks);
   return 0;
}
