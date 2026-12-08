/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "asahi/compiler/agx3_atomic_core.h"

static bool
bytes_all_eq(const uint8_t *buf, size_t n, uint8_t val)
{
   for (size_t i = 0; i < n; ++i) {
      if (buf[i] != val)
         return false;
   }
   return true;
}

static struct agx3_device_atomic_desc
valid_device_desc(enum agx_isa_encoding enc)
{
   return (struct agx3_device_atomic_desc){
      .op = AGX3_ATOMIC_ADD,
      .value = 6,
      .value_kill = true,
      .returns_value = true,
      .result = enc == AGX_ISA_ENCODING_AGX3B ? 6 : 4,
      .slot = 1,
      .base_kind = AGX3_ATOMIC_BASE_REGISTER,
      .base = 8,
      .index_kind = AGX3_ATOMIC_INDEX_REGISTER,
      .index = 12,
      .index_kill = true,
      .index_shift = 2,
   };
}

static struct agx3_local_atomic_desc
valid_local_desc(void)
{
   return (struct agx3_local_atomic_desc){
      .op = AGX3_ATOMIC_ADD,
      .value = 6,
      .value_kill = true,
      .returns_value = true,
      .result = 4,
      .slot = 1,
      .address_kind = AGX3_ATOMIC_INDEX_REGISTER,
      .address = 12,
   };
}

static void
test_null_and_overlapping_outputs(void)
{
   const struct agx3_device_atomic_desc dd =
      valid_device_desc(AGX_ISA_ENCODING_AGX3C);
   const struct agx3_local_atomic_desc ld = valid_local_desc();
   uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
   uint8_t len;

   /* NULL output pointers must fail closed without dereferencing. */
   len = 0x55;
   assert(!agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3C, &dd, NULL, &len));
   assert(len == 0x55);
   assert(!agx3_atomic_encode_local(AGX_ISA_ENCODING_AGX3C, &ld, NULL, &len));
   assert(len == 0x55);
   assert(!agx3_atomic_encode_local_g18g(AGX_ISA_ENCODING_AGX3D, &ld, NULL,
                                         &len));
   assert(len == 0x55);

   memset(out, 0xaa, sizeof(out));
   assert(!agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3C, &dd, out, NULL));
   assert(bytes_all_eq(out, sizeof(out), 0xaa));
   assert(!agx3_atomic_encode_local(AGX_ISA_ENCODING_AGX3C, &ld, out, NULL));
   assert(bytes_all_eq(out, sizeof(out), 0xaa));
   assert(!agx3_atomic_encode_local_g18g(AGX_ISA_ENCODING_AGX3D, &ld, out,
                                         NULL));
   assert(bytes_all_eq(out, sizeof(out), 0xaa));

   /* NULL descriptor must clear non-overlapping out and len. */
   memset(out, 0xaa, sizeof(out));
   len = 0x55;
   assert(!agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3C, NULL, out, &len));
   assert(len == 0 && bytes_all_eq(out, sizeof(out), 0));

   memset(out, 0xaa, sizeof(out));
   len = 0x55;
   assert(!agx3_atomic_encode_local(AGX_ISA_ENCODING_AGX3C, NULL, out, &len));
   assert(len == 0 && bytes_all_eq(out, sizeof(out), 0));

   memset(out, 0xaa, sizeof(out));
   len = 0x55;
   assert(!agx3_atomic_encode_local_g18g(AGX_ISA_ENCODING_AGX3D, NULL, out,
                                         &len));
   assert(len == 0 && bytes_all_eq(out, sizeof(out), 0));

   /* Overlapping out and len must be rejected without mutating out. */
   for (size_t off = 0; off < AGX3_ATOMIC_MAX_LENGTH; ++off) {
      memset(out, 0x77, sizeof(out));
      assert(!agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3C, &dd, out,
                                        &out[off]));
      assert(bytes_all_eq(out, sizeof(out), 0x77));

      memset(out, 0x77, sizeof(out));
      assert(!agx3_atomic_encode_local(AGX_ISA_ENCODING_AGX3C, &ld, out,
                                       &out[off]));
      assert(bytes_all_eq(out, sizeof(out), 0x77));

      memset(out, 0x77, sizeof(out));
      assert(!agx3_atomic_encode_local_g18g(AGX_ISA_ENCODING_AGX3D, &ld, out,
                                            &out[off]));
      assert(bytes_all_eq(out, sizeof(out), 0x77));
   }
}

static void
test_input_output_aliasing(void)
{
   /* Exact and offset-aliased input/output via properly aligned typed unions. */
   const enum agx_isa_encoding dev_encs[] = {
      AGX_ISA_ENCODING_AGX3B,
      AGX_ISA_ENCODING_AGX3C,
   };
   for (size_t ei = 0; ei < sizeof(dev_encs) / sizeof(dev_encs[0]); ++ei) {
      const enum agx_isa_encoding enc = dev_encs[ei];
      const struct agx3_device_atomic_desc desc = valid_device_desc(enc);
      uint8_t ref[AGX3_ATOMIC_MAX_LENGTH];
      uint8_t ref_len = 0;
      memset(ref, 0, sizeof(ref));
      assert(agx3_atomic_encode_device(enc, &desc, ref, &ref_len));
      assert(ref_len > 0 && ref_len <= AGX3_ATOMIC_MAX_LENGTH);

      union {
         struct agx3_device_atomic_desc desc;
         uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
         struct {
            uint8_t pad[4];
            uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
         } shifted;
      } u;

      memset(&u, 0, sizeof(u));
      u.desc = desc;
      uint8_t len = 0;
      assert(agx3_atomic_encode_device(enc, &u.desc, u.out, &len));
      assert(len == ref_len);
      assert(memcmp(u.out, ref, ref_len) == 0);

      memset(&u, 0, sizeof(u));
      u.desc = desc;
      len = 0;
      assert(agx3_atomic_encode_device(enc, &u.desc, u.shifted.out, &len));
      assert(len == ref_len);
      assert(memcmp(u.shifted.out, ref, ref_len) == 0);

      /* Aliasing input with len must also succeed without clobbering desc. */
      union {
         struct agx3_device_atomic_desc desc;
         uint8_t len;
      } ulen;
      memset(&ulen, 0, sizeof(ulen));
      ulen.desc = desc;
      uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
      memset(out, 0, sizeof(out));
      assert(agx3_atomic_encode_device(enc, &ulen.desc, out, &ulen.len));
      assert(ulen.len == ref_len);
      assert(memcmp(out, ref, ref_len) == 0);
   }

   const enum agx_isa_encoding loc_encs[] = {
      AGX_ISA_ENCODING_AGX3B,
      AGX_ISA_ENCODING_AGX3C,
      AGX_ISA_ENCODING_AGX3D,
   };
   for (size_t ei = 0; ei < sizeof(loc_encs) / sizeof(loc_encs[0]); ++ei) {
      const enum agx_isa_encoding enc = loc_encs[ei];
      struct agx3_local_atomic_desc desc = valid_local_desc();
      if (enc == AGX_ISA_ENCODING_AGX3D)
         desc.address_kill = true;

      uint8_t ref[AGX3_ATOMIC_MAX_LENGTH];
      uint8_t ref_len = 0;
      memset(ref, 0, sizeof(ref));
      assert(enc == AGX_ISA_ENCODING_AGX3D
                ? agx3_atomic_encode_local_g18g(enc, &desc, ref, &ref_len)
                : agx3_atomic_encode_local(enc, &desc, ref, &ref_len));
      assert(ref_len > 0 && ref_len <= AGX3_ATOMIC_MAX_LENGTH);

      union {
         struct agx3_local_atomic_desc desc;
         uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
         struct {
            uint8_t pad[4];
            uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
         } shifted;
      } u;

      memset(&u, 0, sizeof(u));
      u.desc = desc;
      uint8_t len = 0;
      assert(enc == AGX_ISA_ENCODING_AGX3D
                ? agx3_atomic_encode_local_g18g(enc, &u.desc, u.out, &len)
                : agx3_atomic_encode_local(enc, &u.desc, u.out, &len));
      assert(len == ref_len);
      assert(memcmp(u.out, ref, ref_len) == 0);

      memset(&u, 0, sizeof(u));
      u.desc = desc;
      len = 0;
      assert(enc == AGX_ISA_ENCODING_AGX3D
                ? agx3_atomic_encode_local_g18g(enc, &u.desc, u.shifted.out,
                                                &len)
                : agx3_atomic_encode_local(enc, &u.desc, u.shifted.out, &len));
      assert(len == ref_len);
      assert(memcmp(u.shifted.out, ref, ref_len) == 0);
   }
}

static void
test_device_bounds_and_operand_guards(void)
{
   uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
   uint8_t len;

   /* Odd or register-file-overflowing 32-bit value / result must fail. */
   for (int e = 0; e < 2; ++e) {
      const enum agx_isa_encoding enc =
         e ? AGX_ISA_ENCODING_AGX3C : AGX_ISA_ENCODING_AGX3B;
      const uint16_t file_halves = e ? 256u : 192u;

      /* Highest valid 32-bit value (file_halves - 2) succeeds; odd and
       * file_halves - 1 overflow the register file and must fail. */
      struct agx3_device_atomic_desc d = valid_device_desc(enc);
      d.returns_value = false;
      d.result = 0;
      d.slot = 0;
      d.value = file_halves - 2;
      assert(agx3_atomic_encode_device(enc, &d, out, &len));
      assert(len > 0 && len <= AGX3_ATOMIC_MAX_LENGTH);

      d.value = file_halves - 1;
      memset(out, 0xcc, sizeof(out));
      len = 0x55;
      assert(!agx3_atomic_encode_device(enc, &d, out, &len));
      assert(len == 0 && bytes_all_eq(out, sizeof(out), 0));

      d.value = 5; /* odd 32-bit value */
      assert(!agx3_atomic_encode_device(enc, &d, out, &len));
      assert(len == 0 && bytes_all_eq(out, sizeof(out), 0));

      /* CMPXCHG reads a 2x32-bit (4-half) value pair: file_halves - 4 succeeds,
       * file_halves - 2 overflows the register file and must fail. */
      d = valid_device_desc(enc);
      d.op = AGX3_ATOMIC_CMPXCHG;
      d.returns_value = false;
      d.result = 0;
      d.slot = 0;
      d.value = file_halves - 4;
      assert(agx3_atomic_encode_device(enc, &d, out, &len));
      assert(len > 0 && len <= AGX3_ATOMIC_MAX_LENGTH);

      d.value = file_halves - 2;
      memset(out, 0xcc, sizeof(out));
      len = 0x55;
      assert(!agx3_atomic_encode_device(enc, &d, out, &len));
      assert(len == 0 && bytes_all_eq(out, sizeof(out), 0));

      /* Returning 32-bit result must be 2-aligned and within file_halves. */
      d = valid_device_desc(enc);
      d.value = file_halves - 2;
      d.result = file_halves - 2;
      assert(agx3_atomic_encode_device(enc, &d, out, &len));

      if (enc == AGX_ISA_ENCODING_AGX3C) {
         d = valid_device_desc(enc);
         d.result = file_halves - 1;
         assert(!agx3_atomic_encode_device(enc, &d, out, &len));
         d.result = 5;
         assert(!agx3_atomic_encode_device(enc, &d, out, &len));
      }

      /* Non-returning atomic must reject nonzero result. */
      d = valid_device_desc(enc);
      d.returns_value = false;
      d.slot = 0;
      d.result = 4;
      assert(!agx3_atomic_encode_device(enc, &d, out, &len));

      /* index_kill is only valid for AGX3_ATOMIC_INDEX_REGISTER. */
      d = valid_device_desc(enc);
      d.index_kind = AGX3_ATOMIC_INDEX_IMMEDIATE;
      d.index = 4;
      d.index_kill = true;
      assert(!agx3_atomic_encode_device(enc, &d, out, &len));

      d = valid_device_desc(enc);
      d.index_kind = AGX3_ATOMIC_INDEX_UNIFORM;
      d.index = 4;
      d.index_kill = true;
      assert(!agx3_atomic_encode_device(enc, &d, out, &len));

      /* Uniform 32-bit index occupies two halves (u511..u512 overflows 512). */
      d = valid_device_desc(enc);
      d.index_kind = AGX3_ATOMIC_INDEX_UNIFORM;
      d.index_kill = false;
      d.index = 511;
      assert(!agx3_atomic_encode_device(enc, &d, out, &len));
   }

   /* Device FADD is only grounded on AGX3B. */
   struct agx3_device_atomic_desc fadd = valid_device_desc(AGX_ISA_ENCODING_AGX3C);
   fadd.op = AGX3_ATOMIC_FADD;
   fadd.returns_value = false;
   fadd.result = 0;
   fadd.slot = 0;
   assert(!agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3C, &fadd, out, &len));
}

static void
test_local_bounds_and_operand_guards(void)
{
   uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
   uint8_t len;

   const enum agx_isa_encoding encs[] = {
      AGX_ISA_ENCODING_AGX3B,
      AGX_ISA_ENCODING_AGX3C,
      AGX_ISA_ENCODING_AGX3D,
   };
   for (size_t ei = 0; ei < sizeof(encs) / sizeof(encs[0]); ++ei) {
      const enum agx_isa_encoding enc = encs[ei];
      const uint16_t file_halves =
         enc == AGX_ISA_ENCODING_AGX3B ? 192u : 256u;

      /* Odd or register-file-overflowing 32-bit value / result must fail. */
      struct agx3_local_atomic_desc d = valid_local_desc();
      d.value = file_halves - 1;
      memset(out, 0xdd, sizeof(out));
      len = 0x55;
      assert(!agx3_atomic_encode_local(enc, &d, out, &len));
      assert(len == 0 && bytes_all_eq(out, sizeof(out), 0));

      d = valid_local_desc();
      d.value = 7; /* odd */
      assert(!agx3_atomic_encode_local(enc, &d, out, &len));

      d = valid_local_desc();
      d.result = file_halves - 1;
      assert(!agx3_atomic_encode_local(enc, &d, out, &len));

      d = valid_local_desc();
      d.result = 3; /* odd */
      assert(!agx3_atomic_encode_local(enc, &d, out, &len));

      /* CMPXCHG uses 4 halves (file_halves - 2 overflows). */
      d = valid_local_desc();
      d.op = AGX3_ATOMIC_CMPXCHG;
      d.value = file_halves - 4;
      assert(agx3_atomic_encode_local(enc, &d, out, &len));
      assert(len > 0 && len <= AGX3_ATOMIC_MAX_LENGTH);

      d.value = file_halves - 2;
      assert(!agx3_atomic_encode_local(enc, &d, out, &len));

      /* 16-bit register address may be odd up to file_halves - 1. */
      d = valid_local_desc();
      d.address = file_halves - 1;
      assert(agx3_atomic_encode_local(enc, &d, out, &len));
      assert(len > 0 && len <= AGX3_ATOMIC_MAX_LENGTH);

      d.address = file_halves;
      assert(!agx3_atomic_encode_local(enc, &d, out, &len));

      /* Non-returning local atomic must reject nonzero result. */
      d = valid_local_desc();
      d.returns_value = false;
      d.slot = 0;
      d.result = 4;
      assert(!agx3_atomic_encode_local(enc, &d, out, &len));
   }
}

static void
test_agx3b_high_uniform_device_bases(void)
{
   uint8_t out[AGX3_ATOMIC_MAX_LENGTH];
   uint8_t len = 0;
   static const uint16_t valid_bases[] = {0, 252, 256, 384, 508};
   for (size_t i = 0; i < sizeof(valid_bases) / sizeof(valid_bases[0]); ++i) {
      struct agx3_device_atomic_desc d =
         valid_device_desc(AGX_ISA_ENCODING_AGX3B);
      d.base_kind = AGX3_ATOMIC_BASE_UNIFORM;
      d.base = valid_bases[i];
      assert(agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3B, &d, out, &len));
      assert(len == 14);
      /* agx3b_tables.txt group 9: 46[2+7]>2.8 */
      const uint16_t word2 = (uint16_t)out[4] | ((uint16_t)out[5] << 8);
      const uint16_t encoded_base = ((word2 >> 8) & 0x7fu) << 2;
      assert(encoded_base == valid_bases[i]);
   }

   static const uint16_t invalid_bases[] = {2, 254, 258, 510, 512};
   for (size_t i = 0; i < sizeof(invalid_bases) / sizeof(invalid_bases[0]); ++i) {
      struct agx3_device_atomic_desc d =
         valid_device_desc(AGX_ISA_ENCODING_AGX3B);
      d.base_kind = AGX3_ATOMIC_BASE_UNIFORM;
      d.base = invalid_bases[i];
      assert(!agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3B, &d, out, &len));
   }
}

int
main(void)
{
   test_null_and_overlapping_outputs();
   test_input_output_aliasing();
   test_device_bounds_and_operand_guards();
   test_local_bounds_and_operand_guards();
   test_agx3b_high_uniform_device_bases();
   printf("PASS: test-agx3-atomic-core\n");
   return 0;
}
