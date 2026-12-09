/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_pixel_core.h"

#include "agx3_binder.h"

#include <stddef.h>
#include <string.h>

#define KV(f, v) {(uint16_t)(f), (uint64_t)(v)}
#define NELEM(a) (sizeof(a) / sizeof((a)[0]))

static bool
ranges_overlap(const void *a, size_t a_len, const void *b, size_t b_len)
{
   if (a_len == 0 || b_len == 0)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start <= b_start)
      return (b_start - a_start) < a_len;
   return (a_start - b_start) < b_len;
}

static bool
prepare_outputs(uint8_t out[AGX3_PIXEL_MAX_LENGTH], uint8_t *len)
{
   if (out == NULL || len == NULL ||
       ranges_overlap(out, AGX3_PIXEL_MAX_LENGTH, len, sizeof(*len)))
      return false;

   memset(out, 0, AGX3_PIXEL_MAX_LENGTH);
   *len = 0;
   return true;
}

static bool
compose_staged(enum agx_isa_encoding enc, enum agx3_mnemonic mnemonic, int ep,
               const struct agx3_field_kv *baseline, unsigned nbaseline,
               const struct agx3_field_kv *overrides, unsigned noverrides,
               bool require_exact_max_len,
               uint8_t out[AGX3_PIXEL_MAX_LENGTH], uint8_t *len)
{
   uint8_t staged[2 * AGX3_MAX_WORDS] = {0};
   uint8_t staged_len = 0;

   if (!agx3_bind_compose(enc, mnemonic, ep, baseline, nbaseline, overrides,
                          noverrides, staged, &staged_len) ||
       staged_len == 0 || staged_len > AGX3_PIXEL_MAX_LENGTH ||
       (require_exact_max_len && staged_len != AGX3_PIXEL_MAX_LENGTH)) {
      memset(out, 0, AGX3_PIXEL_MAX_LENGTH);
      *len = 0;
      return false;
   }

   memset(out, 0, AGX3_PIXEL_MAX_LENGTH);
   memcpy(out, staged, staged_len);
   *len = staged_len;
   return true;
}

static bool
is_b(enum agx_isa_encoding e)
{
   return e == AGX_ISA_ENCODING_AGX3B;
}

/*
 * G18G (agx3d) keeps pixwait and pixrel bit for bit: all 212 aligned
 * applegpu_g17g/applegpu_g18g pixwait words and all 106 pixrel words of the
 * j813-linux gpu/m5-*-reference corpus are byte-identical, and so are the
 * oracle and glxgears fragment epilogues (07 30 00 05 00 00, 67 40 00 05 00 00,
 * 67 10 00 04 00 00). Their wait field stays a mask on agx3d.
 */
static bool
enc_ok(enum agx_isa_encoding e)
{
   return e == AGX_ISA_ENCODING_AGX3B || agx_encoding_is_g17_class(e);
}

static unsigned
nslots(enum agx_isa_encoding e)
{
   return is_b(e) ? 6 : 8;
}

static bool
wait_mask_ok(enum agx_isa_encoding e, uint16_t wait_mask)
{
   return (wait_mask & ~(uint16_t)((1u << nslots(e)) - 1)) == 0;
}

/*
 * The scoreboard wait bits are consecutive fields starting at `first`; pixwait
 * numbers them from f18 and pixrel from f17, because pixwait carries the extra
 * f15 gate bit ahead of them.
 */
static unsigned
wait_overrides(enum agx_isa_encoding e, uint16_t wait_mask, unsigned first,
               struct agx3_field_kv *ov, unsigned n)
{
   for (unsigned i = 0; i < nslots(e); ++i) {
      if (wait_mask & (1u << i))
         ov[n++] = (struct agx3_field_kv)KV(first + i, 1);
   }
   return n;
}

static bool
in_set(uint32_t value, const uint32_t *set, unsigned n)
{
   for (unsigned i = 0; i < n; ++i) {
      if (set[i] == value)
         return true;
   }
   return false;
}

bool
agx3_pixel_colour_entry(enum agx_isa_encoding enc,
                        uint8_t out[AGX3_PIXEL_MAX_LENGTH], uint8_t *len)
{
   if (!prepare_outputs(out, len))
      return false;

   /* G17P is AGX3b. The pair below is Apple's normalized composer input for
    * the exact 87 02 54 00 06 00 entry gate. */
   if (!enc_ok(enc))
      return false;

   const struct agx3_field_kv fields[] = {KV(14, 512), KV(15, 1)};
   const struct agx3_field_kv base_c[] = {KV(16, 3), KV(17, 122)};
   return compose_staged(enc, AGX3_MN_pixwait, agx3_bind_ep(enc, 0), fields,
                         NELEM(fields), is_b(enc) ? NULL : base_c,
                         is_b(enc) ? 0 : NELEM(base_c), false, out, len);
}

bool
agx3_pixel_colour_entry_zs_unreleased(enum agx_isa_encoding enc,
                                      uint8_t out[AGX3_PIXEL_MAX_LENGTH],
                                      uint8_t *len)
{
   if (!prepare_outputs(out, len))
      return false;
   if (enc != AGX_ISA_ENCODING_AGX3C)
      return false;

   const struct agx3_field_kv fields[] = {KV(14, 512), KV(15, 1), KV(34, 1)};
   const struct agx3_field_kv base_c[] = {KV(16, 3), KV(17, 122)};
   return compose_staged(enc, AGX3_MN_pixwait, 0, fields, NELEM(fields), base_c,
                         NELEM(base_c), false, out, len);
}

/* Colourless fragment returning atomic: pixwait(class 4, no f34) ->
 * atomicdev -> rld -> barrier; non-returning atomics emit atomicdev alone. */
bool
agx3_pixel_atomic_acquire(enum agx_isa_encoding enc,
                          uint8_t out[AGX3_PIXEL_MAX_LENGTH], uint8_t *len)
{
   if (!prepare_outputs(out, len))
      return false;
   if (!enc_ok(enc))
      return false;

   const struct agx3_field_kv fields[] = {KV(14, 4), KV(34, 0)};
   const struct agx3_field_kv base_c[] = {KV(16, 3), KV(17, 122)};
   return compose_staged(enc, AGX3_MN_pixwait, 0,
                         is_b(enc) ? fields : base_c,
                         is_b(enc) ? 1 : NELEM(base_c),
                         is_b(enc) ? NULL : fields,
                         is_b(enc) ? 0 : NELEM(fields), false, out, len);
}

bool
agx3_pixel_atomic_barrier(enum agx_isa_encoding enc,
                          uint8_t out[AGX3_PIXEL_MAX_LENGTH], uint8_t *len)
{
   if (!prepare_outputs(out, len))
      return false;
   if (enc != AGX_ISA_ENCODING_AGX3B)
      return false;

   const struct agx3_field_kv fields[] = {KV(24, 1), KV(30, 3), KV(39, 1)};
   return compose_staged(enc, AGX3_MN_barrier, 0, fields, NELEM(fields), NULL,
                         0, true, out, len);
}

bool
agx3_pixel_colour_partition_classes(unsigned partition,
                                    uint32_t *read_class,
                                    uint32_t *write_class,
                                    uint32_t *combined_class)
{
   if (partition >= AGX3_G17P_MAX_COLOUR_PARTITIONS || read_class == NULL ||
       write_class == NULL || combined_class == NULL ||
       ranges_overlap(read_class, sizeof(*read_class), write_class,
                      sizeof(*write_class)) ||
       ranges_overlap(read_class, sizeof(*read_class), combined_class,
                      sizeof(*combined_class)) ||
       ranges_overlap(write_class, sizeof(*write_class), combined_class,
                      sizeof(*combined_class)))
      return false;

   const uint32_t shift = 2 * partition;
   *read_class = 8u << shift;
   *write_class = 4u << shift;
   *combined_class = 12u << shift;
   return true;
}

bool
agx3_pixel_wait(enum agx_isa_encoding enc, uint32_t writeout,
                uint16_t wait_mask, uint8_t out[AGX3_PIXEL_MAX_LENGTH],
                uint8_t *len)
{
   /* G17P/G17G sparse 4x MRT adds 204 (RT0+RT2) and 240 (RT1+RT2),
    * with matching final releases. Keep their single native instruction. */
   /* Every writeout mask Apple's fragment corpus emitted on pixwait, less the
    * f15-gated shader-entry form (512). */
   static const uint32_t witnessed[] = {1,   4,   8,   12, 16, 32, 48,  60, 64,
                                        128, 192, 252, 13, 49, 61, 193, 253};

   if (!prepare_outputs(out, len))
      return false;

   if (!enc_ok(enc) || !wait_mask_ok(enc, wait_mask) ||
       !(in_set(writeout, witnessed, NELEM(witnessed)) ||
         (writeout == 204 || writeout == 240)))
      return false;

   /* f34 separates the colour writeout classes from the depth/coverage class:
    * set on every witnessed mask except 1. */
   const struct agx3_field_kv base_c[] = {KV(16, 3), KV(17, 122)};

   struct agx3_field_kv ov[12];
   unsigned n = 0;
   ov[n++] = (struct agx3_field_kv)KV(14, writeout);
   ov[n++] = (struct agx3_field_kv)KV(34, writeout == 1 ? 0 : 1);
   n = wait_overrides(enc, wait_mask, 18, ov, n);

   return compose_staged(enc, AGX3_MN_pixwait, agx3_bind_ep(enc, 0),
                         is_b(enc) ? NULL : base_c,
                         is_b(enc) ? 0 : NELEM(base_c), ov, n, false, out, len);
}

bool
agx3_pixel_release(enum agx_isa_encoding enc, uint32_t writeout, bool last,
                   uint16_t wait_mask, uint8_t out[AGX3_PIXEL_MAX_LENGTH],
                   uint8_t *len)
{
   /* The witnessed pixrel descriptors are exactly {0,1,12,48,60,192,252}
    * with an optional 0x200 "final release" bit. */
   static const uint32_t witnessed[] = {0, 1, 12, 48, 60, 192, 252};

   if (!prepare_outputs(out, len))
      return false;

   if (!enc_ok(enc) || !wait_mask_ok(enc, wait_mask) ||
       !(in_set(writeout, witnessed, NELEM(witnessed)) ||
         (enc == AGX_ISA_ENCODING_AGX3C && writeout == 4) ||
         (writeout == 204 || writeout == 240)))
      return false;

   const struct agx3_field_kv base_c[] = {KV(15, 1), KV(16, 121)};

   struct agx3_field_kv ov[12];
   unsigned n = 0;
   ov[n++] = (struct agx3_field_kv)KV(14, writeout | (last ? 0x200u : 0u));
   n = wait_overrides(enc, wait_mask, 17, ov, n);

   return compose_staged(enc, AGX3_MN_pixrel, agx3_bind_ep(enc, 0),
                         is_b(enc) ? NULL : base_c,
                         is_b(enc) ? 0 : NELEM(base_c), ov, n, false, out, len);
}
