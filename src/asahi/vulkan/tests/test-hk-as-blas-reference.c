/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The bottom-level address an application gives an instance survives
 * serialization and TLAS relinking. An M5 image starts at its Vulkan address
 * rounded up to 1 KiB, so an M5 instance record holds the image that
 * traversal enters and its transform entry holds the application's address.
 * A G17P image lives at its Vulkan address, so a G17P record holds the
 * application's address itself.
 *
 * Instances are laid out as agx3_m5_legacy_leaf.comp and agx3_leaf.comp
 * encode them. Serialization, relinking and relocation use the helpers that
 * libagx/copy.cl and libagx/as_properties.cl run on the GPU.
 */
#include "asahi/libagx/gen1_as.h"
#include "asahi/libagx/m5_as_metadata.h"
#include "hk_agx3_as_format.h"

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#define IMAGE_WORDS     128u /* 1 KiB */
#define SLOT_BYTES      64u
#define RECORD_BYTES    128u
#define TRANSFORM_BYTES 64u
#define TRANSFORM_SLOT  9u
#define INSTANCE_MARKER 26u

static_assert(LIBAGX_M5_AS_IMAGE_ALIGN == HK_AGX3_M5_IMAGE_ALIGN,
              "M5 image alignment");
/* Both encoders write the image at byte 88 of an instance record and the
 * transform entry's offset at 104. */
static_assert(LIBAGX_M5_AS_INSTANCE_IMAGE_WORD * 8 == 88, "record image");
static_assert(LIBAGX_M5_AS_INSTANCE_TRANSFORM_WORD * 8 == 104,
              "record transform offset");
/* The M5 encoder writes the SBT word, a zero word and the reference as one
 * 16-byte store at byte 48 of the transform entry. */
static_assert(LIBAGX_M5_AS_TRANSFORM_REFERENCE_B == 48 + 2 * 4,
              "reference after the SBT word");
static_assert(LIBAGX_M5_AS_TRANSFORM_REFERENCE_B + 8 <= TRANSFORM_BYTES,
              "reference in the transform entry");

struct instance {
   uint32_t index;
   uint32_t record_slot;
   uint64_t reference;
};

/* Records follow the header in slots 1 and 2; the transform table follows
 * the records. The references are 256-byte aligned buffer addresses with
 * each residue modulo the image alignment. */
static const struct instance instances[] = {
   {0, 3, 0x0000001234560100ull},
   {1, 5, 0x0000001234570000ull},
   {2, 7, 0x0000001234580300ull},
};

static uint64_t
record_offset(const struct instance *in)
{
   return (uint64_t)in->record_slot * SLOT_BYTES;
}

static uint64_t
transform_offset(const struct instance *in)
{
   return (uint64_t)TRANSFORM_SLOT * SLOT_BYTES +
          (uint64_t)in->index * TRANSFORM_BYTES;
}

static uint64_t *
record(uint64_t *image, const struct instance *in)
{
   return image + record_offset(in) / 8;
}

/* The stores of encode_instance() in agx3_m5_legacy_leaf.comp, whose IR
 * keeps the application's reference. The matrices, bounds and other fields
 * are distinct placeholders. */
static void
encode_m5_instance(uint64_t *image, const struct instance *in)
{
   uint32_t words[RECORD_BYTES / 4];
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i)
      words[i] = 0x5a000000u | (in->index << 8) | i;
   const uint64_t blas = LIBAGX_M5_AS_IMAGE_ADDRESS(in->reference);
   const uint64_t relative = transform_offset(in) - record_offset(in);
   words[0] = INSTANCE_MARKER;
   memcpy(&words[22], &blas, sizeof(blas));
   words[25] = in->index;
   memcpy(&words[26], &relative, sizeof(relative));
   memset(&words[28], 0, 16);
   memcpy(record(image, in), words, sizeof(words));

   uint32_t entry[TRANSFORM_BYTES / 4];
   for (unsigned i = 0; i < 12; ++i)
      entry[i] = 0x3f800000u | (in->index << 8) | i;
   entry[12] = 0x01000000u | in->index; /* SBT word */
   entry[13] = 0;
   memcpy(&entry[14], &in->reference, sizeof(in->reference));
   memcpy(image + transform_offset(in) / 8, entry, sizeof(entry));
}

/* libagx_agx3_as_serialize's handle for an instance. */
static uint64_t
serialize_handle(uint64_t *image, const struct instance *in)
{
   return *libagx_m5_as_instance_reference(record(image, in));
}

/* Relinking writes only word 11 of each record and the reference word of
 * each transform entry. */
static bool
is_link_word(uint64_t w)
{
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i) {
      const struct instance *in = &instances[i];
      if (w == record_offset(in) / 8 + LIBAGX_M5_AS_INSTANCE_IMAGE_WORD ||
          w == (transform_offset(in) + LIBAGX_M5_AS_TRANSFORM_REFERENCE_B) / 8)
         return true;
   }
   return false;
}

static void
test_m5_image_address(void)
{
   assert(LIBAGX_M5_AS_IMAGE_ADDRESS(0ull) == 0);
   for (uint64_t base = 0x100000; base < 0x100000 + 4096; base += 1024) {
      for (uint64_t residue = 0; residue < 1024; residue += 256) {
         const uint64_t reference = base + residue;
         const uint64_t image = LIBAGX_M5_AS_IMAGE_ADDRESS(reference);
         assert(image % LIBAGX_M5_AS_IMAGE_ALIGN == 0);
         assert(image - reference == (1024 - residue) % 1024);
         assert(LIBAGX_M5_AS_IMAGE_ADDRESS(image) == image);
      }
   }
   assert(LIBAGX_M5_AS_IMAGE_ADDRESS(0x00007ffff0000100ull) ==
          0x00007ffff0000400ull);
}

static void
test_m5_round_trip(void)
{
   static uint64_t built[IMAGE_WORDS], restored[IMAGE_WORDS],
      reloaded[IMAGE_WORDS];
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i)
      encode_m5_instance(built, &instances[i]);

   /* Serialization reports what the application referenced, not the image
    * traversal enters. */
   uint64_t handles[ARRAY_SIZE(instances)];
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i) {
      const struct instance *in = &instances[i];
      handles[i] = serialize_handle(built, in);
      assert(handles[i] == in->reference);
      assert(record(built, in)[LIBAGX_M5_AS_INSTANCE_IMAGE_WORD] ==
             LIBAGX_M5_AS_IMAGE_ADDRESS(in->reference));
   }
   assert(handles[0] != record(built, &instances[0])[11]);
   assert(handles[1] == record(built, &instances[1])[11]);

   /* Deserialization copies the records and transform entries unchanged,
    * then relinks each instance to the handle the application left in the
    * header: here a different unaligned BLAS, no BLAS and the same BLAS. */
   memcpy(restored, built, sizeof(built));
   const uint64_t replacements[] = {
      0x0000004200000100ull,
      0,
      instances[2].reference,
   };
   static_assert(ARRAY_SIZE(replacements) == ARRAY_SIZE(instances),
                 "one handle per instance");
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i) {
      const struct instance *in = &instances[i];
      const uint64_t image =
         libagx_m5_as_relink_instance(record(restored, in), replacements[i]);
      assert(image == LIBAGX_M5_AS_IMAGE_ADDRESS(replacements[i]));
      assert(record(restored, in)[LIBAGX_M5_AS_INSTANCE_IMAGE_WORD] == image);
   }
   for (uint64_t w = 0; w < IMAGE_WORDS; ++w) {
      if (!is_link_word(w))
         assert(restored[w] == built[w]);
   }
   /* Without a BLAS there is no ID to look up. */
   assert(record(restored, &instances[1])[11] == 0);
   assert(memcmp(record(built, &instances[2]), record(restored, &instances[2]),
                 RECORD_BYTES) == 0);

   /* Serializing the relinked TLAS reports the replacement addresses. */
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i)
      assert(serialize_handle(restored, &instances[i]) == replacements[i]);

   /* A second round trip without replacements leaves the TLAS unchanged. */
   memcpy(reloaded, restored, sizeof(restored));
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i) {
      const struct instance *in = &instances[i];
      libagx_m5_as_relink_instance(record(reloaded, in),
                                   serialize_handle(restored, in));
   }
   assert(memcmp(reloaded, restored, sizeof(restored)) == 0);
}

/* G17P: agx3_leaf.comp writes the IR's reference to byte 88 of the record;
 * the shared leaf pass keeps the application's reference there because
 * GEN1 does not define VK_BVH_AS_ADDRESS. Serialization reads that word and
 * deserialization writes the application's handle back to it. Copies and
 * deserialization move the image word by word with
 * libagx_gen1_as_relocate_word(), which leaves instance records alone. */
static void
test_gen1_reference_survives_relocation(void)
{
   static uint64_t source[IMAGE_WORDS], moved[IMAGE_WORDS];
   for (uint64_t w = 0; w < IMAGE_WORDS; ++w)
      source[w] = 0x6100000000000000ull | w;
   source[LIBAGX_GEN1_AS_SIZE_WORD] = IMAGE_WORDS * 8;
   source[LIBAGX_GEN1_AS_BASE_WORD] = 0x0000000210000000ull;
   source[LIBAGX_GEN1_AS_ID_WORD] = 0x1234000000000007ull;
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i) {
      uint64_t *r = record(source, &instances[i]);
      r[0] = INSTANCE_MARKER;
      r[11] = instances[i].reference;
   }

   const uint64_t destination = 0x0000000220004000ull;
   for (uint64_t w = 0; w < IMAGE_WORDS; ++w)
      moved[w] = libagx_gen1_as_relocate_word(
         source[w], w, source[LIBAGX_GEN1_AS_SIZE_WORD], destination, 9);

   assert(moved[LIBAGX_GEN1_AS_BASE_WORD] == destination);
   assert(moved[LIBAGX_GEN1_AS_ID_WORD] == 0x1234000000000009ull);
   for (uint64_t w = 0; w < IMAGE_WORDS; ++w) {
      if (w != LIBAGX_GEN1_AS_BASE_WORD && w != LIBAGX_GEN1_AS_ID_WORD)
         assert(moved[w] == source[w]);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i)
      assert(record(moved, &instances[i])[11] == instances[i].reference);
}

int
main(void)
{
   test_m5_image_address();
   test_m5_round_trip();
   test_gen1_reference_survives_relocation();
   printf("hk_as_blas_reference: M5 and G17P instances keep the "
          "application's BLAS address\n");
   return 0;
}
