/* Copyright 2026 Aurora Silicon */
/* SPDX-License-Identifier: MIT */

#include "agx3_ioto_load_packer.h"
#include "agx3_binder.h"

#include <stdio.h>
#include <string.h>

static unsigned checks;

#define CHECK(x)                                                               \
   do {                                                                        \
      ++checks;                                                                \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);                  \
         return false;                                                         \
      }                                                                        \
   } while (0)

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

static const enum agx_chip gpu0_targets[] = {
   AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G15D,
   AGX_CHIP_G16G, AGX_CHIP_G16S, AGX_CHIP_G16C, AGX_CHIP_G17P,
};

static const enum agx_chip gpu1_targets[] = {
   AGX_CHIP_G17G,
   AGX_CHIP_G17S,
   AGX_CHIP_G17C,
   AGX_CHIP_G17D,
};

struct fixture {
   uint8_t bytes[1024];
   struct agx_ioto_inflight_load loads[16];
   struct agx_ioto_inflight_load scratch[16];
   struct agx_ioto_load_cache_entry cache[16];
   struct agx_ioto_load_core core;
};

static bool
fixture_init(struct fixture *f, enum agx_chip chip, bool gpu0_nops)
{
   memset(f, 0, sizeof(*f));
   return agx_ioto_load_core_init(
      &f->core, chip,
      (struct agx_ioto_load_sink){f->bytes, sizeof(f->bytes), 0}, f->loads,
      ARRAY_SIZE(f->loads), f->cache, ARRAY_SIZE(f->cache), 0, false,
      gpu0_nops);
}

static struct agx_ioto_load_workspace
workspace(struct fixture *f)
{
   return (struct agx_ioto_load_workspace){f->scratch, ARRAY_SIZE(f->scratch)};
}

static struct agx_ioto_inflight_load
absolute_record(int16_t offset)
{
   return (struct agx_ioto_inflight_load){
      .data = {.half = 40, .type = 3, .value = 1},
      .base = {.half = 44, .type = 4, .value = 8},
      .byte_offset = offset,
      .count_dwords = 1,
      .native_slot_half = 20,
      .lane_mask = 3,
      .cprog_dest_half = 40,
      .signal_slot = 1,
   };
}

static bool
test_target_gate(void)
{
   struct agx3_ioto_load_packer packer;
   struct agx_ioto_load_emit_ops ops;
   for (size_t i = 0; i < ARRAY_SIZE(gpu0_targets); ++i) {
      CHECK(agx3_ioto_load_absolute_packer_ready(gpu0_targets[i]));
      CHECK(agx3_ioto_load_packer_init(&packer, gpu0_targets[i]));
      CHECK(packer.encoding == AGX_IOTO_LOAD_ENCODING_GPU0);
   }
   for (size_t i = 0; i < ARRAY_SIZE(gpu1_targets); ++i) {
      CHECK(agx3_ioto_load_absolute_packer_ready(gpu1_targets[i]));
      CHECK(agx3_ioto_load_packer_init(&packer, gpu1_targets[i]));
      CHECK(packer.encoding == AGX_IOTO_LOAD_ENCODING_GPU1);
   }
   CHECK(!agx3_ioto_load_absolute_packer_ready(AGX_CHIP_G14G));
   CHECK(!agx3_ioto_load_absolute_packer_ready(AGX_CHIP_G15P));
   CHECK(!agx3_ioto_load_packer_init(&packer, AGX_CHIP_UNKNOWN));
   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17P));
   agx3_ioto_load_packer_ops(&packer, &ops);
   CHECK(ops.trusted_records);
   return true;
}

static bool
pack_load(enum agx_chip chip, struct agx_ioto_inflight_load *load,
          struct agx_ioto_load_raw_record *raw, uint8_t *slot)
{
   struct agx3_ioto_load_packer packer;
   struct agx_ioto_load_emit_ops ops;
   if (!agx3_ioto_load_packer_init(&packer, chip))
      return false;
   agx3_ioto_load_packer_ops(&packer, &ops);
   return ops.pack_load(ops.context, chip, load, raw, slot);
}

static bool
test_load_records(void)
{
   static const uint8_t gpu0_expected[] = {
      0x67, 0x00, 0x54, 0x28, 0x16, 0x00, 0x00,
      0x00, 0x51, 0x00, 0x00, 0x40, 0x22, 0x00,
   };
   static const uint8_t gpu1_ep0[] = {
      0x4f, 0x2c, 0x43, 0x00, 0x80, 0x04, 0x00, 0x20,
   };
   static const uint8_t gpu1_ep2[] = {
      0x4f, 0x2c, 0x43, 0x00, 0x80, 0x04, 0x00,
      0xa0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01,
   };

   struct agx_ioto_inflight_load load = absolute_record(0);
   struct agx_ioto_load_raw_record raw;
   uint8_t slot = 0;
   for (size_t i = 0; i < ARRAY_SIZE(gpu0_targets); ++i) {
      CHECK(pack_load(gpu0_targets[i], &load, &raw, &slot));
      CHECK(raw.kind == AGX_IOTO_GPU0_INLINE_LDDEV14);
      CHECK(raw.length == sizeof(gpu0_expected));
      CHECK(memcmp(raw.bytes, gpu0_expected, sizeof(gpu0_expected)) == 0);
      CHECK(slot == 2);
   }
   for (size_t i = 0; i < ARRAY_SIZE(gpu1_targets); ++i) {
      CHECK(pack_load(gpu1_targets[i], &load, &raw, &slot));
      CHECK(raw.kind == AGX_IOTO_LOAD_RAW_LDDEV_EP0);
      CHECK(raw.length == sizeof(gpu1_ep0));
      CHECK(memcmp(raw.bytes, gpu1_ep0, sizeof(gpu1_ep0)) == 0);
   }

   load.byte_offset = 256;
   CHECK(pack_load(AGX_CHIP_G17G, &load, &raw, &slot));
   CHECK(raw.kind == AGX_IOTO_LOAD_RAW_LDDEV_EP2);
   CHECK(raw.length == sizeof(gpu1_ep2));
   CHECK(memcmp(raw.bytes, gpu1_ep2, sizeof(gpu1_ep2)) == 0);

   load.byte_offset = -1;
   CHECK(pack_load(AGX_CHIP_G17G, &load, &raw, &slot));
   CHECK(raw.kind == AGX_IOTO_LOAD_RAW_LDDEV_EP2);
   load.data.type = 2;
   CHECK(!pack_load(AGX_CHIP_G17G, &load, &raw, &slot));
   return true;
}

static bool
test_copy_records(void)
{
   static const uint8_t gpu0_dword0[] = {0xab, 0x28, 0x09, 0x04};
   static const uint8_t gpu0_dword1[] = {0xbb, 0x2a, 0x09, 0x04};
   static const uint8_t gpu1_dword1[] = {0xbb, 0x2a, 0x09, 0x04};

   struct agx_ioto_inflight_load load = absolute_record(0);
   load.count_dwords = 2;
   struct agx_ioto_load_raw_record raw;
   struct agx3_ioto_load_packer packer;
   struct agx_ioto_load_emit_ops ops;

   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G15G));
   agx3_ioto_load_packer_ops(&packer, &ops);
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G15G, &load, 0, 3, &raw));
   CHECK(raw.kind == AGX_IOTO_LOAD_RAW_COPY_EP0 &&
         raw.length == sizeof(gpu0_dword0));
   CHECK(memcmp(raw.bytes, gpu0_dword0, sizeof(gpu0_dword0)) == 0);
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G15G, &load, 1, 3, &raw));
   CHECK(memcmp(raw.bytes, gpu0_dword1, sizeof(gpu0_dword1)) == 0);

   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17G));
   agx3_ioto_load_packer_ops(&packer, &ops);
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G17G, &load, 0, 3, &raw));
   CHECK(raw.kind == AGX_IOTO_LOAD_RAW_COPY_EP0 && raw.length == 4);
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G17G, &load, 1, 3, &raw));
   CHECK(memcmp(raw.bytes, gpu1_dword1, sizeof(gpu1_dword1)) == 0);
   CHECK(!ops.pack_copy(ops.context, AGX_CHIP_G17G, &load, 2, 3, &raw));
   CHECK(!ops.pack_copy(ops.context, AGX_CHIP_G17G, &load, 0, 0, &raw));

   /* Native G17G EOT Ioto, macOS 25G76, offsets 0xde and 0xe2: a
    * two-dword pointer moves from halves 36/38 to adjacent halves 0/2.
    * An earlier COPY already consumed the load's wait in this sequence.
    */
   load.native_slot_half = 0;
   load.data.half = 36;
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G17G, &load, 0, 3, &raw));
   CHECK(raw.length == 4 &&
         memcmp(raw.bytes, (uint8_t[]){0x0b, 0x24, 0x09, 0x04}, 4) == 0);
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G17G, &load, 1, 3, &raw));
   CHECK(raw.length == 4 &&
         memcmp(raw.bytes, (uint8_t[]){0x1b, 0x26, 0x09, 0x04}, 4) == 0);

   load.native_slot_half = 150;
   load.data.half = 190;
   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G15G));
   agx3_ioto_load_packer_ops(&packer, &ops);
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G15G, &load, 0, 3, &raw));
   CHECK(raw.kind == AGX_IOTO_LOAD_RAW_COPY_EP1 && raw.length == 10);
   CHECK(memcmp(raw.bytes,
                (uint8_t[]){0xbb, 0x3f, 0x0f, 0x00, 0x42, 0x11, 0x00, 0x00,
                            0x00, 0x00},
                10) == 0);

   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17G));
   agx3_ioto_load_packer_ops(&packer, &ops);
   CHECK(ops.pack_copy(ops.context, AGX_CHIP_G17G, &load, 0, 3, &raw));
   CHECK(raw.kind == AGX_IOTO_LOAD_RAW_COPY_EP1 && raw.length == 8);

   /* The production AGX3B wide-copy specialization must remain exactly the
    * same encoder as the authoritative table composer for every register
    * value it admits. */
   static const struct agx3_field_kv baseline[] = {
      {9, 3}, {10, 2}, {23, 2}, {24, 2}, {27, 1},
   };
   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17P));
   agx3_ioto_load_packer_ops(&packer, &ops);
   load.count_dwords = 1;
   for (unsigned destination = 128; destination < 256; ++destination) {
      for (unsigned source = 0; source < 256; ++source) {
         const struct agx3_field_kv overrides[] = {
            {3, destination}, {16, source},
         };
         uint8_t expected[32] = {0}, expected_length = 0;
         load.native_slot_half = destination;
         load.data.half = source;
         CHECK(ops.pack_copy(ops.context, AGX_CHIP_G17P, &load, 0, 3, &raw));
         CHECK(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B, AGX3_MN_copy, 1,
                                 baseline, ARRAY_SIZE(baseline), overrides,
                                 ARRAY_SIZE(overrides), expected,
                                 &expected_length));
         CHECK(raw.kind == AGX_IOTO_LOAD_RAW_COPY_EP1);
         CHECK(raw.length == expected_length);
         CHECK(memcmp(raw.bytes, expected, expected_length) == 0);
      }
   }
   return true;
}

static bool
queue_two_dwords(struct fixture *f)
{
   const struct agx_ioto_load_absolute request = {
      .native_slot = 10,
      .count_dwords = 2,
      .address = 0x20,
      .lane_mask = 0x0f,
      .cprog_dest_half = 40,
   };
   struct agx_ioto_load_allocation allocation;
   return agx3_ioto_load_absolute_native(&f->core, &request, workspace(f),
                                         &allocation) &&
          allocation.temp_half == 0;
}

static bool
test_native_rounds(void)
{
   static const uint8_t gpu0_tail[] = {
      0x67, 0x00, 0x54, 0x04, 0x00, 0x00, 0x00, 0x00, 0x59, 0x00,
      0x00, 0x40, 0x22, 0x00, 0x06, 0x08, 0x06, 0x00, 0x06, 0x00,
      0x06, 0x00, 0xab, 0x04, 0x09, 0x04, 0xbb, 0x06, 0x09, 0x04,
   };
   static const uint8_t gpu1_tail[] = {
      0x2f, 0x00, 0x03, 0x00, 0xa0, 0x0c, 0x00, 0x20,
   };

   struct fixture f;
   CHECK(fixture_init(&f, AGX_CHIP_G15G, true));
   CHECK(queue_two_dwords(&f));
   CHECK(f.core.sink.length == 4);
   CHECK(agx3_ioto_load_finish_round_native(&f.core, true, workspace(&f)));
   CHECK(f.core.sink.length == 4 + sizeof(gpu0_tail));
   CHECK(memcmp(&f.bytes[4], gpu0_tail, sizeof(gpu0_tail)) == 0);

   CHECK(fixture_init(&f, AGX_CHIP_G17G, false));
   CHECK(queue_two_dwords(&f));
   CHECK(agx3_ioto_load_finish_round_native(&f.core, false, workspace(&f)));
   CHECK(f.core.sink.length == 12);
   CHECK(f.core.loads[0].processed && f.core.loads[0].signal_slot == 1);
   CHECK(agx3_ioto_load_finish_round_native(&f.core, true, workspace(&f)));
   CHECK(f.core.sink.length == 4 + sizeof(gpu1_tail) + 8);
   CHECK(memcmp(&f.bytes[4], gpu1_tail, sizeof(gpu1_tail)) == 0);
   CHECK(f.core.load_count == 0 && f.core.cache_count == 0);

   CHECK(fixture_init(&f, AGX_CHIP_G15G, false));
   CHECK(!queue_two_dwords(&f));
   return true;
}

static bool
test_native_direct_sources(void)
{
   static const uint8_t scs_base[] = {
      0x4c, 0x80, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00,
   };
   static const uint8_t gpu0_scs[] = {
      0x4c, 0x80, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x67, 0x00,
      0x54, 0x00, 0x04, 0x00, 0x00, 0x00, 0x59, 0x60, 0x24, 0x40,
      0x22, 0x00, 0x06, 0x08, 0x06, 0x00, 0x06, 0x00, 0x06, 0x00,
      0x7b, 0x00, 0x09, 0x04, 0x8b, 0x02, 0x09, 0x04,
   };
   static const uint8_t gpu1_scs[] = {
      0x4c, 0x80, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x0f, 0x08,
      0x03, 0x00, 0xa0, 0x0c, 0x60, 0xa4, 0x01, 0x00, 0x00, 0x00,
      0x00, 0x01,
   };
   static const uint8_t gpu1_abi_slot2[] = {
      0x0f, 0x04, 0x03, 0x00, 0xa0, 0x0c, 0x60, 0xa4, 0x01, 0x00, 0x00,
      0x00, 0x00, 0x01,
   };
   static const uint8_t gpu1_abi_slot54[] = {
      0x0f, 0x6c, 0x03, 0x00, 0xa0, 0x0c, 0x60, 0xa4, 0x01, 0x00, 0x00,
      0x00, 0x00, 0x01,
   };
   static const enum agx_ioto_abi_buffer_slot abi_slots[] = {
      AGX_IOTO_ABI_BUFFER_SLOT_2,  AGX_IOTO_ABI_BUFFER_SLOT_4,
      AGX_IOTO_ABI_BUFFER_SLOT_6,  AGX_IOTO_ABI_BUFFER_SLOT_8,
      AGX_IOTO_ABI_BUFFER_SLOT_50, AGX_IOTO_ABI_BUFFER_SLOT_52,
      AGX_IOTO_ABI_BUFFER_SLOT_54,
   };
   const struct agx_ioto_load_from_fixed request = {
      .native_slot = 7,
      .count_dwords = 2,
      .byte_offset = 0x123,
      .lane_mask = 0xf,
      .cprog_dest_half = 40,
   };
   struct agx_ioto_load_allocation allocation;
   struct fixture f;

   CHECK(fixture_init(&f, AGX_CHIP_G15G, true));
   CHECK(agx3_ioto_load_from_scs_native(&f.core, &request, workspace(&f),
                                        &allocation));
   CHECK(allocation.temp_half == 0 && f.core.sink.length == sizeof(scs_base));
   CHECK(memcmp(f.bytes, scs_base, sizeof(scs_base)) == 0);
   CHECK(f.core.loads[0].base.half == AGX_IOTO_LOAD_SCS_BASE_HALF);
   CHECK(agx3_ioto_load_finish_round_native(&f.core, true, workspace(&f)));
   CHECK(f.core.sink.length == sizeof(gpu0_scs));
   CHECK(memcmp(f.bytes, gpu0_scs, sizeof(gpu0_scs)) == 0);
   CHECK(f.core.scs_base_loaded);
   CHECK(agx3_ioto_load_from_scs_native(&f.core, &request, workspace(&f),
                                        &allocation));
   CHECK(f.core.sink.length == sizeof(gpu0_scs));
   CHECK(agx3_ioto_load_finish_round_native(&f.core, true, workspace(&f)));
   CHECK(f.core.sink.length == sizeof(gpu0_scs) * 2 - sizeof(scs_base));
   CHECK(memcmp(&f.bytes[sizeof(gpu0_scs)], &gpu0_scs[sizeof(scs_base)],
                sizeof(gpu0_scs) - sizeof(scs_base)) == 0);

   CHECK(fixture_init(&f, AGX_CHIP_G17G, false));
   CHECK(agx3_ioto_load_from_scs_native(&f.core, &request, workspace(&f),
                                        &allocation));
   CHECK(memcmp(f.bytes, scs_base, sizeof(scs_base)) == 0);
   CHECK(agx3_ioto_load_finish_round_native(&f.core, true, workspace(&f)));
   CHECK(f.core.sink.length == sizeof(gpu1_scs) + 8);
   CHECK(memcmp(f.bytes, gpu1_scs, sizeof(gpu1_scs)) == 0);

   for (size_t i = 0; i < ARRAY_SIZE(abi_slots); ++i) {
      CHECK(fixture_init(&f, AGX_CHIP_G17G, false));
      CHECK(agx3_ioto_load_from_abi_buffer_native(
         &f.core, abi_slots[i], &request, workspace(&f), &allocation));
      CHECK(f.core.loads[0].base.half == 2u * (unsigned)abi_slots[i]);
      CHECK(!f.core.scs_base_loaded && !f.core.scs_base_ever_loaded);
      CHECK(f.core.abi4_load_pending ==
            (abi_slots[i] == AGX_IOTO_ABI_BUFFER_SLOT_4));
      CHECK(agx3_ioto_load_finish_round_native(&f.core, true, workspace(&f)));
      CHECK(!f.core.abi4_load_pending);
      CHECK(f.core.sink.length == sizeof(gpu1_abi_slot2) + 8);
      if (i == 0)
         CHECK(memcmp(f.bytes, gpu1_abi_slot2, sizeof(gpu1_abi_slot2)) == 0);
      if (i + 1 == ARRAY_SIZE(abi_slots))
         CHECK(memcmp(f.bytes, gpu1_abi_slot54, sizeof(gpu1_abi_slot54)) == 0);
   }

   CHECK(fixture_init(&f, AGX_CHIP_G17G, false));
   CHECK(agx3_ioto_load_from_abi_buffer_native(
      &f.core, AGX_IOTO_ABI_BUFFER_SLOT_4, &request, workspace(&f),
      &allocation));
   CHECK(!agx3_ioto_load_from_scs_native(&f.core, &request, workspace(&f),
                                         &allocation));
   CHECK(agx3_ioto_load_finish_round_native(&f.core, true, workspace(&f)));
   CHECK(agx3_ioto_load_from_scs_native(&f.core, &request, workspace(&f),
                                        &allocation));
   CHECK(!agx3_ioto_load_from_abi_buffer_native(
      &f.core, AGX_IOTO_ABI_BUFFER_SLOT_4, &request, workspace(&f),
      &allocation));

   CHECK(fixture_init(&f, AGX_CHIP_G15G, false));
   CHECK(!agx3_ioto_load_from_scs_native(&f.core, &request, workspace(&f),
                                         &allocation));
   CHECK(!agx3_ioto_load_from_abi_buffer_native(
      &f.core, AGX_IOTO_ABI_BUFFER_SLOT_2, &request, workspace(&f),
      &allocation));
   return true;
}

static bool
test_mem_form_bounds(void)
{
   struct agx3_mem_desc desc = {
      .data = 40,
      .width = AGX3_MEM_W32,
      .mask = 1,
      .base = 44,
      .idx_kind = AGX3_MEM_IDX_IMM,
      .byte_off = 0,
      .slot = 1,
   };
   uint8_t bytes[AGX3_MEM_MAX_LENGTH], length;
   CHECK(agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3B, &desc, 0, bytes,
                                   &length));
   CHECK(!agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3B, &desc, 1, bytes,
                                    &length));
   for (uint8_t ep = 0; ep <= 5; ++ep)
      CHECK(agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &desc, ep, bytes,
                                      &length));
   CHECK(!agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &desc, 6, bytes,
                                    &length));
   return true;
}

static bool
test_cprog_inputs(void)
{
   /* Native G17P copyGprToCprog oracle, driver SHA-256 666816a37045b6dc...
    * Source Register(type=3, half=10, value=1), encoder +0x100 clear.
    * These cover packed partial masks and the odd-TPS-half split. */
   static const struct {
      uint16_t destination;
      uint8_t mask, length;
      uint8_t bytes[AGX3_IOTO_CPROG_COPY_MAX_SIZE];
   } native[] = {
      {0, 1, 10, {0x43, 0x0a, 0x0f, 0x00, 0x22, 0x40, 0x00, 0x14, 0x00, 0x00}},
      {0, 2, 10, {0x43, 0x0a, 0x0f, 0x00, 0x2a, 0x40, 0x00, 0x14, 0x00, 0x00}},
      {0, 3, 10, {0x4b, 0x0b, 0x0f, 0x00, 0x22, 0x40, 0x00, 0x14, 0x00, 0x00}},
      {2, 3, 20, {0x43, 0x0a, 0x0f, 0x00, 0x26, 0x40, 0x00, 0x14, 0x00, 0x00,
                  0x53, 0x0a, 0x0f, 0x00, 0x2a, 0x40, 0x00, 0x14, 0x00, 0x00}},
      {4, 3, 10, {0x5b, 0x0b, 0x0f, 0x00, 0x22, 0x40, 0x00, 0x14, 0x00, 0x00}},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(native); ++i) {
      struct agx3_ioto_cprog_copy_output out;
      const struct agx3_ioto_cprog_copy_desc d = {
         .destination_bytes = native[i].destination,
         .source_half = 10,
         .lane_mask = native[i].mask,
         .source_wait_slot = 1,
      };
      const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G15G, AGX_CHIP_G15S};
      for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
         CHECK(agx3_ioto_pack_cprog_copy(chips[c], &d, &out));
         CHECK(out.length == native[i].length);
         CHECK(out.written_bytes == (native[i].mask == 3 ? 4 : 2));
         CHECK(memcmp(out.bytes, native[i].bytes, sizeof(out.bytes)) == 0);
      }
   }

   const struct agx3_ioto_cprog_copy_desc invalid[] = {
      {1, 0, 3, -1}, {0, 1, 3, -1}, {0, 256, 3, -1},
      {0, 0, 0, -1}, {0, 0, 4, -1}, {0, 0, 3, -2}, {0, 0, 3, 6},
   };
   struct agx3_ioto_cprog_copy_output out, before;
   memset(&out, 0xa5, sizeof(out));
   before = out;
   for (unsigned i = 0; i < ARRAY_SIZE(invalid); ++i) {
      CHECK(!agx3_ioto_pack_cprog_copy(AGX_CHIP_G17P, &invalid[i], &out));
      CHECK(memcmp(&out, &before, sizeof(out)) == 0);
   }

   const struct agx3_ioto_cprog_copy_desc boundary = {65534, 254, 3, -1};
   CHECK(!agx3_ioto_pack_cprog_copy(AGX_CHIP_G17S, &boundary, &out));
   CHECK(!agx3_ioto_pack_cprog_copy(AGX_CHIP_G13G, &boundary, &out));
   CHECK(!agx3_ioto_pack_cprog_copy(AGX_CHIP_G17P, NULL, &out));
   CHECK(memcmp(&out, &before, sizeof(out)) == 0);
   CHECK(!agx3_ioto_pack_cprog_copy(AGX_CHIP_G17P, &boundary, NULL));
   CHECK(agx3_ioto_pack_cprog_copy(AGX_CHIP_G17P, &boundary, &out));
   CHECK(out.length == 20 && out.written_bytes == 4);
   return true;
}

static bool
compare_gpu0_load(struct agx_ioto_inflight_load load)
{
   const struct agx3_mem_desc desc = {
      .data = load.data.half, .width = AGX3_MEM_W32,
      .mask = (1u << load.count_dwords) - 1, .base = load.base.half,
      .idx_kind = AGX3_MEM_IDX_IMM, .byte_off = load.byte_offset, .slot = 2,
   };
   uint8_t expected[AGX3_MEM_MAX_LENGTH], length = 0, slot = 0;
   struct agx_ioto_load_raw_record raw;
   bool reference = agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3B,
                                             &desc, 0, expected, &length);
   CHECK(pack_load(AGX_CHIP_G17P, &load, &raw, &slot) == reference);
   if (reference) {
      CHECK(raw.length == length && slot == 2);
      CHECK(memcmp(raw.bytes, expected, length) == 0);
   }
   return true;
}

static bool
logical_state_unchanged(const struct fixture *f, const struct fixture *before)
{
   return memcmp(&f->core, &before->core, sizeof(f->core)) == 0 &&
          memcmp(f->loads, before->loads, sizeof(f->loads)) == 0 &&
          memcmp(f->cache, before->cache, sizeof(f->cache)) == 0 &&
          memcmp(f->bytes, before->bytes, before->core.sink.length) == 0;
}

static bool
test_cprog_rounds(void)
{
   /* Ready-source copyGprToCprog bytes from native G17P 360.34.5,
    * driver SHA-256 666816a37045b6dc... . The ordinary uniform COPY must
    * leave its source live when the following TPS COPY still reads it. */
   static const struct {
      uint64_t mask;
      unsigned extra_bound;
      uint8_t length;
      uint8_t copies[38];
   } native[] = {
      {0, 0, 8,
       {0xab, 0x04, 0x09, 0x04, 0xbb, 0x06, 0x09, 0x04}},
      {UINT64_C(1) << 20, 10, 18,
       {0xab, 0x04, 0x01, 0x04,
        0x43, 0x04, 0x0f, 0x00, 0x22, 0x00, 0x00, 0x14, 0x00, 0x00,
        0xbb, 0x06, 0x09, 0x04}},
      {UINT64_C(3) << 20, 20, 18,
       {0xab, 0x04, 0x01, 0x04,
        0x4b, 0x05, 0x0f, 0x00, 0x22, 0x00, 0x00, 0x14, 0x00, 0x00,
        0xbb, 0x06, 0x09, 0x04}},
      {(UINT64_C(1) << 20) | (UINT64_C(3) << 22), 30, 38,
       {0xab, 0x04, 0x01, 0x04,
        0x43, 0x04, 0x0f, 0x00, 0x22, 0x00, 0x00, 0x14, 0x00, 0x00,
        0xbb, 0x06, 0x01, 0x04,
        0x43, 0x06, 0x0f, 0x00, 0x26, 0x00, 0x00, 0x14, 0x00, 0x00,
        0x53, 0x06, 0x0f, 0x00, 0x2a, 0x00, 0x00, 0x14, 0x00, 0x00}},
   };
   struct fixture baseline;
   CHECK(fixture_init(&baseline, AGX_CHIP_G17P, true));
   CHECK(queue_two_dwords(&baseline));
   CHECK(agx3_ioto_load_finish_round_native(&baseline.core, true,
                                           workspace(&baseline)));

   for (unsigned n = 0; n < ARRAY_SIZE(native); ++n) {
      /* Exercise both a single finish and an earlier load-only finish. */
      for (unsigned staged = 0; staged < 2; ++staged) {
         struct fixture f;
         struct agx3_ioto_load_packer packer;
         struct agx_ioto_load_emit_ops ops;
         const struct agx_ioto_cprog_inputs inputs = {
            .known = true, .uniform_halfs = {native[n].mask},
         };
         const enum agx_chip chip = (n & 1) ? AGX_CHIP_G15S : AGX_CHIP_G17P;
         CHECK(fixture_init(&f, chip, true));
         CHECK(queue_two_dwords(&f));
         CHECK(agx3_ioto_load_packer_init(&packer, chip));
         packer.cprog_inputs = &inputs;
         agx3_ioto_load_packer_ops(&packer, &ops);
         if (staged) {
            CHECK(agx_ioto_load_finish_round(&f.core, false, &ops,
                                              workspace(&f)));
            CHECK(f.core.sink.length == 18 && f.core.loads[0].processed);
         }
         size_t ordinary, bound;
         CHECK(agx_ioto_load_finish_worst_case_size(&f.core, true, &ordinary));
         CHECK(agx_ioto_load_finish_worst_case_size_with_ops(
            &f.core, true, &ops, &bound));
         CHECK(bound == ordinary + native[n].extra_bound);

         f.core.sink.capacity = f.core.sink.length + bound - 1;
         struct fixture before = f;
         CHECK(!agx_ioto_load_finish_round(&f.core, true, &ops, workspace(&f)));
         CHECK(logical_state_unchanged(&f, &before));

         f.core.sink.capacity++;
         CHECK(agx_ioto_load_finish_round(&f.core, true, &ops, workspace(&f)));
         CHECK(f.core.sink.length == 26 + native[n].length);
         /* Address setup, LDDEV and the existing four NOPs are unchanged. */
         CHECK(memcmp(f.bytes, baseline.bytes, 26) == 0);
         CHECK(memcmp(f.bytes + 26, native[n].copies, native[n].length) == 0);
         CHECK(f.core.load_count == 0 && f.core.cache_count == 0);
         CHECK(f.core.current_gpr_dwords == f.core.initial_gpr_dwords);
      }
   }
   return true;
}

static bool
reject_extra_copy(void *context, enum agx_chip chip,
                  const struct agx_ioto_inflight_load *load, uint8_t dword,
                  struct agx_ioto_load_raw_record records[2], uint8_t *count)
{
   (void)context;
   (void)chip;
   (void)load;
   (void)dword;
   (void)records;
   (void)count;
   return false;
}

static bool
invalid_extra_copy(void *context, enum agx_chip chip,
                   const struct agx_ioto_inflight_load *load, uint8_t dword,
                   struct agx_ioto_load_raw_record records[2], uint8_t *count)
{
   (void)context;
   (void)chip;
   (void)load;
   (void)dword;
   /* An LDDEV must never be accepted in the optional COPY stream. */
   records[0] = (struct agx_ioto_load_raw_record){
      .kind = AGX_IOTO_GPU0_INLINE_LDDEV14, .length = 14,
   };
   *count = 1;
   return true;
}

static bool
test_cprog_round_failures(void)
{
   for (unsigned mode = 0; mode < 9; ++mode) {
      struct fixture f;
      struct agx3_ioto_load_packer packer;
      struct agx_ioto_load_emit_ops ops;
      struct agx_ioto_cprog_inputs inputs = {
         .known = true, .uniform_halfs = {UINT64_C(1) << 20},
      };
      CHECK(fixture_init(&f, AGX_CHIP_G17P, true));
      CHECK(queue_two_dwords(&f));
      CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17P));
      packer.cprog_inputs = &inputs;
      agx3_ioto_load_packer_ops(&packer, &ops);
      switch (mode) {
      case 0: inputs.known = false; break;
      case 1: f.core.fast_path_enabled = true; break;
      case 2: f.core.gpu0_round_nops = false; break;
      case 3: ops.extra_copy_bound = NULL; break;
      case 4: ops.pack_extra_copies = NULL; break;
      case 5: ops.pack_extra_copies = reject_extra_copy; break;
      case 6: ops.pack_extra_copies = invalid_extra_copy; break;
      case 7: f.core.loads[0].lane_mask = 1; break;
      case 8: f.core.chip = packer.chip = AGX_CHIP_G14G; break;
      }
      struct fixture before = f;
      CHECK(!agx_ioto_load_finish_round(&f.core, true, &ops, workspace(&f)));
      CHECK(logical_state_unchanged(&f, &before));
      if (mode == 5 || mode == 6) {
         /* These fail after the ordinary COPY was emitted, so exercise
          * rollback after partial work, not just input validation. */
         CHECK(memcmp(f.bytes + 26, (uint8_t[]){0xab, 0x04, 0x01, 0x04}, 4) == 0);
      }
   }
   return true;
}

static bool
test_gpu0_load_specializations(void)
{
   struct agx_ioto_inflight_load load = absolute_record(0);
   /* Every signed offset at every load width; register fields then varied
    * independently across the full accepted/rejected boundary. */
   for (unsigned count = 1; count <= 4; ++count) {
      load.count_dwords = count;
      for (int offset = -32768; offset <= 32767; ++offset) {
         load.byte_offset = offset;
         CHECK(compare_gpu0_load(load));
      }
      for (unsigned data = 0; data <= 256; ++data) {
         for (unsigned base = 0; base <= 192; ++base) {
            load.data.half = data;
            load.base.half = base;
            load.byte_offset = (int16_t)(data * 193 + base * 79);
            CHECK(compare_gpu0_load(load));
         }
      }
   }

   return true;
}

static bool
test_gpu0_copy_specializations(bool source_kill)
{
   struct agx3_ioto_load_packer packer;
   struct agx_ioto_load_emit_ops ops;
   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17P));
   struct agx_ioto_cprog_inputs inputs = {.known = true};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs.uniform_halfs); ++i)
      inputs.uniform_halfs[i] = UINT64_MAX;
   if (!source_kill)
      packer.cprog_inputs = &inputs;
   agx3_ioto_load_packer_ops(&packer, &ops);
   const struct agx3_field_kv baseline[] = {
      {9, 3}, {10, 2}, {23, 2}, {24, 2}, {27, source_kill},
   };
   /* Exhaust the specialized region and the surrounding extended-form
    * fallback, including the existing ep0 alias at destination 512. */
   for (unsigned dst = 0; dst <= (source_kill ? 513 : 510); ++dst) {
      for (unsigned src = 0; src <= 256; ++src) {
         const struct agx3_field_kv fields[] = {{3, dst}, {16, src}};
         uint8_t expected[32], length = 0;
         bool reference = false;
         unsigned ep;
         for (ep = 0; ep < 2; ++ep) {
            reference = agx3_bind_compose(AGX_ISA_ENCODING_AGX3B, AGX3_MN_copy, ep,
               baseline, ARRAY_SIZE(baseline), fields, ARRAY_SIZE(fields),
               expected, &length);
            if (reference)
               break;
         }
         struct agx_ioto_inflight_load load = absolute_record(0);
         load.data.half = src;
         load.native_slot_half = dst;
         struct agx_ioto_load_raw_record raw;
         CHECK(ops.pack_copy(ops.context, AGX_CHIP_G17P, &load, 0, 3, &raw)
               == reference);
         if (reference) {
            CHECK(raw.length == length);
            CHECK(raw.kind == (ep == 0 ? AGX_IOTO_LOAD_RAW_COPY_EP0 :
                                         AGX_IOTO_LOAD_RAW_COPY_EP1));
            CHECK(memcmp(raw.bytes, expected, length) == 0);
         }
      }
   }
   return true;
}

static bool
test_pack_cprog_copies_null_and_bounds(void)
{
   struct agx3_ioto_load_packer packer;
   struct agx_ioto_load_emit_ops ops;
   struct agx_ioto_cprog_inputs inputs = {
      .known = true,
      .uniform_halfs = {UINT64_C(1) << 20},
   };
   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17P));
   packer.cprog_inputs = &inputs;
   agx3_ioto_load_packer_ops(&packer, &ops);
   CHECK(ops.pack_extra_copies != NULL);

   struct agx_ioto_load_raw_record records[2], records_before[2];
   memset(records, 0xa5, sizeof(records));
   memcpy(records_before, records, sizeof(records));
   uint8_t count = 0x5a;

   /* Negative control: clearing cprog_inputs then passing NULL load must fail
    * closed instead of dereferencing load->data.half. */
   packer.cprog_inputs = NULL;
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, NULL, 0, records,
                                &count));
   CHECK(count == 0x5a);
   CHECK(memcmp(records, records_before, sizeof(records)) == 0);

   /* Negative control: out-of-range dword and invalid register descriptors must
    * still be rejected even when cprog_inputs == NULL. */
   struct agx_ioto_inflight_load bad_load = absolute_record(0);
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &bad_load, 1,
                                records, &count));
   CHECK(count == 0x5a);
   bad_load.data.type = 2;
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &bad_load, 0,
                                records, &count));
   CHECK(count == 0x5a);

   /* Positive control: valid load with cprog_inputs == NULL succeeds with 0. */
   struct agx_ioto_inflight_load good_load = absolute_record(0);
   CHECK(ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &good_load, 0,
                               records, &count));
   CHECK(count == 0);

   /* Negative control: failing agx3_ioto_pack_cprog_copy() (odd source half)
    * must leave *count and records untouched (transactional). */
   packer.cprog_inputs = &inputs;
   struct agx_ioto_inflight_load odd_src = absolute_record(0);
   odd_src.data.half = 1;
   memset(records, 0xa5, sizeof(records));
   memcpy(records_before, records, sizeof(records));
   count = 0x5a;
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &odd_src, 0,
                                records, &count));
   CHECK(count == 0x5a);
   CHECK(memcmp(records, records_before, sizeof(records)) == 0);

   /* Positive control: valid load with active cprog input succeeds and zeroes
    * unused tail bytes in the emitted raw record. */
   memset(records, 0xa5, sizeof(records));
   count = 0x5a;
   CHECK(ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &good_load, 0,
                               records, &count));
   CHECK(count == 1);
   CHECK(records[0].kind == AGX_IOTO_LOAD_RAW_COPY_EP1 &&
         records[0].length == AGX_IOTO_LOAD_GPU0_COPY_MAX_SIZE);
   for (size_t i = records[0].length; i < sizeof(records[0].bytes); ++i)
      CHECK(records[0].bytes[i] == 0);
   return true;
}

static bool
test_indirect_uniform_range_transactional_and_aliasing(void)
{
   struct agx3_cprog_inputs cprog;
   const uint64_t halves[AGX3_CPROG_INPUT_WORDS] = {UINT64_C(0x3) << 4};
   CHECK(agx3_cprog_inputs_init(halves, &cprog));

   /* Positive control: exact capacity succeeds and preserves guard byte. */
   uint8_t ref[256];
   size_t exact = 0;
   CHECK(agx3_ioto_load_indirect_uniform_range_cprog(
      AGX_CHIP_G17P, 20, false, 16, 4, 4, &cprog, ref, sizeof(ref), &exact));
   CHECK(exact > 22 && exact < sizeof(ref));

   uint8_t exact_buf[256];
   memset(exact_buf, 0xa5, sizeof(exact_buf));
   size_t exact_written = 0;
   CHECK(agx3_ioto_load_indirect_uniform_range_cprog(
      AGX_CHIP_G17P, 20, false, 16, 4, 4, &cprog, exact_buf, exact,
      &exact_written));
   CHECK(exact_written == exact);
   CHECK(memcmp(exact_buf, ref, exact) == 0);
   CHECK(exact_buf[exact] == 0xa5);

   /* Positive control: adjacent non-overlapping output, written, and inputs. */
   struct {
      struct agx3_cprog_inputs inputs;
      uint8_t out[256];
      size_t written;
   } adj;
   adj.inputs = cprog;
   memset(adj.out, 0x5c, sizeof(adj.out));
   adj.written = 0;
   CHECK(agx3_ioto_load_indirect_uniform_range_cprog(
      AGX_CHIP_G17P, 20, false, 16, 4, 4, &adj.inputs, adj.out, exact,
      &adj.written));
   CHECK(adj.written == exact);
   CHECK(memcmp(adj.out, ref, exact) == 0);

   /* Positive control: full 512-half worst-case indirect range with every half
    * published as a cprog input fits the local staging buffer cleanly. */
   uint64_t all_halves[AGX3_CPROG_INPUT_WORDS];
   for (unsigned i = 0; i < AGX3_CPROG_INPUT_WORDS; ++i)
      all_halves[i] = UINT64_MAX;
   struct agx3_cprog_inputs all_cprog;
   CHECK(agx3_cprog_inputs_init(all_halves, &all_cprog));
   uint8_t full_buf[10240];
   size_t full_written = 0;
   CHECK(agx3_ioto_load_indirect_uniform_range_cprog(
      AGX_CHIP_G17P, 20, true, 0, 0, 512, &all_cprog, full_buf,
      sizeof(full_buf), &full_written));
   CHECK(full_written > 0 && full_written <= sizeof(full_buf));

   /* Negative control: every short capacity (including capacities large enough
    * for the pointer LDDEV + 4 NOPs) must fail transactionally leaving output
    * and *written completely unchanged. */
   const size_t short_caps[] = {0, 1, 22, 30, exact - 1};
   for (size_t i = 0; i < ARRAY_SIZE(short_caps); ++i) {
      uint8_t buf[256], before[256];
      memset(buf, 0xa5, sizeof(buf));
      memcpy(before, buf, sizeof(buf));
      size_t written = 0xdeadbeefu;
      CHECK(!agx3_ioto_load_indirect_uniform_range_cprog(
         AGX_CHIP_G17P, 20, false, 16, 4, 4, &cprog, buf, short_caps[i],
         &written));
      CHECK(written == 0xdeadbeefu);
      CHECK(memcmp(buf, before, sizeof(buf)) == 0);

      CHECK(!agx3_ioto_load_indirect_uniform_range(
         AGX_CHIP_G17P, 20, 16, 4, 4, buf, short_caps[i] < 24 ? short_caps[i] : 24,
         &written));
      CHECK(written == 0xdeadbeefu);
      CHECK(memcmp(buf, before, sizeof(buf)) == 0);
   }

   /* Negative control: aliased output/inputs, output/written, inputs/written
    * must be rejected without mutating any buffer. */
   union {
      struct agx3_cprog_inputs inputs;
      uint8_t bytes[256];
      size_t written;
   } alias_in;
   memset(&alias_in, 0x33, sizeof(alias_in));
   alias_in.inputs = cprog;
   uint8_t alias_before[sizeof(alias_in)];
   memcpy(alias_before, &alias_in, sizeof(alias_before));
   size_t written = 0x12345678u;
   CHECK(!agx3_ioto_load_indirect_uniform_range_cprog(
      AGX_CHIP_G17P, 20, false, 16, 4, 4, &alias_in.inputs, alias_in.bytes,
      sizeof(alias_in.bytes), &written));
   CHECK(written == 0x12345678u);
   CHECK(memcmp(&alias_in, alias_before, sizeof(alias_before)) == 0);

   _Alignas(size_t) uint8_t alias_wbuf[256], alias_wbefore[256];
   memset(alias_wbuf, 0x6b, sizeof(alias_wbuf));
   memcpy(alias_wbefore, alias_wbuf, sizeof(alias_wbuf));
   size_t *aliased_written = (size_t *)(void *)(alias_wbuf + 16);
   CHECK(!agx3_ioto_load_indirect_uniform_range(
      AGX_CHIP_G17P, 20, 16, 4, 4, alias_wbuf, sizeof(alias_wbuf),
      aliased_written));
   CHECK(memcmp(alias_wbuf, alias_wbefore, sizeof(alias_wbuf)) == 0);

   CHECK(!agx3_ioto_load_indirect_uniform_range_cprog(
      AGX_CHIP_G17P, 20, false, 16, 4, 4, &alias_in.inputs, exact_buf,
      sizeof(exact_buf), &alias_in.written));
   CHECK(memcmp(&alias_in, alias_before, sizeof(alias_before)) == 0);
   return true;
}

static bool
test_callback_transactional_aliasing_and_tail_zeroing(void)
{
   struct agx3_ioto_load_packer packer;
   struct agx_ioto_load_emit_ops ops;
   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17P));
   agx3_ioto_load_packer_ops(&packer, &ops);

   /* Negative control: failing pack_load and pack_copy must leave caller's
    * record and signal_slot unchanged instead of zeroing record first. */
   struct agx_ioto_load_raw_record raw, raw_before;
   memset(&raw, 0xa5, sizeof(raw));
   raw_before = raw;
   uint8_t slot = 0x77;
   struct agx_ioto_inflight_load bad_base = absolute_record(0);
   bad_base.base.half = 190;
   CHECK(!ops.pack_load(ops.context, AGX_CHIP_G17P, &bad_base, &raw, &slot));
   CHECK(slot == 0x77);
   CHECK(memcmp(&raw, &raw_before, sizeof(raw)) == 0);

   struct agx_ioto_inflight_load bad_dst = absolute_record(0);
   bad_dst.data.half = 256;
   CHECK(!ops.pack_copy(ops.context, AGX_CHIP_G17P, &bad_dst, 0, 3, &raw));
   CHECK(memcmp(&raw, &raw_before, sizeof(raw)) == 0);

   /* Negative control: aliased signal_slot inside record must be rejected
    * without corrupting record. */
   struct agx_ioto_inflight_load good = absolute_record(0);
   memset(&raw, 0xa5, sizeof(raw));
   raw_before = raw;
   CHECK(!ops.pack_load(ops.context, AGX_CHIP_G17P, &good, &raw, &raw.bytes[0]));
   CHECK(memcmp(&raw, &raw_before, sizeof(raw)) == 0);

   /* Negative control: aliased desc/output in agx3_ioto_pack_cprog_copy must
    * be rejected without mutating memory. */
   union {
      struct agx3_ioto_cprog_copy_desc desc;
      struct agx3_ioto_cprog_copy_output out;
   } alias_copy;
   memset(&alias_copy, 0, sizeof(alias_copy));
   alias_copy.desc = (struct agx3_ioto_cprog_copy_desc){
      .destination_bytes = 0,
      .source_half = 10,
      .lane_mask = 3,
      .source_wait_slot = -1,
   };
   uint8_t alias_copy_before[sizeof(alias_copy)];
   memcpy(alias_copy_before, &alias_copy, sizeof(alias_copy_before));
   CHECK(!agx3_ioto_pack_cprog_copy(AGX_CHIP_G17P, &alias_copy.desc,
                                    &alias_copy.out));
   CHECK(memcmp(&alias_copy, alias_copy_before, sizeof(alias_copy_before)) == 0);

   /* Negative control + positive control: pack_cprog_copy must zero unused
    * tail bytes in records[i].bytes and reject aliased records/count. */
   const enum agx_chip cprog_chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17G};
   for (size_t c = 0; c < ARRAY_SIZE(cprog_chips); ++c) {
      CHECK(agx3_ioto_load_packer_init(&packer, cprog_chips[c]));
      agx3_ioto_load_packer_ops(&packer, &ops);
      struct agx_ioto_inflight_load cload = absolute_record(0);
      cload.cprog_input_mask = 0x3;
      cload.cprog_input_tps_half = 8;

      struct agx_ioto_load_raw_record recs[2], recs_before[2];
      memset(recs, 0xa5, sizeof(recs));
      memcpy(recs_before, recs, sizeof(recs));
      CHECK(!ops.pack_cprog_copy(ops.context, cprog_chips[c], &cload, 0, recs,
                                 &recs[0].bytes[0]));
      CHECK(memcmp(recs, recs_before, sizeof(recs)) == 0);

      uint8_t cnt = 0x5a;
      CHECK(ops.pack_cprog_copy(ops.context, cprog_chips[c], &cload, 0, recs,
                                &cnt));
      CHECK(cnt == 1);
      const unsigned expected_len = cprog_chips[c] == AGX_CHIP_G17G ? 8u : 10u;
      CHECK(recs[0].kind == AGX_IOTO_LOAD_RAW_COPY_EP1 &&
            recs[0].length == expected_len);
      for (size_t i = expected_len; i < sizeof(recs[0].bytes); ++i)
         CHECK(recs[0].bytes[i] == 0);
   }

   /* Positive control: adjacent non-overlapping desc/output succeeds. */
   struct {
      struct agx3_ioto_cprog_copy_desc desc;
      struct agx3_ioto_cprog_copy_output out;
   } adj_copy = {
      .desc = {
         .destination_bytes = 0,
         .source_half = 10,
         .lane_mask = 3,
         .source_wait_slot = -1,
      },
   };
   CHECK(agx3_ioto_pack_cprog_copy(AGX_CHIP_G17P, &adj_copy.desc,
                                   &adj_copy.out));
   CHECK(adj_copy.out.length == 10 && adj_copy.out.written_bytes == 4);

   /* Negative controls: packer / cprog_inputs / bytes aliasing across all
    * agx_ioto_load_emit_ops callbacks must fail closed without mutation. */
   const struct agx_ioto_cprog_inputs cprog_in = {
      .known = true,
      .uniform_halfs = {UINT64_C(0x3) << 20},
   };
   union {
      struct agx3_ioto_load_packer packer;
      struct agx_ioto_load_raw_record raw[2];
      size_t bytes;
      uint8_t u8;
   } alias_pkt;
   memset(&alias_pkt, 0, sizeof(alias_pkt));
   CHECK(agx3_ioto_load_packer_init(&alias_pkt.packer, AGX_CHIP_G17P));
   alias_pkt.packer.cprog_inputs = &cprog_in;
   agx3_ioto_load_packer_ops(&alias_pkt.packer, &ops);
   uint8_t pkt_before[sizeof(alias_pkt)];
   memcpy(pkt_before, &alias_pkt, sizeof(pkt_before));

   struct agx_ioto_inflight_load ok_load = absolute_record(0);
   ok_load.cprog_input_mask = 0x3;
   ok_load.cprog_input_tps_half = 8;
   uint8_t out_slot = 0x55, out_cnt = 0x66;
   struct agx_ioto_load_raw_record out_recs[2];
   memset(out_recs, 0xaa, sizeof(out_recs));

   CHECK(!ops.pack_load(ops.context, AGX_CHIP_G17P, &ok_load, &alias_pkt.raw[0],
                        &out_slot));
   CHECK(!ops.pack_load(ops.context, AGX_CHIP_G17P, &ok_load, &out_recs[0],
                        &alias_pkt.u8));
   CHECK(!ops.pack_copy(ops.context, AGX_CHIP_G17P, &ok_load, 0, 3,
                        &alias_pkt.raw[0]));
   CHECK(!ops.pack_cprog_copy(ops.context, AGX_CHIP_G17P, &ok_load, 0,
                              alias_pkt.raw, &out_cnt));
   CHECK(!ops.pack_cprog_copy(ops.context, AGX_CHIP_G17P, &ok_load, 0, out_recs,
                              &alias_pkt.u8));
   CHECK(!ops.extra_copy_bound(ops.context, AGX_CHIP_G17P, &ok_load,
                               &alias_pkt.bytes));
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &ok_load, 0,
                                alias_pkt.raw, &out_cnt));
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &ok_load, 0,
                                out_recs, &alias_pkt.u8));
   CHECK(memcmp(&alias_pkt, pkt_before, sizeof(pkt_before)) == 0);

   union {
      struct agx_ioto_cprog_inputs inputs;
      struct agx_ioto_load_raw_record raw[2];
      size_t bytes;
      uint8_t u8;
   } alias_cp;
   memset(&alias_cp, 0, sizeof(alias_cp));
   alias_cp.inputs = cprog_in;
   uint8_t cp_before[sizeof(alias_cp)];
   memcpy(cp_before, &alias_cp, sizeof(cp_before));
   CHECK(agx3_ioto_load_packer_init(&packer, AGX_CHIP_G17P));
   packer.cprog_inputs = &alias_cp.inputs;
   agx3_ioto_load_packer_ops(&packer, &ops);
   CHECK(!ops.extra_copy_bound(ops.context, AGX_CHIP_G17P, &ok_load,
                               &alias_cp.bytes));
   CHECK(!ops.pack_copy(ops.context, AGX_CHIP_G17P, &ok_load, 0, 3,
                        &alias_cp.raw[0]));
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &ok_load, 0,
                                alias_cp.raw, &out_cnt));
   CHECK(!ops.pack_extra_copies(ops.context, AGX_CHIP_G17P, &ok_load, 0,
                                out_recs, &alias_cp.u8));
   CHECK(memcmp(&alias_cp, cp_before, sizeof(cp_before)) == 0);

   /* Positive control: non-aliased extra_copy_bound succeeds cleanly. */
   size_t bound_bytes = 0;
   CHECK(ops.extra_copy_bound(ops.context, AGX_CHIP_G17P, &ok_load,
                              &bound_bytes));
   CHECK(bound_bytes > 0);
   return true;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (strcmp(argv[1], "--check-cprog-copies-null") == 0)
         return test_pack_cprog_copies_null_and_bounds() ? 0 : 1;
      if (strcmp(argv[1], "--check-indirect-transactional") == 0)
         return test_indirect_uniform_range_transactional_and_aliasing() ? 0 : 1;
      if (strcmp(argv[1], "--check-callback-transactional") == 0)
         return test_callback_transactional_aliasing_and_tail_zeroing() ? 0 : 1;
      fprintf(stderr, "unknown check: %s\n", argv[1]);
      return 2;
   }
   if (!test_target_gate() || !test_load_records() || !test_copy_records() ||
       !test_native_rounds() || !test_native_direct_sources() ||
       !test_mem_form_bounds() || !test_cprog_inputs() || !test_cprog_rounds() ||
       !test_cprog_round_failures() || !test_gpu0_load_specializations() ||
       !test_gpu0_copy_specializations(false) ||
       !test_gpu0_copy_specializations(true) ||
       !test_pack_cprog_copies_null_and_bounds() ||
       !test_indirect_uniform_range_transactional_and_aliasing() ||
       !test_callback_transactional_aliasing_and_tail_zeroing())
      return 1;
   printf("agx3_ioto_load_packer: %u checks passed\n", checks);
   return 0;
}
