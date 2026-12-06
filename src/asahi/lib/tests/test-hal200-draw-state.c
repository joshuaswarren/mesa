/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * agx_hal200_draw_state_pack() against the state blocks Borealis ("vk") and
 * the Gallium driver ("gl") emitted before either used it. Each vector is a
 * description and the bytes the driver's own builder produced for it under
 * the DRM shim: the bind group, the viewport record, then the scissor and
 * depth-bias records. They were chosen from dEQP-VK and an offscreen GL test
 * so that every value each driver gave a field appears at least once.
 */

#include "agx_hal200_draw_state.h"

#include <stdio.h>
#include <string.h>

static const struct {
   /* The chip the driver ran as. */
   enum agx_chip chip;
   const char *driver;
   struct agx_hal200_draw_state state;
   const char *bytes;
} vectors[] = {
#include "test-hal200-draw-state-vectors.h"
};

static unsigned failures;

#define CHECK(x)                                                              \
   do {                                                                       \
      if (!(x)) {                                                             \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);              \
         failures++;                                                          \
      }                                                                       \
   } while (0)

static size_t
flatten(const struct agx_hal200_draw_state_packed *packed, uint8_t *out)
{
   size_t size = 0;
   memcpy(out, packed->bind_group, sizeof(packed->bind_group));
   size += sizeof(packed->bind_group);
   memcpy(out + size, packed->viewport.bytes, packed->viewport.length);
   size += packed->viewport.length;
   memcpy(out + size, packed->scissors,
          packed->viewport_count * sizeof(packed->scissors[0]));
   size += packed->viewport_count * sizeof(packed->scissors[0]);
   memcpy(out + size, packed->depth_bias,
          packed->viewport_count * sizeof(packed->depth_bias[0]));
   size += packed->viewport_count * sizeof(packed->depth_bias[0]);
   return size;
}

static void
check_null_fragment(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_ppp_hal200_fragment_fields fields;
   memset(&fields, 0xa5, sizeof(fields));
   CHECK(!agx_hal200_draw_state_fragment_fields(vectors[0].chip, NULL, &fields));
   CHECK(fields.resource_counts == 0 && fields.varying_table == 0 &&
         fields.stage_program == 0);
   CHECK(!agx_hal200_draw_state_fragment_fields(vectors[0].chip, &state, NULL));
}

static void
check_null_viewports(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_hal200_draw_state_packed packed;
   memset(&packed, 0xa5, sizeof(packed));
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, NULL, &packed));
   CHECK(packed.viewport_count == 0);
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, NULL));
}

static void
check_null_bind_group(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_hal200_draw_state_packed packed;
   memset(&packed, 0xa5, sizeof(packed));
   CHECK(!agx_hal200_draw_state_pack_bind_group(vectors[0].chip, NULL, &packed));
   CHECK(!agx_hal200_draw_state_pack_bind_group(vectors[0].chip, &state, NULL));
}

static void
check_region_clip_min(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_hal200_draw_state_packed packed;

   /* Exact maximum representable 9-bit min tile coordinate (511 * 32 + 31). */
   state.viewports[0].min_x = 16383;
   state.viewports[0].min_y = 16383;
   state.viewports[0].max_x = 16384;
   state.viewports[0].max_y = 16384;
   CHECK(agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == state.viewport_count);

   /* Empty viewport at the right/bottom framebuffer edge (min == max == 16384)
    * alongside a valid viewport must succeed and preserve the valid viewport. */
   state = vectors[0].state;
   state.viewport_count = 2;
   state.viewports[0].min_x = 0;
   state.viewports[0].max_x = 256;
   state.viewports[0].min_y = 0;
   state.viewports[0].max_y = 256;
   state.viewports[1] = state.viewports[0];
   state.viewports[1].min_x = 16384;
   state.viewports[1].max_x = 16384;
   CHECK(agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 2);

   state.viewports[1] = state.viewports[0];
   state.viewports[1].min_y = 16384;
   state.viewports[1].max_y = 16384;
   CHECK(agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 2);

   /* Genuinely out-of-range coordinates (> 16384 or nonempty min >= 16384) must
    * still be rejected. */
   state = vectors[0].state;
   state.viewports[0].min_x = 16385;
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);

   state = vectors[0].state;
   state.viewports[0].min_y = 16385;
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);

   state = vectors[0].state;
   state.viewports[0].min_x = 16384;
   state.viewports[0].max_x = 16385;
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);
}

static void
check_region_clip_max(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_hal200_draw_state_packed packed;

   state.viewports[0].max_x = 16385;
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);

   state = vectors[0].state;
   state.viewports[0].max_y = 16385;
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);
}

static void
check_region_clip_wrap(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_hal200_draw_state_packed packed;

   /* UINT32_MAX wraps DIV_ROUND_UP(max_x, 32) to 0 without an upfront bound. */
   state.viewports[0].max_x = UINT32_MAX;
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);

   state = vectors[0].state;
   state.viewports[0].max_y = UINT32_MAX;
   CHECK(!agx_hal200_draw_state_pack_viewports(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);
}

static void
check_nr_bindings(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_ppp_hal200_fragment_fields fields;
   struct agx_hal200_draw_state_packed packed;

   /* Exact 7-bit hardware CF binding count maximum (0x7f). */
   state.nr_bindings = 0x7f;
   CHECK(agx_hal200_draw_state_fragment_fields(vectors[0].chip, &state, &fields));
   CHECK(fields.resource_counts == (UINT32_C(0x7f) << 16));
   CHECK(agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));

   /* 0x80 exceeds the 7-bit field; 0x10000 wraps nr_bindings << 16 to 0. */
   const uint32_t bad_counts[] = {0x80u, 0xffffu, 0x10000u, UINT32_MAX};
   for (unsigned i = 0; i < sizeof(bad_counts) / sizeof(bad_counts[0]); ++i) {
      state = vectors[0].state;
      state.nr_bindings = bad_counts[i];
      memset(&fields, 0xa5, sizeof(fields));
      CHECK(!agx_hal200_draw_state_fragment_fields(vectors[0].chip, &state,
                                                   &fields));
      CHECK(fields.resource_counts == 0 && fields.varying_table == 0 &&
            fields.stage_program == 0);
      CHECK(!agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));
   }
}

static void
check_frag_chip(void)
{
   struct agx_hal200_draw_state state = vectors[0].state;
   state.fragment_ti_resources = false;
   const enum agx_chip bad_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
      AGX_CHIP_UNKNOWN,
   };
   for (unsigned i = 0; i < sizeof(bad_chips) / sizeof(bad_chips[0]); ++i) {
      struct agx_ppp_hal200_fragment_fields fields;
      memset(&fields, 0xa5, sizeof(fields));
      CHECK(!agx_hal200_draw_state_fragment_fields(bad_chips[i], &state,
                                                   &fields));
      CHECK(fields.resource_counts == 0 && fields.varying_table == 0 &&
            fields.stage_program == 0);
   }
}

static void
check_stencil_oob(void)
{
   struct agx_hal200_draw_state_packed packed;

   for (unsigned face = 0; face < 2; ++face) {
      for (unsigned field = 0; field < 4; ++field) {
         struct agx_hal200_draw_state state = vectors[0].state;
         struct agx_hal200_stencil_face *sf =
            face == 0 ? &state.stencil_front : &state.stencil_back;
         sf->enabled = true;
         sf->compare = 0;
         sf->fail = 0;
         sf->depth_fail = 0;
         sf->pass = 0;
         if (field == 0)
            sf->compare = 8;
         else if (field == 1)
            sf->fail = 8;
         else if (field == 2)
            sf->depth_fail = 8;
         else
            sf->pass = 8;
         CHECK(!agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));
      }
   }
}

int
main(int argc, char **argv)
{
   if (argc == 2) {
      if (!strcmp(argv[1], "--check-null-fragment")) {
         check_null_fragment();
      } else if (!strcmp(argv[1], "--check-null-viewports")) {
         check_null_viewports();
      } else if (!strcmp(argv[1], "--check-null-bind-group")) {
         check_null_bind_group();
      } else if (!strcmp(argv[1], "--check-region-clip-min")) {
         check_region_clip_min();
      } else if (!strcmp(argv[1], "--check-region-clip-max")) {
         check_region_clip_max();
      } else if (!strcmp(argv[1], "--check-region-clip-wrap")) {
         check_region_clip_wrap();
      } else if (!strcmp(argv[1], "--check-nr-bindings")) {
         check_nr_bindings();
      } else if (!strcmp(argv[1], "--check-frag-chip")) {
         check_frag_chip();
      } else if (!strcmp(argv[1], "--check-stencil-oob")) {
         check_stencil_oob();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      return failures != 0;
   }

   for (unsigned v = 0; v < sizeof(vectors) / sizeof(vectors[0]); ++v) {
      const struct agx_hal200_draw_state *state = &vectors[v].state;
      uint8_t bytes[sizeof(struct agx_hal200_draw_state_packed)];
      char hex[2 * sizeof(bytes) + 1];

      /* The chips agx_chip_native_agx3() names share every record, so the
       * bytes one of them was given are the bytes all of them get. Every
       * other chip is refused. */
      for (unsigned c = 0; c < AGX_CHIP_UNKNOWN; ++c) {
         const enum agx_chip chip = (enum agx_chip)c;
         struct agx_hal200_draw_state_packed packed;
         if (!agx_chip_native_agx3(chip)) {
            CHECK(!agx_hal200_draw_state_pack(chip, state, &packed));
            continue;
         }

         if (!agx_hal200_draw_state_pack(chip, state, &packed)) {
            fprintf(stderr, "vector %u (%s) refused on chip %u\n", v,
                    vectors[v].driver, chip);
            failures++;
            continue;
         }

         const size_t size = flatten(&packed, bytes);
         for (size_t i = 0; i < size; ++i)
            snprintf(&hex[2 * i], 3, "%02x", bytes[i]);
         if (strcmp(hex, vectors[v].bytes)) {
            fprintf(stderr, "vector %u (%s) on chip %u:\n  got  %s\n  want %s\n",
                    v, vectors[v].driver, chip, hex, vectors[v].bytes);
            failures++;
         }

         /* The fragment record packed again from its fields, as a driver
          * does for a new fragment program. */
         struct agx_ppp_hal200_fragment_fields fragment;
         struct agx_ppp_hal200_graphics_core record;
         CHECK(agx_hal200_draw_state_fragment_fields(chip, state,
                                                     &fragment));
         CHECK(agx_ppp_hal200_fragment_core_pack(chip, &fragment,
                                                 &record));
         CHECK(record.length == AGX_PPP_HAL200_FS_LENGTH &&
               !memcmp(record.bytes, packed.bind_group, record.length));

         /* The bind group packed alone from a kept raster control, as a
          * driver that kept the viewport half does, and the CULL word. */
         struct agx_hal200_draw_state_packed bind_only;
         bind_only.raster_control = packed.raster_control;
         CHECK(agx_hal200_draw_state_pack_bind_group(chip, state, &bind_only));
         CHECK(!memcmp(bind_only.bind_group, packed.bind_group,
                       sizeof(packed.bind_group)) &&
               bind_only.cull == packed.cull);
         CHECK(!memcmp(&packed.bind_group[AGX_HAL200_CULL_OFFSET + 4],
                       &packed.cull, sizeof(packed.cull)));

         /* The upload is the state block followed by the varying record,
          * with a tail that points into it. */
         uint8_t block[AGX_G17P_BIND_GROUP_BYTES +
                       AGX_PPP_VIEWPORT_PAYLOAD_MAX_LENGTH +
                       AGX_G17P_VARYING_RECORD_BYTES];
         struct agx_vdm_hal200_bind_tail tail;
         struct agx_vdm_hal200_bind_pair pairs[AGX_VDM_HAL200_BIND_COUNT];
         const size_t block_size = agx_hal200_draw_state_size(&packed);
         CHECK(block_size == sizeof(packed.bind_group) +
                                packed.viewport.length +
                                AGX_G17P_VARYING_RECORD_BYTES);
         CHECK(agx_hal200_draw_state_upload(&packed, block, block_size,
                                            0x00c40040, &tail));
         CHECK(!memcmp(block, bytes,
                       sizeof(packed.bind_group) + packed.viewport.length));
         CHECK(agx_vdm_hal200_bind_tail_unpack(chip, tail.bytes,
                                               tail.length, pairs));
         CHECK(pairs[1].context_offset == 0x00c40040 &&
               pairs[0].context_offset ==
                  0x00c40040 + block_size - AGX_G17P_VARYING_RECORD_BYTES);
      }

   }

   /* A state the records cannot express is refused, after the scissor and
    * depth-bias records were written. */
   struct agx_hal200_draw_state state = vectors[0].state;
   struct agx_hal200_draw_state_packed good, packed;
   CHECK(agx_hal200_draw_state_pack(vectors[0].chip, &state, &good));

   /* The viewport count belongs to the viewport record only. The bind
    * group's output record has a word that repeats every primitive: with
    * N - 1 there, G16 rasterized each one min(N, 8) times, at viewport 0
    * when the vertex program wrote no viewport index and at the indexed
    * viewport when it did, so a blended draw blended that many times. */
   for (unsigned i = 0; i < sizeof(vectors) / sizeof(vectors[0]); ++i) {
      struct agx_hal200_draw_state one = vectors[i].state;
      struct agx_hal200_draw_state many = vectors[i].state;
      struct agx_hal200_draw_state_packed one_vp, many_vp;
      one.viewport_count = 1;
      many.viewport_count = AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS;
      for (unsigned v = 1; v < many.viewport_count; ++v)
         many.viewports[v] = many.viewports[0];
      CHECK(agx_hal200_draw_state_pack(vectors[i].chip, &one, &one_vp));
      CHECK(agx_hal200_draw_state_pack(vectors[i].chip, &many, &many_vp));
      CHECK(!memcmp(one_vp.bind_group, many_vp.bind_group,
                    sizeof(one_vp.bind_group)));
      CHECK(one_vp.viewport_count == 1);
      CHECK(many_vp.viewport_count == AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS);
      CHECK(one_vp.viewport.length != many_vp.viewport.length ||
            memcmp(one_vp.viewport.bytes, many_vp.viewport.bytes,
                   one_vp.viewport.length));
   }

   state.viewport_count = 0;
   CHECK(!agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);
   state.viewport_count = AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS + 1;
   CHECK(!agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));
   CHECK(packed.viewport_count == 0);

   static const struct {
      size_t offset;
      uint32_t value;
   } bad[] = {
      {offsetof(struct agx_hal200_draw_state, fragment_control),
       UINT32_C(4) << 29},
      {offsetof(struct agx_hal200_draw_state, vertex_output_select), 0x80000},
      {offsetof(struct agx_hal200_draw_state, vertex_output_size), 0x100},
      {offsetof(struct agx_hal200_draw_state, conservative_depth), 4},
      {offsetof(struct agx_hal200_draw_state, depth_compare), 8},
      {offsetof(struct agx_hal200_draw_state, line_width), 0x100},
      {offsetof(struct agx_hal200_draw_state, polygon_mode), 3},
      {offsetof(struct agx_hal200_draw_state, object_type), 3},
      {offsetof(struct agx_hal200_draw_state, cull_mode), 4},
      {offsetof(struct agx_hal200_draw_state, provoking), 3},
      {offsetof(struct agx_hal200_draw_state, occlusion_mode), 1},
      {offsetof(struct agx_hal200_draw_state, occlusion_index), 32768},
   };
   for (unsigned i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
      state = vectors[0].state;
      memcpy((uint8_t *)&state + bad[i].offset, &bad[i].value,
             sizeof(bad[i].value));
      memset(&packed, 0xa5, sizeof(packed));
      if (agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed)) {
         fprintf(stderr, "bad state %u accepted\n", i);
         failures++;
      }
      CHECK(packed.viewport_count == good.viewport_count);
      CHECK(!memcmp(packed.scissors[0], good.scissors[0],
                    sizeof(good.scissors[0])));
      CHECK(!memcmp(packed.depth_bias[0], good.depth_bias[0],
                    sizeof(good.depth_bias[0])));
   }

   state = vectors[0].state;
   state.fragment_program |= 0x20;
   CHECK(!agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));
   state = vectors[0].state;
   state.varying_table |= 0x20;
   CHECK(!agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));
   state = vectors[0].state;
   state.fragment_ti_resources = true;
   state.fragment_ti_spill_bytes = 0x100000;
   CHECK(!agx_hal200_draw_state_pack(vectors[0].chip, &state, &packed));

   check_null_fragment();
   check_null_viewports();
   check_null_bind_group();
   check_region_clip_min();
   check_region_clip_max();
   check_region_clip_wrap();
   check_nr_bindings();
   check_frag_chip();
   check_stencil_oob();

   return failures != 0;
}
