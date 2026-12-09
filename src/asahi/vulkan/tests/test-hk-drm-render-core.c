/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_drm_render_core.h"

#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static void
test_uapi_extension_layout(void)
{
   static_assert(DRM_ASAHI_RENDER_RSRC_SPEC_HI == (1U << 4),
                 "resource-specifier high-tail flag ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render,
                          bg_eot_rsrc_spec_hi) == 240,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render,
                          bg_eot_partial_rsrc_spec_hi) == 244,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render, bg_rsrc_spec_hi) == 248,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render,
                          bg_partial_rsrc_spec_hi) == 252,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render, ts_frag_end_copies) ==
                    256,
                 "append-only render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_render) == 320,
                 "extended render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_render_with_prior) == 336,
                 "exact-prior render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_compute) == 128,
                 "compute command ABI");

   /* The G18 commands embed the complete render/compute command. */
   static_assert(sizeof(struct drm_asahi_cmd_render_with_ray_query) == 448,
                 "ray-query render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render_g18, resources) == 448,
                 "G18 render resources ABI");
   static_assert(sizeof(struct drm_asahi_cmd_render_g18) == 528,
                 "G18 render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_compute_with_prior) == 200,
                 "exact-prior compute command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_compute_g18, resources) == 200,
                 "G18 compute resources ABI");
   static_assert(sizeof(struct drm_asahi_cmd_compute_g18) == 264,
                 "G18 compute command ABI");
   static_assert(DRM_ASAHI_RENDER_G18_RESOURCES == (1U << 25),
                 "G18 render flag ABI");
   static_assert(DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE == (1U << 18),
                 "compute texture-state flag ABI");
   static_assert(DRM_ASAHI_COMPUTE_G18_RESOURCES == (1U << 19),
                 "G18 compute flag ABI");
   static_assert(DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH == (1ULL << 31),
                 "G18 graphics scratch feature ABI");
   static_assert(DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES == (1ULL << 32),
                 "G18 native tile samples feature ABI");
   static_assert(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES == (1ULL << 52),
                 "G18 compute resources feature ABI");
}

static void
test_exact_g17p_specs(void)
{
   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.flags = DRM_ASAHI_RENDER_VERTEX_SCRATCH;
   cmd.bg.usc = UINT32_C(0x12345644);
   cmd.eot.usc = UINT32_C(0x23456784);

   const struct hk_drm_render_resource_specs specs = {
      .bg = UINT64_C(0x0007800000000040),
      .eot = UINT64_C(0x8),
      .partial_bg = UINT64_C(0x0007800000000040),
      .partial_eot = UINT64_C(0x8),
   };
   hk_drm_render_resource_specs_pack(&specs, &cmd);

   assert(cmd.bg.rsrc_spec == UINT32_C(0x40));
   assert(cmd.eot.rsrc_spec == UINT32_C(0x8));
   assert(cmd.partial_bg.rsrc_spec == UINT32_C(0x40));
   assert(cmd.partial_eot.rsrc_spec == UINT32_C(0x8));
   assert(cmd.bg_eot_rsrc_spec_hi == 0);
   assert(cmd.bg_eot_partial_rsrc_spec_hi == 0);
   assert(cmd.bg_rsrc_spec_hi == UINT32_C(0x00078000));
   assert(cmd.bg_partial_rsrc_spec_hi == UINT32_C(0x00078000));
   assert(cmd.flags == (DRM_ASAHI_RENDER_VERTEX_SCRATCH |
                        DRM_ASAHI_RENDER_RSRC_SPEC_HI));
   assert(cmd.bg.usc == UINT32_C(0x12345644));
   assert(cmd.eot.usc == UINT32_C(0x23456784));
}

static void
test_field_order_and_flag_clear(void)
{
   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0, sizeof(cmd));
   const struct hk_drm_render_resource_specs distinct = {
      .bg = UINT64_C(0x1111111122222222),
      .eot = UINT64_C(0x3333333344444444),
      .partial_bg = UINT64_C(0x5555555566666666),
      .partial_eot = UINT64_C(0x7777777788888888),
   };
   hk_drm_render_resource_specs_pack(&distinct, &cmd);
   assert(cmd.bg_eot_rsrc_spec_hi == UINT32_C(0x33333333));
   assert(cmd.bg_eot_partial_rsrc_spec_hi == UINT32_C(0x77777777));
   assert(cmd.bg_rsrc_spec_hi == UINT32_C(0x11111111));
   assert(cmd.bg_partial_rsrc_spec_hi == UINT32_C(0x55555555));
   assert(cmd.eot.rsrc_spec == UINT32_C(0x44444444));
   assert(cmd.partial_eot.rsrc_spec == UINT32_C(0x88888888));
   assert(cmd.bg.rsrc_spec == UINT32_C(0x22222222));
   assert(cmd.partial_bg.rsrc_spec == UINT32_C(0x66666666));
   assert(cmd.flags & DRM_ASAHI_RENDER_RSRC_SPEC_HI);

   const struct hk_drm_render_resource_specs low_only = {
      .bg = 1,
      .eot = 2,
      .partial_bg = 3,
      .partial_eot = 4,
   };
   hk_drm_render_resource_specs_pack(&low_only, &cmd);
   assert((cmd.flags & DRM_ASAHI_RENDER_RSRC_SPEC_HI) == 0);
   assert(cmd.bg_eot_rsrc_spec_hi == 0);
   assert(cmd.bg_eot_partial_rsrc_spec_hi == 0);
   assert(cmd.bg_rsrc_spec_hi == 0);
   assert(cmd.bg_partial_rsrc_spec_hi == 0);
}

static void
test_submit_command_limit(void)
{
   assert(hk_drm_submit_command_limit(false, 64) == 1);
   assert(hk_drm_submit_command_limit(true, 64) == 64);
   assert(hk_drm_submit_command_limit(true, 32) == 32);
   assert(hk_drm_submit_command_limit(true, 1) == 1);
   assert(hk_drm_submit_command_limit(false, 0) == 1);
}

static void
test_g17p_zls_pixels_follow_backing_storage(void)
{
   /* Native M5 color has no ZLS dimensions; D32 clear/store is ff00ff.
    * Keep the G17P representation unchanged below. */
   assert(hk_drm_m5_zls_pixels(256, 256, 0, 0, 0, 0) == 0);
   assert(hk_drm_m5_zls_pixels(256, 256, 0x100000c8000,
                              0x10000108000, 0, 0) == 0x00ff00ff);
   assert(hk_drm_m5_zls_pixels(256, 256, 0x100000c8000, 0, 0, 0) ==
          0x00ff00ff);
   /* All 303 colour-only records in the valid G17P corpus have a zero
    * dimension register beside four null depth/stencil addresses.  This is
    * true for both the main and partial render phases. */
   for (unsigned phase = 0; phase < 2; ++phase) {
      (void)phase;
      assert(hk_drm_g17p_zls_pixels(0, 0, 0, 0, 0, 0) == 0);
      assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0, 0, 0) == 0);
      assert(hk_drm_g17p_zls_pixels(2408, 1506, 0, 0, 0, 0) == 0);
   }

   /* Every valid native record with non-zero dimensions also publishes at
    * least one Z/S mapping.  Either a depth or stencil plane is sufficient. */
   const uint32_t pixels_32 = UINT32_C(0x000f801f);
   assert(hk_drm_g17p_zls_pixels(32, 32, 0x1000, 0, 0, 0) ==
          pixels_32);
   assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0, 0x2000, 0) ==
          pixels_32);

   /* Count a metadata-only witness as active rather than silently emitting
    * the inactive tuple.  Such a tuple would be malformed, but fail closed. */
   assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0x3000, 0, 0) ==
          pixels_32);
   assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0, 0, 0x4000) ==
          pixels_32);
}

static void
test_g17p_inactive_zls_uses_neutral_depth(void)
{
   /* The valid corpus has a perfect split: every item with all Z/S mappings
    * absent uses 1.0, while mapped Z/S preserves the application clear. */
   assert(hk_drm_g17p_depth_clear(0, 0, 0, 0, 0) == UINT32_C(0x3f800000));
   assert(hk_drm_g17p_depth_clear(UINT32_C(0x3f000000), 0, 0, 0, 0) ==
          UINT32_C(0x3f800000));
   assert(hk_drm_g17p_depth_clear(0, 0x1000, 0, 0, 0) == 0);
   assert(hk_drm_g17p_depth_clear(UINT32_C(0x3f000000), 0, 0, 0x2000, 0) ==
          UINT32_C(0x3f000000));
}

static void
test_fragment_attachment_ranges(void)
{
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   assert(set.complete && set.count == 0);

   assert(hk_drm_attachment_set_add(&set, 0x1000, 0x1000));
   assert(hk_drm_attachment_set_add(&set, 0x4000, 0x1000));
   assert(set.count == 2);

   /* Bridge both ranges, proving adjacency and overlap are coalesced even if
    * the bridge is appended after both original ranges. */
   assert(hk_drm_attachment_set_add(&set, 0x2000, 0x2000));
   assert(set.count == 1);
   assert(set.list[0].pointer == 0x1000);
   assert(set.list[0].size == 0x4000);

   /* Duplicate depth/stencil or resolve views do not consume another slot. */
   assert(hk_drm_attachment_set_add(&set, 0x1800, 0x100));
   assert(set.count == 1 && set.complete);

   assert(!hk_drm_attachment_set_add(&set, 0, 0x1000));
   assert(!set.complete);
}

static void
test_attachment_set_can_add_limit(void)
{
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   for (unsigned i = 0; i < 15; ++i)
      assert(hk_drm_attachment_set_add(&set, 0x10000 + i * 0x4000, 0x1000));
   assert(set.count == 15);

   const struct drm_asahi_attachment one_new = {0x90000, 0x1000};
   const struct drm_asahi_attachment two_new[2] = {
      {0x90000, 0x1000},
      {0xa0000, 0x1000},
   };
   const struct drm_asahi_attachment one_existing_one_new[2] = {
      {0x10000, 0x1000},
      {0x90000, 0x1000},
   };
   const struct drm_asahi_attachment bridge_and_two[3] = {
      {0x11000, 0x3000},
      {0x90000, 0x1000},
      {0xa0000, 0x1000},
   };

   assert(hk_drm_attachment_set_can_add(&set, &one_new, 1, 16));
   assert(!hk_drm_attachment_set_can_add(&set, two_new, 2, 16));
   assert(hk_drm_attachment_set_can_add(&set, one_existing_one_new, 2, 16));
   assert(hk_drm_attachment_set_can_add(&set, bridge_and_two, 3, 16));
   assert(set.count == 15);

   /* Fill to the 16-entry kernel limit: adding a disjoint range must fail,
    * while re-adding an existing range still fits. */
   assert(hk_drm_attachment_set_add(&set, 0x90000, 0x1000));
   assert(set.count == 16);
   const struct drm_asahi_attachment another_new = {0xa0000, 0x1000};
   assert(!hk_drm_attachment_set_can_add(&set, &another_new, 1, 16));
   assert(hk_drm_attachment_set_can_add(&set, &one_new, 1, 16));
}

static void
append_command(uint8_t *buffer, size_t *size, uint16_t type,
               uint16_t payload_size)
{
   const struct drm_asahi_cmd_header header = {
      .cmd_type = type,
      .size = payload_size,
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   memcpy(buffer + *size, &header, sizeof(header));
   *size += sizeof(header);
   memset(buffer + *size, 0, payload_size);
   *size += payload_size;
}

static void
test_hardware_command_spans_skip_attachment_commands(void)
{
   uint8_t buffer[1024] = {0};
   size_t size = 0;
   append_command(buffer, &size, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
                  2 * sizeof(struct drm_asahi_attachment));
   const size_t first_render = size;
   append_command(buffer, &size, DRM_ASAHI_CMD_RENDER,
                  sizeof(struct drm_asahi_cmd_render));
   append_command(buffer, &size, DRM_ASAHI_SET_COMPUTE_ATTACHMENTS,
                  sizeof(struct drm_asahi_attachment));
   append_command(buffer, &size, DRM_ASAHI_CMD_COMPUTE,
                  sizeof(struct drm_asahi_cmd_compute));
   const size_t second_span = size;
   append_command(buffer, &size, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, 0);
   const size_t second_render = size;
   append_command(buffer, &size, DRM_ASAHI_CMD_RENDER,
                  sizeof(struct drm_asahi_cmd_render));

   struct hk_drm_command_span span;
   assert(hk_drm_next_command_span(buffer, size, 0, 2, &span));
   assert(span.first_hardware_offset == first_render);
   assert(span.end_offset == second_span);
   assert(span.hardware_count == 2);
   assert(span.render_count == 1);
   assert(span.compute_count == 1);

   assert(hk_drm_next_command_span(buffer, size, span.end_offset, 1, &span));
   assert(span.first_hardware_offset == second_render);
   assert(span.end_offset == size);
   assert(span.hardware_count == 1 && span.render_count == 1);

   /* A synthetic command must keep both barriers at NONE. */
   ((struct drm_asahi_cmd_header *)buffer)->vdm_barrier = 0;
   assert(!hk_drm_next_command_span(buffer, size, 0, 1, &span));
}

static void
test_legacy_kernel_command_boundaries(void)
{
   uint8_t buffer[1024] = {0};
   size_t size = 0;
   append_command(buffer, &size, DRM_ASAHI_CMD_RENDER,
                  hk_drm_render_command_size(false, false));
   const size_t compute_offset = size;
   append_command(buffer, &size, DRM_ASAHI_CMD_COMPUTE,
                  sizeof(struct drm_asahi_cmd_compute));

   /* The legacy kernel's Reader::read_up_to consumes min(sizeof(T), size).
    * Its next header must be the compute command, not a resource-spec tail.
    * Pin the old kernel's size independently of the extended C structure. */
   struct drm_asahi_cmd_header header;
   memcpy(&header, buffer, sizeof(header));
   const size_t consumed = header.size < 240 ? header.size : 240;
   const size_t next = sizeof(header) + consumed;
   assert(next == compute_offset);
   memcpy(&header, buffer + next, sizeof(header));
   assert(header.cmd_type == DRM_ASAHI_CMD_COMPUTE);
   assert(next + sizeof(header) + header.size == size);

   struct hk_drm_command_span span;
   assert(hk_drm_next_command_span(buffer, size, 0, 2, &span));
   assert(span.end_offset == size);
   assert(span.render_count == 1 && span.compute_count == 1);

   assert(hk_drm_render_command_size(true, false) == 320);
   assert(hk_drm_render_command_size(false, true) == 336);
   assert(hk_drm_render_command_size(true, true) == 336);
}

static void
test_g18_compute_resources_feature_gate(void)
{
   struct drm_asahi_cmd_compute base = {
      .flags = DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE,
      .cdm_ctrl_stream_base = UINT64_C(0x10000),
      .cdm_ctrl_stream_end = UINT64_C(0x10040),
   };
   const struct drm_asahi_g18_compute_resources res_v2 = {
      .version = 2,
      .flags = 1,
      .registers_16 = 64,
      .scratch_bytes = 256,
      .spectpr_scratch_bytes = 256,
      .staging_16 = 8,
      .local_bytes = 1024,
      .local_size = {32, 4, 1},
   };
   struct drm_asahi_cmd_compute_g18 out;
   uint16_t size = 0;

   /* Without DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, do not emit the suffix. */
   assert(!hk_drm_compute_command_g18_pack(0, &base, &res_v2, &out, &size));
   assert(!hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH |
         DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES,
      &base, &res_v2, &out, &size));
   assert((base.flags & DRM_ASAHI_COMPUTE_G18_RESOURCES) == 0);

   /* With the feature bit, emit the 264-byte payload with the flag and suffix. */
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, &res_v2, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_compute_g18));
   assert(out.base.legacy.flags ==
          (DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE |
           DRM_ASAHI_COMPUTE_G18_RESOURCES));
   assert(out.base.legacy.cdm_ctrl_stream_base == base.cdm_ctrl_stream_base);
   assert(out.base.legacy.cdm_ctrl_stream_end == base.cdm_ctrl_stream_end);
   assert(out.base.scs_layout == 0);
   assert(out.base.prior_vdm == 0 && out.base.prior_cdm == 0);
   assert(out.resources.version == 2);
   assert(out.resources.registers_16 == 64);
   assert(out.resources.scratch_bytes == 256);
   assert(out.resources.spectpr_scratch_bytes == 256);
   assert(out.resources.local_bytes == 1024);
   assert(out.resources.local_size[0] == 32 &&
          out.resources.local_size[1] == 4 &&
          out.resources.local_size[2] == 1);

   /* Zero-private-scratch textured dispatch still requires bit 52. */
   const struct drm_asahi_g18_compute_resources res_zero_scratch = {
      .version = 2,
      .flags = 1,
      .registers_16 = 40,
      .scratch_bytes = 0,
      .spectpr_scratch_bytes = 0,
      .local_size = {32, 1, 1},
   };
   assert(!hk_drm_compute_command_g18_pack(0, &base, &res_zero_scratch, &out,
                                           &size));
   assert(hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, &res_zero_scratch, &out,
      &size));
   assert(size == sizeof(struct drm_asahi_cmd_compute_g18));
   assert(out.base.legacy.flags ==
          (DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE |
           DRM_ASAHI_COMPUTE_G18_RESOURCES));
   assert(out.resources.scratch_bytes == 0);
   assert(out.resources.spectpr_scratch_bytes == 0);

   /* Uninitialized version defaults to 1. */
   const struct drm_asahi_g18_compute_resources res_v0 = {
      .version = 0,
      .flags = 1,
      .registers_16 = 32,
   };
   assert(hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, &res_v0, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_compute_g18));
   assert(out.resources.version == 1);
   assert(out.resources.registers_16 == 32);
}

static int
check_null_guards(void)
{
   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0x5a, sizeof(cmd));
   const struct hk_drm_render_resource_specs specs = {
      .bg = 0x100000001ULL,
      .eot = 0x200000002ULL,
   };
   hk_drm_render_resource_specs_pack(NULL, &cmd);
   hk_drm_render_resource_specs_pack(&specs, NULL);

   struct drm_asahi_cmd_compute base = {0};
   struct drm_asahi_cmd_compute_g18 out;
   uint16_t size = 0xbeef;
   if (hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       NULL, NULL, &out, &size) ||
       hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       &base, NULL, NULL, &size) ||
       hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       &base, NULL, &out, NULL)) {
      fprintf(stderr, "FAIL: null pointers accepted by g18 compute pack\n");
      return 1;
   }

   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(NULL);
   hk_drm_attachment_set_init(&set);
   hk_drm_attachment_set_copy(NULL, &set);
   hk_drm_attachment_set_copy(&set, NULL);
   if (hk_drm_attachment_set_add(NULL, 0x1000, 0x1000)) {
      fprintf(stderr, "FAIL: NULL set accepted by attachment_set_add\n");
      return 1;
   }

   const struct drm_asahi_attachment att = {0x1000, 0x1000};
   if (hk_drm_attachment_set_can_add(NULL, &att, 1, 16) ||
       hk_drm_attachment_set_can_add(&set, NULL, 1, 16)) {
      fprintf(stderr, "FAIL: NULL args accepted by attachment_set_can_add\n");
      return 1;
   }

   return 0;
}

static int
check_zls_pixel_bounds(void)
{
   if (hk_drm_g17p_zls_pixels(0, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_g17p_zls_pixels(32, 0, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_g17p_zls_pixels(0x8001, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_g17p_zls_pixels(32, 0x8001, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(0, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(32, 0, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(0x10001, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(32, 0x10001, 0x1000, 0, 0, 0) != 0) {
      fprintf(stderr, "FAIL: out-of-range ZLS pixels did not return 0\n");
      return 1;
   }

   if (hk_drm_g17p_zls_pixels(0x8000, 0x8000, 0x1000, 0, 0, 0) !=
          (UINT32_C(0x7fff) | (UINT32_C(0x7fff) << 15)) ||
       hk_drm_m5_zls_pixels(0x10000, 0x10000, 0x1000, 0, 0, 0) !=
          UINT32_C(0xffffffff)) {
      fprintf(stderr, "FAIL: maximum ZLS pixel dimensions mismatch\n");
      return 1;
   }

   return 0;
}

static int
check_attachment_count_oob(void)
{
   const uint64_t src_canary_val = UINT64_C(0x1122334455667788);
   const uint64_t canary_val = UINT64_C(0xdeadbeefcafebabe);
   struct {
      struct hk_drm_attachment_set set;
      uint64_t canary[8];
   } src_box, dst_box, add_box;

   memset(&src_box, 0, sizeof(src_box));
   memset(&dst_box, 0, sizeof(dst_box));
   memset(&add_box, 0, sizeof(add_box));
   for (unsigned i = 0; i < 8; ++i) {
      src_box.canary[i] = src_canary_val;
      dst_box.canary[i] = canary_val;
      add_box.canary[i] = canary_val;
   }

   hk_drm_attachment_set_init(&src_box.set);
   for (unsigned i = 0; i < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++i)
      src_box.set.list[i] =
         (struct drm_asahi_attachment){0x10000 + i * 0x4000, 0x1000};
   src_box.set.count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS + 2;
   src_box.set.complete = true;

   hk_drm_attachment_set_copy(&dst_box.set, &src_box.set);
   for (unsigned i = 0; i < 8; ++i) {
      if (dst_box.canary[i] != canary_val) {
         fprintf(stderr, "FAIL: attachment_set_copy overwrote past list\n");
         return 1;
      }
   }
   if (dst_box.set.count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       dst_box.set.complete) {
      fprintf(stderr, "FAIL: attachment_set_copy kept OOB count=%u complete=%d\n",
              dst_box.set.count, dst_box.set.complete);
      return 1;
   }

   add_box.set = src_box.set;
   add_box.set.count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS + 1;
   add_box.set.complete = true;
   if (hk_drm_attachment_set_add(&add_box.set, 0x900000, 0x1000)) {
      fprintf(stderr, "FAIL: attachment_set_add succeeded with OOB count\n");
      return 1;
   }
   for (unsigned i = 0; i < 8; ++i) {
      if (add_box.canary[i] != canary_val) {
         fprintf(stderr, "FAIL: attachment_set_add overwrote past list\n");
         return 1;
      }
   }
   if (add_box.set.count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       add_box.set.complete) {
      fprintf(stderr, "FAIL: attachment_set_add kept OOB count=%u complete=%d\n",
              add_box.set.count, add_box.set.complete);
      return 1;
   }

   return 0;
}

static int
check_attachment_existing_wrap(void)
{
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   set.count = 1;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = UINT64_MAX - UINT64_C(0xfff),
      .size = UINT64_C(0x2000),
   };
   if (hk_drm_attachment_set_add(&set, 0x4000, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: wrapping existing attachment accepted\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   set.count = 1;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = 0,
      .size = 0x1000,
   };
   if (hk_drm_attachment_set_add(&set, 0x4000, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: null-pointer existing attachment accepted\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   set.count = 1;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = 0x2000,
      .size = 0,
   };
   if (hk_drm_attachment_set_add(&set, 0x4000, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: zero-size existing attachment accepted\n");
      return 1;
   }

   return 0;
}

static int
check_attachment_can_add_incomplete(void)
{
   /* Best-effort compute attachment sets start with complete == false
    * (hk_cs_create_at). can_add must still test coalescing against limit
    * while rejecting wrapping spans and oversized counts. */
   struct hk_drm_attachment_set set = {0};
   set.complete = false;
   assert(hk_drm_attachment_set_add(&set, 0x10000, 0x1000));
   assert(!set.complete);

   const struct drm_asahi_attachment one_new = {0x20000, 0x1000};
   if (!hk_drm_attachment_set_can_add(&set, &one_new, 1, 2) ||
       hk_drm_attachment_set_can_add(&set, &one_new, 1, 1)) {
      fprintf(stderr, "FAIL: can_add mishandled incomplete best-effort set\n");
      return 1;
   }

   const struct drm_asahi_attachment wrap_span = {UINT64_MAX - 0xfff, 0x2000};
   if (hk_drm_attachment_set_can_add(&set, &wrap_span, 1, 16)) {
      fprintf(stderr, "FAIL: can_add accepted 64-bit wrapping span\n");
      return 1;
   }

   const struct drm_asahi_attachment skip_slots[] = {
      {0, 0},
      {0, 0x1000},
      {0x20000, 0},
   };
   if (!hk_drm_attachment_set_can_add(&set, skip_slots, 3, 1)) {
      fprintf(stderr, "FAIL: can_add failed to skip empty/zero-size slots\n");
      return 1;
   }

   return 0;
}

static int
check_command_span_failure_and_align(void)
{
   uint8_t buf[64] = {0};
   size_t size = 0;
   append_command(buf, &size, DRM_ASAHI_CMD_RENDER, 0);
   /* Append truncated trailing header (4 bytes < 8-byte header). */
   memset(buf + size, 0xff, 4);
   size += 4;

   struct hk_drm_command_span span;
   if (hk_drm_next_command_span(buf, size, 0, 2, &span)) {
      fprintf(stderr, "FAIL: truncated command span unexpectedly succeeded\n");
      return 1;
   }
   if (span.hardware_count != 0 || span.render_count != 0 ||
       span.compute_count != 0 || span.first_hardware_offset != SIZE_MAX ||
       span.end_offset != 0) {
      fprintf(stderr,
              "FAIL: failed next_command_span left partial state "
              "(hw=%u render=%u compute=%u first=%zu end=%zu)\n",
              span.hardware_count, span.render_count, span.compute_count,
              span.first_hardware_offset, span.end_offset);
      return 1;
   }

   /* Odd-sized hardware payload leaves the following header unaligned. */
   size = 0;
   append_command(buf, &size, DRM_ASAHI_CMD_RENDER, 3);
   append_command(buf, &size, DRM_ASAHI_CMD_COMPUTE, 0);
   if (!hk_drm_next_command_span(buf, size, 0, 2, &span) ||
       span.hardware_count != 2 || span.render_count != 1 ||
       span.compute_count != 1 || span.first_hardware_offset != 0 ||
       span.end_offset != size) {
      fprintf(stderr, "FAIL: unaligned follow-on header span failed\n");
      return 1;
   }

   return 0;
}

static int
check_attachment_atomic_and_va48(void)
{
   const uint64_t va_limit = UINT64_C(1) << 48;

   /* 1. Partial mutation on error: when list[0] overlaps the new range and
    * list[1] is corrupted (wrapping), hk_drm_attachment_set_add() must fail
    * without dropping list[0] or shrinking set.count. */
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   set.count = 2;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = 0x10000,
      .size = 0x2000,
   };
   set.list[1] = (struct drm_asahi_attachment){
      .pointer = UINT64_MAX - UINT64_C(0xfff),
      .size = UINT64_C(0x2000),
   };
   if (hk_drm_attachment_set_add(&set, 0x11000, 0x2000) || set.complete) {
      fprintf(stderr, "FAIL: add succeeded with wrapping list[1]\n");
      return 1;
   }
   if (set.count != 2 || set.list[0].pointer != 0x10000 ||
       set.list[0].size != 0x2000) {
      fprintf(stderr,
              "FAIL: failed add dropped valid list[0] (count=%u ptr=0x%llx sz=0x%llx)\n",
              set.count, (unsigned long long)set.list[0].pointer,
              (unsigned long long)set.list[0].size);
      return 1;
   }

   /* 2. 48-bit GPU VA span limits: exact top-of-48-bit span succeeds, crossing
    * or starting at (1ULL << 48) fails in both add() and can_add(). */
   hk_drm_attachment_set_init(&set);
   if (!hk_drm_attachment_set_add(&set, va_limit - 0x1000, 0x1000) ||
       set.count != 1 || !set.complete) {
      fprintf(stderr, "FAIL: valid top-of-48-bit attachment rejected\n");
      return 1;
   }

   if (hk_drm_attachment_set_add(&set, va_limit - 0x1000, 0x1001) ||
       set.complete) {
      fprintf(stderr, "FAIL: span crossing 48-bit VA limit accepted\n");
      return 1;
   }
   if (set.count != 1 || set.list[0].pointer != va_limit - 0x1000 ||
       set.list[0].size != 0x1000) {
      fprintf(stderr, "FAIL: rejected 48-bit span mutated existing entry\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   if (hk_drm_attachment_set_add(&set, va_limit, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: attachment at 1ULL<<48 accepted\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   const struct drm_asahi_attachment over48 = {
      .pointer = va_limit - 0x1000,
      .size = 0x1001,
   };
   if (hk_drm_attachment_set_can_add(&set, &over48, 1, 16)) {
      fprintf(stderr, "FAIL: can_add accepted span crossing 48-bit VA limit\n");
      return 1;
   }
   const struct drm_asahi_attachment exact48 = {
      .pointer = va_limit - 0x1000,
      .size = 0x1000,
   };
   if (!hk_drm_attachment_set_can_add(&set, &exact48, 1, 16)) {
      fprintf(stderr, "FAIL: can_add rejected valid top-of-48-bit span\n");
      return 1;
   }

   /* 3. can_add() with count == 0 must still reject a set containing corrupted
    * existing entries (zero/wrapping/above-48-bit). */
   struct hk_drm_attachment_set corrupt;
   hk_drm_attachment_set_init(&corrupt);
   corrupt.count = 1;
   corrupt.list[0] = (struct drm_asahi_attachment){
      .pointer = va_limit,
      .size = 0x1000,
   };
   if (hk_drm_attachment_set_can_add(&corrupt, NULL, 0, 16)) {
      fprintf(stderr, "FAIL: can_add(count=0) accepted corrupted existing entry\n");
      return 1;
   }

   return 0;
}

static int
check_aliasing_safety(void)
{
   /* 1. hk_drm_compute_command_g18_pack: in-place input/output aliasing must
    * stage locally instead of zeroing base/resources before copying. */
   struct drm_asahi_cmd_compute_g18 inplace;
   memset(&inplace, 0x55, sizeof(inplace));
   inplace.base.legacy = (struct drm_asahi_cmd_compute){
      .flags = DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE,
      .cdm_ctrl_stream_base = UINT64_C(0x12340000),
      .cdm_ctrl_stream_end = UINT64_C(0x12340040),
   };
   inplace.resources = (struct drm_asahi_g18_compute_resources){
      .version = 2,
      .flags = 1,
      .registers_16 = 64,
      .scratch_bytes = 256,
   };
   uint16_t size = 0;
   if (!hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                        &inplace.base.legacy,
                                        &inplace.resources, &inplace, &size) ||
       size != sizeof(inplace) ||
       inplace.base.legacy.cdm_ctrl_stream_base != UINT64_C(0x12340000) ||
       inplace.base.legacy.cdm_ctrl_stream_end != UINT64_C(0x12340040) ||
       inplace.base.legacy.flags !=
          (DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE |
           DRM_ASAHI_COMPUTE_G18_RESOURCES) ||
       inplace.base.prior_vdm != 0 || inplace.base.prior_cdm != 0 ||
       inplace.resources.version != 2 || inplace.resources.registers_16 != 64 ||
       inplace.resources.scratch_bytes != 256) {
      fprintf(stderr,
              "FAIL: in-place g18 compute pack clobbered aliased inputs "
              "(base=0x%llx ver=%u regs=%u)\n",
              (unsigned long long)inplace.base.legacy.cdm_ctrl_stream_base,
              inplace.resources.version, inplace.resources.registers_16);
      return 1;
   }

   /* Output-output aliasing (size_out overlapping out) must fail closed without
    * mutating either output. */
   union {
      struct drm_asahi_cmd_compute_g18 cmd;
      struct {
         uint8_t pad[16];
         uint16_t size_alias;
      } aliased;
   } g18_overlap;
   memset(&g18_overlap, 0x3c, sizeof(g18_overlap));
   const struct drm_asahi_cmd_compute base = {
      .flags = DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE,
      .cdm_ctrl_stream_base = UINT64_C(0x10000),
      .cdm_ctrl_stream_end = UINT64_C(0x10040),
   };
   const struct drm_asahi_g18_compute_resources res = {
      .version = 2,
      .registers_16 = 48,
   };
   struct drm_asahi_cmd_compute_g18 before_g18 = g18_overlap.cmd;
   if (hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       &base, &res, &g18_overlap.cmd,
                                       &g18_overlap.aliased.size_alias)) {
      fprintf(stderr, "FAIL: overlapping out/size_out accepted in g18 pack\n");
      return 1;
   }
   if (memcmp(&g18_overlap.cmd, &before_g18, sizeof(before_g18)) != 0) {
      fprintf(stderr, "FAIL: rejected out/size_out overlap mutated out\n");
      return 1;
   }

   /* Positive control: adjacent non-overlapping out and size_out succeed. */
   struct {
      struct drm_asahi_cmd_compute_g18 cmd;
      uint16_t size;
   } adj = {0};
   if (!hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                        &base, &res, &adj.cmd, &adj.size) ||
       adj.size != sizeof(adj.cmd) || adj.cmd.resources.registers_16 != 48) {
      fprintf(stderr, "FAIL: adjacent out/size_out rejected in g18 pack\n");
      return 1;
   }

   /* 2. hk_drm_render_resource_specs_pack: specs overlapping cmd high words
    * must be staged before cmd is mutated. */
   union {
      struct drm_asahi_cmd_render cmd;
      struct {
         uint8_t pad[offsetof(struct drm_asahi_cmd_render, bg_eot_rsrc_spec_hi)];
         struct hk_drm_render_resource_specs specs;
      } aliased;
   } render_u;
   memset(&render_u, 0, sizeof(render_u));
   render_u.aliased.specs = (struct hk_drm_render_resource_specs){
      .bg = UINT64_C(0x1111111122222222),
      .eot = UINT64_C(0x3333333344444444),
      .partial_bg = UINT64_C(0x5555555566666666),
      .partial_eot = UINT64_C(0x7777777788888888),
   };
   hk_drm_render_resource_specs_pack(&render_u.aliased.specs, &render_u.cmd);
   if (render_u.cmd.bg.rsrc_spec != UINT32_C(0x22222222) ||
       render_u.cmd.eot.rsrc_spec != UINT32_C(0x44444444) ||
       render_u.cmd.partial_bg.rsrc_spec != UINT32_C(0x66666666) ||
       render_u.cmd.partial_eot.rsrc_spec != UINT32_C(0x88888888) ||
       render_u.cmd.bg_rsrc_spec_hi != UINT32_C(0x11111111) ||
       render_u.cmd.bg_eot_rsrc_spec_hi != UINT32_C(0x33333333) ||
       render_u.cmd.bg_partial_rsrc_spec_hi != UINT32_C(0x55555555) ||
       render_u.cmd.bg_eot_partial_rsrc_spec_hi != UINT32_C(0x77777777) ||
       !(render_u.cmd.flags & DRM_ASAHI_RENDER_RSRC_SPEC_HI)) {
      fprintf(stderr,
              "FAIL: aliased render_resource_specs_pack corrupted hi words "
              "(bg_hi=0x%x eot_hi=0x%x pbg_hi=0x%x peot_hi=0x%x)\n",
              render_u.cmd.bg_rsrc_spec_hi, render_u.cmd.bg_eot_rsrc_spec_hi,
              render_u.cmd.bg_partial_rsrc_spec_hi,
              render_u.cmd.bg_eot_partial_rsrc_spec_hi);
      return 1;
   }

   /* 3. hk_drm_next_command_span: span aliasing cmdbuf must parse before
    * writing *span. */
   union {
      struct hk_drm_command_span span;
      uint8_t buf[512];
   } span_u;
   memset(&span_u, 0, sizeof(span_u));
   size_t cmd_sz = 0;
   append_command(span_u.buf, &cmd_sz, DRM_ASAHI_CMD_RENDER, 16);
   append_command(span_u.buf, &cmd_sz, DRM_ASAHI_CMD_COMPUTE, 8);
   if (!hk_drm_next_command_span(span_u.buf, cmd_sz, 0, 2, &span_u.span) ||
       span_u.span.hardware_count != 2 || span_u.span.render_count != 1 ||
       span_u.span.compute_count != 1 ||
       span_u.span.first_hardware_offset != 0 ||
       span_u.span.end_offset != cmd_sz) {
      fprintf(stderr,
              "FAIL: aliased next_command_span clobbered cmdbuf before parse\n");
      return 1;
   }

   /* 4. hk_drm_attachment_set_copy: self-copy and partially overlapping copy
    * where dst->count aliases src->list[19] must preserve all entries. */
   union {
      struct {
         struct hk_drm_attachment_set dst;
         uint8_t tail[16];
      } a;
      struct {
         uint8_t pad[16];
         struct hk_drm_attachment_set src;
      } b;
   } att_u;
   memset(&att_u, 0, sizeof(att_u));
   hk_drm_attachment_set_init(&att_u.b.src);
   for (unsigned i = 0; i < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++i) {
      att_u.b.src.list[i] = (struct drm_asahi_attachment){
         .pointer = UINT64_C(0x100000) + (uint64_t)i * 0x4000,
         .size = 0x1000,
      };
   }
   att_u.b.src.count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS;
   att_u.b.src.complete = true;

   /* Self-copy positive check first. */
   hk_drm_attachment_set_copy(&att_u.b.src, &att_u.b.src);
   if (att_u.b.src.count != HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       !att_u.b.src.complete ||
       att_u.b.src.list[19].pointer != UINT64_C(0x100000) + 19 * 0x4000) {
      fprintf(stderr, "FAIL: self-copy of attachment set corrupted data\n");
      return 1;
   }

   /* Partial overlap where a.dst.count sits on b.src.list[19]. */
   hk_drm_attachment_set_copy(&att_u.a.dst, &att_u.b.src);
   if (att_u.a.dst.count != HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       !att_u.a.dst.complete) {
      fprintf(stderr, "FAIL: overlapping attachment_set_copy corrupted header\n");
      return 1;
   }
   for (unsigned i = 0; i < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++i) {
      const uint64_t want_ptr = UINT64_C(0x100000) + (uint64_t)i * 0x4000;
      if (att_u.a.dst.list[i].pointer != want_ptr ||
          att_u.a.dst.list[i].size != 0x1000) {
         fprintf(stderr,
                 "FAIL: overlapping attachment_set_copy corrupted list[%u]: "
                 "got (0x%llx, 0x%llx) want (0x%llx, 0x1000)\n",
                 i, (unsigned long long)att_u.a.dst.list[i].pointer,
                 (unsigned long long)att_u.a.dst.list[i].size,
                 (unsigned long long)want_ptr);
         return 1;
      }
   }

   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-null-guards"))
         return check_null_guards();
      if (!strcmp(argv[1], "--check-zls-pixel-bounds"))
         return check_zls_pixel_bounds();
      if (!strcmp(argv[1], "--check-attachment-count-oob"))
         return check_attachment_count_oob();
      if (!strcmp(argv[1], "--check-attachment-existing-wrap"))
         return check_attachment_existing_wrap();
      if (!strcmp(argv[1], "--check-attachment-can-add-incomplete"))
         return check_attachment_can_add_incomplete();
      if (!strcmp(argv[1], "--check-command-span-failure-and-align"))
         return check_command_span_failure_and_align();
      if (!strcmp(argv[1], "--check-attachment-atomic-and-va48"))
         return check_attachment_atomic_and_va48();
      if (!strcmp(argv[1], "--check-aliasing-safety"))
         return check_aliasing_safety();
      fprintf(stderr, "Unknown check: %s\n", argv[1]);
      return 2;
   }

   test_uapi_extension_layout();
   test_exact_g17p_specs();
   test_field_order_and_flag_clear();
   test_submit_command_limit();
   test_g17p_zls_pixels_follow_backing_storage();
   test_g17p_inactive_zls_uses_neutral_depth();
   test_fragment_attachment_ranges();
   test_attachment_set_can_add_limit();
   test_hardware_command_spans_skip_attachment_commands();
   test_legacy_kernel_command_boundaries();
   test_g18_compute_resources_feature_gate();
   assert(check_null_guards() == 0);
   assert(check_zls_pixel_bounds() == 0);
   assert(check_attachment_count_oob() == 0);
   assert(check_attachment_existing_wrap() == 0);
   assert(check_attachment_can_add_incomplete() == 0);
   assert(check_command_span_failure_and_align() == 0);
   assert(check_attachment_atomic_and_va48() == 0);
   assert(check_aliasing_safety() == 0);
   puts("Borealis DRM render resource specs: all checks passed");
   return 0;
}
