/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_compile.h"
#include "agx_debug.h"
#include "agx3_compose/agx3_decode.h"
#include "agx3_graphics_program.h"
#include "agx3_pixel_core.h"
#include "agx_bg_eot_key.h"
#include "agx_linker.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "agx_tilebuffer.h"
#include "asahi/isa/disasm.h"
#include "nir_builder.h"
#include "util/format/u_formats.h"
#include "../../compiler/test/probes/g17p-sparse-mrt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t
blend_mode(bool additive)
{
   return agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
      additive ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
      additive ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO);
}

static bool
test_r11g11b10_mrt_layout(void)
{
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R11G11B10_FLOAT,
      PIPE_FORMAT_R11G11B10_FLOAT,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(formats, 2, 1, false);
   if (agx_g17p_classify_mrt(&tib) != AGX_G17P_MRT_R11G11B10 ||
       agx_tilebuffer_offset_B(&tib, 0) != 0 ||
       agx_tilebuffer_offset_B(&tib, 1) != 4 || tib.sample_size_B != 8)
      return false;

   struct agx_tilebuffer_layout bad = tib;
   bad._offset_B[1] = 8;
   if (agx_g17p_classify_mrt(&bad) != AGX_G17P_MRT_NONE)
      return false;

   bad = tib;
   bad.logical_format[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
   if (agx_g17p_classify_mrt(&bad) != AGX_G17P_MRT_MIXED ||
       !agx_g17p_rt0_tile_layout_supported(&bad))
      return false;

   bad = tib;
   bad.logical_format[2] = PIPE_FORMAT_R11G11B10_FLOAT;
   return agx_g17p_classify_mrt(&bad) == AGX_G17P_MRT_NONE;
}

static bool
test_bgrx8_mrt_eot_selectors(void)
{
   static const struct {
      enum pipe_format format;
      uint8_t selector;
   } cases[] = {
      /* Positive controls: sibling 8-bit BGRA/RGBX spellings. */
      {PIPE_FORMAT_B8G8R8A8_SNORM, 0x75},
      {PIPE_FORMAT_R8G8B8X8_SNORM, 0x75},
      {PIPE_FORMAT_B8G8R8A8_UINT, 0x55},
      {PIPE_FORMAT_R8G8B8X8_UINT, 0x55},
      {PIPE_FORMAT_B8G8R8A8_SINT, 0x55},
      {PIPE_FORMAT_R8G8B8X8_SINT, 0x55},
      /* Regression cases: BGRX8 SNORM/UINT/SINT share the exact same
       * R8G8B8A8 tile format and IMGWBLK selector as their siblings. */
      {PIPE_FORMAT_B8G8R8X8_SNORM, 0x75},
      {PIPE_FORMAT_B8G8R8X8_UINT, 0x55},
      {PIPE_FORMAT_B8G8R8X8_SINT, 0x55},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const enum pipe_format fmt = cases[i].format;
      const uint8_t expected = cases[i].selector;
      if (agx_g17p_mrt_eot_selector(fmt) != expected ||
          agx_mrt_eot_selector(AGX_CHIP_G17P, fmt) != expected ||
          agx_mrt_eot_selector(AGX_CHIP_G17G, fmt) != expected) {
         fprintf(stderr,
                 "MRT EOT selector mismatch for format %u: got 0x%02x want 0x%02x\n",
                 fmt, agx_g17p_mrt_eot_selector(fmt), expected);
         return false;
      }

      enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
         PIPE_FORMAT_R8G8B8A8_UNORM,
         fmt,
      };
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(formats, 2, 1, false);
      if (agx_g17p_classify_mrt(&tib) != AGX_G17P_MRT_MIXED ||
          !agx_g17p_rt0_tile_layout_supported(&tib)) {
         fprintf(stderr, "Mixed MRT rejected format %u\n", fmt);
         return false;
      }
   }

   /* Unsupported formats must still fail closed. */
   if (agx_g17p_mrt_eot_selector(PIPE_FORMAT_NONE) != 0 ||
       agx_g17p_mrt_eot_selector(PIPE_FORMAT_R32G32B32_FLOAT) != 0)
      return false;

   return true;
}

static bool
compile_epilog(const struct agx_fs_epilog_link_info *link,
               enum pipe_format rt1_format, bool rt0_additive,
               bool rt1_additive, struct agx_shader_part *part)
{
   struct agx_fs_epilog_key key = {
      .link = *link,
      .nr_samples = 1,
   };
   memset(key.remap, -1, sizeof(key.remap));
   key.remap[0] = 0;
   key.remap[1] = 1;
   key.rt_formats[0] = PIPE_FORMAT_R16G16B16A16_FLOAT;
   key.rt_formats[1] = rt1_format;
   key.blend.rt[0].colormask = 0xf;
   key.blend.rt[0].mode = blend_mode(rt0_additive);
   key.blend.rt[1].colormask = 0x1;
   key.blend.rt[1].mode = blend_mode(rt1_additive);

   nir_builder b =
      nir_builder_init_simple_shader(0, &agx_nir_options, "G17P MRT epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key backend_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   const bool ok = agx_compile_shader_nir(b.shader, &backend_key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
compile_rgba8_mrt_epilog(const struct agx_fs_epilog_link_info *link,
                         enum pipe_format rt1_format, bool rt1_additive,
                         struct agx_shader_part *part)
{
   struct agx_fs_epilog_key key = {
      .link = *link,
      .nr_samples = 1,
   };
   memset(key.remap, -1, sizeof(key.remap));
   key.remap[0] = 0;
   key.remap[1] = 1;
   key.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   key.rt_formats[1] = rt1_format;
   key.blend.rt[0].colormask = 0xf;
   key.blend.rt[0].mode = blend_mode(false);
   key.blend.rt[1].colormask = 0xf;
   key.blend.rt[1].mode = blend_mode(rt1_additive);

   nir_builder b = nir_builder_init_simple_shader(
      0, &agx_nir_options, "G17P two-RGBA8 MRT epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key backend_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   const bool ok = agx_compile_shader_nir(b.shader, &backend_key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
compile_vkquake_mboit_epilog(const struct agx_fs_epilog_link_info *link,
                             struct agx_shader_part *part)
{
   struct agx_fs_epilog_key key = {
      .link = *link,
      .nr_samples = 1,
      .g17p_tile_formats = true,
      .preserve_zero_mask = true,
   };
   memset(key.remap, -1, sizeof(key.remap));
   key.remap[0] = 0;
   key.remap[1] = 1;
   key.rt_formats[0] = PIPE_FORMAT_R16G16B16A16_FLOAT;
   key.rt_formats[1] = PIPE_FORMAT_R8_UNORM;
   key.blend.rt[0].colormask = 0xf;
   key.blend.rt[0].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE);
   key.blend.rt[1].colormask = 0x1;
   key.blend.rt[1].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLENDFACTOR_INV_SRC_COLOR, PIPE_BLEND_ADD,
      PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_INV_SRC_ALPHA);

   nir_builder b = nir_builder_init_simple_shader(
      0, &agx_nir_options, "G17P vkQuake MBOIT epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key backend_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   const bool ok = agx_compile_shader_nir(b.shader, &backend_key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_wboit_background_clear(void)
{
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8_UNORM,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(formats, 2, 1, false);
   if (agx_g17p_classify_mrt(&tib) != AGX_G17P_MRT_WBOIT ||
       agx_tilebuffer_offset_B(&tib, 0) != 0 ||
       agx_tilebuffer_offset_B(&tib, 1) != 8)
      return false;

   /* Follow the production background-clear path from logical output stores
    * through the real tilebuffer lowering, rather than constructing backend
    * intrinsics directly. RT1 has its own preamble value at halves12..13. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P WBOIT background clear");
   b.shader->info.fs.untyped_color_outputs = true;
   nir_store_output(
      &b, nir_load_preamble(&b, 4, 32, .base = 4), nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_DATA0,
      .io_semantics.num_slots = 1);
   nir_store_output(
      &b, nir_load_preamble(&b, 1, 32, .base = 12), nir_imm_int(&b, 0),
      .write_mask = 0x1, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_DATA1,
      .io_semantics.num_slots = 1);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0) |
                                     BITFIELD64_BIT(FRAG_RESULT_DATA1);

   agx_preprocess_nir(b.shader);
   unsigned bindless_base = 0;
   NIR_PASS(_, b.shader, agx_nir_lower_tilebuffer, &tib, NULL,
            &bindless_base, NULL, NULL, false, false);
   NIR_PASS(_, b.shader, agx_nir_lower_monolithic_msaa, tib.nr_samples);
   NIR_PASS(_, b.shader, agx_nir_lower_multisampled_image_store);
   NIR_PASS(_, b.shader, agx_nir_lower_g17p_tile_samples, tib.nr_samples);

   struct agx_shader_key key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .fs.ignore_tib_dependencies = true,
      .reserved_preamble = AGX3_G17P_WBOIT_MRT_CLEAR_PUSH_HALFS,
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   const bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   static const uint8_t expected[] = {
      0x0b,0x04,0x01,0x08,0x01,0x01,0x1c,0x81,0x00,0x02,
      0x1b,0x06,0x01,0x08,0x01,0x03,0x1c,0x81,0x04,0x02,
      0x1b,0x08,0x01,0x08,0x11,0x03,0x1c,0x81,0x00,0x02,
      0x2b,0x0a,0x01,0x08,0x11,0x05,0x1c,0x81,0x04,0x02,
      0x97,0x04,0x54,0x04,0x02,0x18,0x00,0x90,0x04,0xc0,
      0x87,0x02,0x54,0x00,0x06,0x00,
      0x87,0x02,0x54,0x30,0x08,0x00,
      0xe7,0x06,0x54,0x04,0x00,0x04,0x01,0x42,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x30,0x00,0x00,
      0x87,0x02,0x54,0x0c,0x08,0x00,
      0xe7,0x06,0x54,0x00,0x00,0x00,0x01,0x0e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,
      0x0e,0x00,0x00,0x00,
   };
   const bool ok = compiled && part.binary &&
                   part.info.binary_size == sizeof(expected) &&
                   part.info.main_offset == 0 &&
                   part.info.main_size == sizeof(expected) &&
                   part.info.push_count ==
                      AGX3_G17P_WBOIT_MRT_CLEAR_PUSH_HALFS &&
                   !memcmp(part.binary, expected, sizeof(expected));

   if (!ok) {
      fprintf(stderr, "G17P WBOIT background clear changed size=%u bytes=",
              part.info.main_size);
      if (part.binary) {
         for (unsigned i = 0; i < part.info.main_size; ++i)
            fprintf(stderr, "%02x", ((uint8_t *)part.binary +
                                      part.info.main_offset)[i]);
      }
      fputc('\n', stderr);
   }
   free(part.binary);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_lower_reload_handle(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_texture_handle_agx)
      return false;
   b->cursor = nir_instr_remove(&intr->instr);
   nir_def_rewrite_uses(&intr->def, nir_bindless_image_agx(
      b, nir_imul_imm(b, intr->src[0].ssa, 32), .desc_set = 0));
   return true;
}

static bool
test_wide_rgba8_background(unsigned count, bool reload,
                           unsigned target_mask, unsigned partition_mask)
{
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P wide RGBA8 background");
   b.shader->info.fs.untyped_color_outputs = true;
   for (unsigned rt = 0; rt < count; ++rt) {
      if (!(target_mask & BITFIELD_BIT(rt)))
         continue;
      formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      nir_def *color = reload
         ? nir_txf(&b, nir_u2u32(&b, nir_load_pixel_coord(&b)),
                   .texture_index = rt * 2, .dim = GLSL_SAMPLER_DIM_2D,
                   .dest_type = nir_type_uint32,
                   .backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP)
         : nir_load_preamble(&b, 4, 32, .base = 4 + 8 * rt);
      nir_store_output(&b, color,
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_uint32,
                       .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                       .io_semantics.num_slots = 1);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(formats, count, 1, false);
   agx_nir_lower_texture(b.shader);
   agx_preprocess_nir(b.shader);
   unsigned bindless_base = 0;
   NIR_PASS(_, b.shader, agx_nir_lower_tilebuffer, &tib, NULL,
            &bindless_base, NULL, NULL, false, false);
   NIR_PASS(_, b.shader, agx_nir_lower_monolithic_msaa, 1);
   NIR_PASS(_, b.shader, agx_nir_lower_multisampled_image_store);
   NIR_PASS(_, b.shader, agx_nir_lower_texture);
   NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, test_lower_reload_handle,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, b.shader, agx_nir_lower_g17p_tile_samples, 1);
   struct agx_shader_key key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .fs.ignore_tib_dependencies = true,
      .reserved_preamble = reload ? 0 : 4 + 8 * util_last_bit(target_mask),
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   const bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   bool ok = compiled && part.binary &&
             part.info.agx3_colour_link.colour_classes == partition_mask &&
             part.info.agx3_colour_link.entry_emitted &&
             part.info.push_count ==
                (reload ? 0 : 4 + 8 * util_last_bit(target_mask));
   const unsigned active = util_bitcount(target_mask);
   /* This traverses real NIR lowering and pre-RA store ordering. Inspect the
    * terminal transaction rather than accepting a successful compile alone:
    * all targets must survive RA at descending physical byte offsets. */
   if (ok) {
      const uint8_t *code = (uint8_t *)part.binary + part.info.main_offset;
      unsigned stores = 0;
      for (unsigned i = 0; i + 12 <= part.info.main_size; ++i) {
         if (code[i] == 0xe7 && code[i+1] == 0x06 && code[i+2] == 0x54) {
            ok &= stores < active && code[i+5] == 2 * (active - stores - 1);
            ++stores;
            i += 11;
         }
      }
      ok &= stores == active;
   }
   if (!ok)
      fprintf(stderr, "G17P %u-target background failed lowering/RA/transaction\n", count);
   free(part.binary);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_wide_rgba8_epilog(unsigned count, unsigned target_mask,
                       unsigned partition_mask)
{
   struct agx_fs_epilog_key key = {
      .link = {.size_32 = target_mask, .loc_written = target_mask},
      .nr_samples = 1,
   };
   memset(key.remap, -1, sizeof(key.remap));
   for (unsigned rt = 0; rt < count; ++rt) {
      if (!(target_mask & BITFIELD_BIT(rt)))
         continue;
      key.remap[rt] = rt;
      key.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      key.blend.rt[rt].colormask = 0xf;
      key.blend.rt[rt].mode = blend_mode(false);
   }
   nir_builder b = nir_builder_init_simple_shader(
      0, &agx_nir_options, "G17P wide RGBA8 epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);
   struct agx_shader_key backend = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   struct agx_shader_part part = {0};
   fprintf(stderr, "Compiling RGBA8 epilog target mask 0x%x\n", target_mask);
   bool ok = agx_compile_shader_nir(b.shader, &backend, &part) && part.binary &&
             part.info.agx3_colour_link.colour_classes == partition_mask;
   const unsigned active = util_bitcount(target_mask);
   if (ok) {
      const uint8_t *code = (uint8_t *)part.binary + part.info.main_offset;
      unsigned stores = 0;
      for (unsigned i = 0; i + 12 <= part.info.main_size; ++i) {
         if (code[i] == 0xe7 && code[i + 1] == 0x06 && code[i + 2] == 0x54) {
            ok &= stores < active && code[i + 5] == 2 * (active - stores - 1);
            ++stores;
            i += 11;
         }
      }
      ok &= stores == active;
   }
   free(part.binary);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_agx3_spilled_mrt_16bit_epilog(void)
{
   static const struct {
      enum pipe_format fmt;
      nir_alu_type expected_type;
      const char *name;
   } cases[] = {
      {PIPE_FORMAT_R8_UNORM, nir_type_float32, "R8_UNORM"},
      {PIPE_FORMAT_R16G16B16A16_FLOAT, nir_type_float32, "RGBA16F"},
      {PIPE_FORMAT_R8_SINT, nir_type_int32, "R8_SINT"},
      {PIPE_FORMAT_R16G16B16A16_UINT, nir_type_uint32, "RGBA16UI"},
   };
   static const struct {
      enum agx_chip chip;
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
      bool native_spills;
      unsigned native_spill_generation;
      unsigned emrt_heap_base;
      const char *label;
   } configs[] = {
      /* Gen9 native_spills=true (pins the path whose widening was moved out
       * of lower_native_emrt_uniforms() into agx_nir_lower_texture). */
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false, true, 0, 8, "G17P-native"},
      /* M5 Gallium one-pass MRT (rt0_resident=true, native_spills=false). */
      {AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C, false, false, 0, 0, "G17G-rt0"},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, false, false, 0, 0, "G17S-rt0"},
      {AGX_CHIP_G17C, AGX_ISA_ENCODING_AGX3C, false, false, 0, 0, "G17C-rt0"},
      /* G18G native_spills=true (Gen10 descriptors, AGX3D encoding). */
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true, true, 10, 0, "G18G-native"},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(configs); ++c) {
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         struct agx_fs_epilog_key key = {
            .link = {
               .size_32 = configs[c].native_spills ? 0x1 : 0x0,
               .loc_written = 0x7,
            },
            .nr_samples = 1,
            .max_sample_size_B = configs[c].native_spills ? 16 : 0,
            .max_bytes_per_tile = 32768,
            .max_samples_per_tile = 2048,
            .rt0_resident = !configs[c].native_spills,
            .native_spills = configs[c].native_spills,
            .native_spill_generation = configs[c].native_spill_generation,
            .emrt_heap_base = configs[c].emrt_heap_base,
         };
         agx_fs_epilog_apply_device_policy(configs[c].chip, &key);
         memset(key.remap, -1, sizeof(key.remap));
         for (unsigned rt = 0; rt < 3; ++rt) {
            key.remap[rt] = rt;
            key.rt_formats[rt] =
               (configs[c].native_spills && rt == 0)
                  ? PIPE_FORMAT_R32G32B32A32_FLOAT
                  : cases[i].fmt;
            key.blend.rt[rt].colormask = 0xf;
            key.blend.rt[rt].mode = blend_mode(false);
         }

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options,
            "AGX3 16-bit spilled MRT epilog");
         agx_nir_fs_epilog(&b, &key);

         const nir_intrinsic_op expected_op =
            configs[c].native_spills ? nir_intrinsic_bindless_image_store
                                     : nir_intrinsic_image_store;
         unsigned stores = 0;
         bool widened_ok = true;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != expected_op)
                  continue;
               stores++;
               widened_ok &= intr->src[3].ssa->bit_size == 32 &&
                             nir_intrinsic_src_type(intr) ==
                                cases[i].expected_type;
            }
         }

         if (configs[c].chip == AGX_CHIP_G17P)
            agx_nir_lower_g17p_1x_tile_samples(b.shader);
         else if (configs[c].chip == AGX_CHIP_G18G)
            agx_nir_lower_g18_tile_samples(b.shader, 1);

         agx_preprocess_nir(b.shader);
         struct agx_shader_key backend = {
            .dev.encoding = configs[c].encoding,
            .dev.emit_agx3d = configs[c].emit_agx3d,
            .dev.chip = configs[c].chip,
            .secondary = true,
         };
         struct agx_shader_part part = {0};
         bool compiled =
            agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
         free(part.binary);
         ralloc_free(b.shader);

         if (stores != 2 || !widened_ok || !compiled) {
            fprintf(stderr,
                    "AGX3 16-bit spilled MRT epilog failed (%s %s, stores=%u "
                    "widened=%u compiled=%u)\n",
                    configs[c].label, cases[i].name, stores, widened_ok,
                    compiled);
            return false;
         }
      }
   }

   return true;
}

static bool
test_agx3_image_store_widening(void)
{
   static const struct {
      nir_alu_type in_type;
      enum pipe_format fmt;
      nir_alu_type expected_type;
      nir_op expected_op;
   } cases[] = {
      {nir_type_float16, PIPE_FORMAT_R16G16B16A16_FLOAT, nir_type_float32,
       nir_op_f2f32},
      {nir_type_int16, PIPE_FORMAT_R16G16B16A16_SINT, nir_type_int32,
       nir_op_i2i32},
      {nir_type_uint16, PIPE_FORMAT_R16G16B16A16_UINT, nir_type_uint32,
       nir_op_u2u32},
      {nir_type_invalid, PIPE_FORMAT_R8_SINT, nir_type_int32, nir_op_i2i32},
      {nir_type_invalid, PIPE_FORMAT_R8_UINT, nir_type_uint32, nir_op_u2u32},
      {nir_type_invalid, PIPE_FORMAT_R8_UNORM, nir_type_float32, nir_op_f2f32},
   };
   static const unsigned gens[] = {0, 9, 10};

   for (unsigned g = 0; g < ARRAY_SIZE(gens); ++g) {
      const unsigned gen = gens[g];
      for (unsigned bindless = 0; bindless < 2; ++bindless) {
         for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "image store widen");
            nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
            nir_def *sample = nir_imm_intN_t(&b, 0, 16);
            nir_def *lod = nir_imm_intN_t(&b, 0, 16);
            nir_def *val = nir_load_preamble(&b, 4, 16, .base = 0);
            if (bindless) {
               nir_def *handle =
                  nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
               nir_bindless_image_store(&b, handle, coord, sample, val, lod,
                                        .image_dim = GLSL_SAMPLER_DIM_2D,
                                        .format = cases[i].fmt,
                                        .src_type = cases[i].in_type);
            } else {
               nir_image_store(&b, nir_imm_intN_t(&b, 1, 16), coord, sample,
                               val, lod, .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = cases[i].fmt,
                               .src_type = cases[i].in_type);
            }

            agx_nir_lower_texture_for_generation(b.shader, gen);

            bool found = false;
            bool ok = false;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_image_store &&
                      intr->intrinsic != nir_intrinsic_bindless_image_store)
                     continue;
                  found = true;
                  if (gen == 0) {
                     ok = intr->src[3].ssa->bit_size == 16 &&
                          nir_intrinsic_src_type(intr) == cases[i].in_type;
                  } else {
                     nir_instr *def_instr = nir_def_instr(intr->src[3].ssa);
                     ok = intr->src[3].ssa->bit_size == 32 &&
                          nir_intrinsic_src_type(intr) ==
                             cases[i].expected_type &&
                          def_instr->type == nir_instr_type_alu &&
                          nir_instr_as_alu(def_instr)->op ==
                             cases[i].expected_op;
                  }
               }
            }
            ralloc_free(b.shader);

            if (!found || !ok) {
               fprintf(stderr,
                       "image_store widening failed gen=%u bindless=%u case=%u "
                       "(found=%u ok=%u)\n",
                       gen, bindless, i, found, ok);
               return false;
            }
         }
      }
   }

   return true;
}

static bool
test_g18g_rgb565_msaa_epilogs(void)
{
   static const struct {
      const char *name;
      unsigned samples;
      bool additive;
      uint8_t colormask;
      bool sample_shading;
      bool expect_loads;
   } cases[] = {
      {"1x_blend", 1, true, 0x7, false, true},
      {"2x_blend", 2, true, 0x7, false, true},
      {"4x_blend", 4, true, 0x7, false, true},
      {"2x_blend_partial_mask", 2, true, 0x3, false, true},
      {"4x_blend_partial_mask", 4, true, 0x3, false, true},
      {"2x_store", 2, false, 0x7, false, false},
      {"4x_store", 4, false, 0x7, false, false},
      {"2x_preserve_zero", 2, false, 0x0, false, true},
      {"4x_preserve_zero", 4, false, 0x0, false, true},
      {"2x_sample_shaded_blend", 2, true, 0x7, true, true},
      {"4x_sample_shaded_blend", 4, true, 0x7, true, true},
      {"2x_sample_shaded_store", 2, false, 0x7, true, false},
      {"4x_sample_shaded_store", 4, false, 0x7, true, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct agx_fs_epilog_key key = {
         .link.loc_written = 1,
         .link.size_32 = 1,
         .link.colour_comps = 0x4,
         .link.sample_shading = cases[i].sample_shading,
         .nr_samples = cases[i].samples,
      };
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &key);
      memset(key.remap, -1, sizeof(key.remap));
      key.remap[0] = 0;
      key.rt_formats[0] = PIPE_FORMAT_B5G6R5_UNORM;
      key.blend.rt[0].colormask = cases[i].colormask;
      key.blend.rt[0].mode = blend_mode(cases[i].additive);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", cases[i].name);

      if (cases[i].sample_shading) {
         struct agx_fs_epilog_key pixel = key;
         pixel.link.sample_shading = false;
         pixel.defer_monolithic_msaa = true;
         agx_nir_fs_epilog_ex(&b, &pixel, NULL);

         struct agx_g17p_colour_layout layout;
         agx_g17p_colour_layout_init(&layout, key.link.loc_written,
                                     key.link.size_32, key.link.colour_comps,
                                     key.link.packed_colour);
         NIR_PASS(_, b.shader, agx_nir_lower_to_per_sample);
         NIR_PASS(_, b.shader, agx_nir_unroll_g17p_samples_layout,
                  key.nr_samples, &layout);
         bool progress;
         do {
            progress = false;
            NIR_PASS(progress, b.shader, nir_opt_constant_folding);
            NIR_PASS(progress, b.shader, nir_opt_algebraic);
         } while (progress);
         NIR_PASS(_, b.shader, agx_nir_hoist_g17p_zs_writes);
      } else {
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         if (cases[i].samples > 1) {
            nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
            foreach_list_typed(nir_cf_node, node, node, &impl->body) {
               if (node->type == nir_cf_node_loop)
                  nir_cf_node_as_loop(node)->control = nir_loop_control_unroll;
            }
            bool progress;
            do {
               progress = false;
               NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
               NIR_PASS(progress, b.shader, nir_opt_copy_prop);
               NIR_PASS(progress, b.shader, nir_opt_constant_folding);
               NIR_PASS(progress, b.shader, nir_opt_loop_unroll);
               NIR_PASS(progress, b.shader, nir_opt_dead_cf);
               NIR_PASS(progress, b.shader, nir_opt_dce);
            } while (progress);
         }
      }

      NIR_PASS(_, b.shader, agx_nir_lower_g18_tile_samples, key.nr_samples);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key backend = {
         .dev.encoding = AGX_ISA_ENCODING_AGX3C,
         .dev.emit_agx3d = true,
         .dev.chip = AGX_CHIP_G18G,
         .secondary = true,
         .fs.nr_samples = cases[i].samples,
      };
      struct agx_shader_part part = {0};
      bool compiled =
         agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
      ralloc_free(b.shader);
      if (!compiled) {
         fprintf(stderr, "G18G RGB565 epilog failed to compile (%s)\n",
                 cases[i].name);
         free(part.binary);
         return false;
      }

      const uint8_t *code = (const uint8_t *)part.binary + part.info.main_offset;
      const size_t size = part.info.main_size;
      unsigned loads = 0, stores = 0, pixwaits = 0, pixrels = 0;
      uint32_t wait_classes = 0, rel_classes = 0;
      for (size_t off = 0; off < size;) {
         signed n = agx3d_instr_length(code + off, size - off, NULL);
         if (n <= 0 || off + (size_t)n > size) {
            fprintf(stderr, "G18G RGB565 bad AGX3D length (%s off=%zu)\n",
                    cases[i].name, off);
            free(part.binary);
            return false;
         }
         uint64_t fields[AGX3_MAX_FIELDS];
         int32_t form = agx3_decode(&agx3d_table, code + off, (unsigned)n,
                                    AGX3_MN_NONE, fields);
         if (form < 0) {
            fprintf(stderr, "G18G RGB565 AGX3D decode failed (%s off=%zu)\n",
                    cases[i].name, off);
            free(part.binary);
            return false;
         }
         const enum agx3_mnemonic mn = agx3d_table.forms[form].mnemonic;
         if (mn == AGX3_MN_lldcol) {
            loads++;
            const unsigned expected_mask = cases[i].samples > 1 ? 15u : 7u;
            const unsigned expected_sample_kind = cases[i].samples > 1 ? 2u : 1u;
            if (fields[10] != 1 || fields[26] != expected_mask ||
                fields[51] != expected_sample_kind || fields[57] != 0 ||
                fields[79] != 2 ||
                (cases[i].samples > 1 && fields[74] != 2)) {
               fprintf(stderr,
                       "G18G RGB565 unexpected lldcol (%s w=%" PRIu64
                       " mask=%" PRIu64 " sk=%" PRIu64 " off=%" PRIu64
                       " f79=%" PRIu64 " f74=%" PRIu64 ")\n",
                       cases[i].name, fields[10], fields[26], fields[51],
                       fields[57], fields[79], fields[74]);
               free(part.binary);
               return false;
            }
         } else if (mn == AGX3_MN_lstcol) {
            stores++;
            const unsigned expected_sample_kind = cases[i].samples > 1 ? 2u : 1u;
            if (fields[10] != 1 || fields[26] != 7 ||
                fields[51] != expected_sample_kind || fields[57] != 0) {
               fprintf(stderr,
                       "G18G RGB565 unexpected lstcol (%s w=%" PRIu64
                       " mask=%" PRIu64 " sk=%" PRIu64 " off=%" PRIu64 ")\n",
                       cases[i].name, fields[10], fields[26], fields[51],
                       fields[57]);
               free(part.binary);
               return false;
            }
         } else if (mn == AGX3_MN_pixwait) {
            pixwaits++;
            wait_classes |= (uint32_t)fields[14];
         } else if (mn == AGX3_MN_pixrel) {
            pixrels++;
            rel_classes |= (uint32_t)fields[14];
         }
         off += (size_t)n;
      }
      free(part.binary);

      const unsigned expected_loads =
         cases[i].expect_loads ? cases[i].samples : 0;
      const unsigned expected_stores =
         (cases[i].expect_loads || cases[i].sample_shading)
            ? cases[i].samples
            : 1;
      const bool classes_ok =
         cases[i].samples == 1
            ? (pixwaits >= 2 && (wait_classes & 12u) == 12u)
            : (pixwaits >= 1 && pixrels >= 1 &&
               (wait_classes & 12u) == 12u &&
               (rel_classes & 0x20cu) == 0x20cu);
      if (loads != expected_loads || stores != expected_stores ||
          !classes_ok) {
         fprintf(stderr,
                 "G18G RGB565 unexpected counts (%s loads=%u/%u stores=%u/%u "
                 "waits=%u(0x%x) rels=%u(0x%x))\n",
                 cases[i].name, loads, expected_loads, stores, expected_stores,
                 pixwaits, wait_classes, pixrels, rel_classes);
         return false;
      }
   }

   return true;
}

static bool
test_g18g_mrt_epilog_tile_budget(void)
{
   enum pipe_format formats[8];
   for (unsigned rt = 0; rt < 8; ++rt)
      formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;

   /* Gallium's single-sample G18G 8x RGBA32 MRT render-pass layout keeps all
    * eight targets resident with a 128 B sample and 128 KiB tile budget. */
   struct agx_tilebuffer_layout render = agx_build_tilebuffer_layout_with_limits(
      formats, 8, 1, false, 128, 131072, 1024);
   if (render.sample_size_B != 128 || render.max_bytes_per_tile != 131072 ||
       render.max_samples_per_tile != 1024 || agx_tilebuffer_spills(&render)) {
      fprintf(stderr,
              "G18G 8x RGBA32 render layout unexpectedly spilled "
              "(sample=%u max_bytes=%u spills=%u)\n",
              render.sample_size_B, render.max_bytes_per_tile,
              agx_tilebuffer_spills(&render));
      return false;
   }

   /* Copying the render-pass budget into the epilog key before
    * agx_fs_epilog_apply_device_policy() must preserve it so the epilog does
    * not spill RT7 while the render pass keeps RT7 resident. */
   struct agx_fs_epilog_key key = {
      .nr_samples = 1,
      .max_sample_size_B = render.max_sample_size_B,
      .max_bytes_per_tile = render.max_bytes_per_tile,
      .max_samples_per_tile = render.max_samples_per_tile,
   };
   memcpy(key.rt_formats, formats, sizeof(formats));
   agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &key);
   if (key.max_bytes_per_tile != 131072 || key.max_samples_per_tile != 1024) {
      fprintf(stderr,
              "G18G epilog policy clobbered caller tile budget "
              "(max_bytes=%u max_samples=%u)\n",
              key.max_bytes_per_tile, key.max_samples_per_tile);
      return false;
   }

   struct agx_tilebuffer_layout epilog = agx_fs_epilog_tilebuffer_layout(&key);
   if (epilog.sample_size_B != render.sample_size_B ||
       epilog.tile_size != render.tile_size ||
       agx_tilebuffer_spills(&epilog)) {
      fprintf(stderr,
              "G18G 8x RGBA32 epilog layout diverged from render pass "
              "(sample=%u/%u tile=%u/%u rt7_spilled=%u)\n",
              epilog.sample_size_B, render.sample_size_B,
              epilog.tile_size, render.tile_size,
              epilog.spilled[7]);
      return false;
   }
   for (unsigned rt = 0; rt < 8; ++rt) {
      if (epilog.spilled[rt] != render.spilled[rt] ||
          agx_tilebuffer_offset_B(&epilog, rt) !=
             agx_tilebuffer_offset_B(&render, rt)) {
         fprintf(stderr,
                 "G18G 8x RGBA32 RT%u layout mismatch "
                 "(spilled=%u/%u offset=%u/%u)\n",
                 rt, epilog.spilled[rt], render.spilled[rt],
                 agx_tilebuffer_offset_B(&epilog, rt),
                 agx_tilebuffer_offset_B(&render, rt));
         return false;
      }
   }

   /* Callers that leave tile limits zeroed still receive the G18G defaults. */
   const struct {
      uint8_t samples;
      uint32_t expected_bytes;
      uint16_t expected_samples;
   } defaults[] = {
      {1, 32768, 1024},
      {2, 98304, 2048},
      {4, 98304, 2048},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(defaults); ++i) {
      struct agx_fs_epilog_key def_key = {
         .nr_samples = defaults[i].samples,
      };
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &def_key);
      if (def_key.max_bytes_per_tile != defaults[i].expected_bytes ||
          def_key.max_samples_per_tile != defaults[i].expected_samples) {
         fprintf(stderr,
                 "G18G default epilog policy wrong for %ux "
                 "(bytes=%u/%u samples=%u/%u)\n",
                 defaults[i].samples, def_key.max_bytes_per_tile,
                 defaults[i].expected_bytes, def_key.max_samples_per_tile,
                 defaults[i].expected_samples);
         return false;
      }
   }

   return true;
}

int
main(void)
{
   if (!test_r11g11b10_mrt_layout())
      return 1;

   if (!test_bgrx8_mrt_eot_selectors())
      return 1;

   if (!test_g18g_rgb565_msaa_epilogs())
      return 1;

   if (!test_g18g_mrt_epilog_tile_budget())
      return 1;

   if (!test_agx3_spilled_mrt_16bit_epilog())
      return 1;

   if (!test_agx3_image_store_widening())
      return 1;

   if (!test_wboit_background_clear())
      return 1;


   if (!test_wide_rgba8_epilog(4, 0xf, 7) ||
       !test_wide_rgba8_epilog(8, 0xff, 7))
      return 1;
   for (unsigned i = 0; i < ARRAY_SIZE(g17p_sparse_mrt_oracles); ++i) {
      if (!test_wide_rgba8_epilog(8, g17p_sparse_mrt_oracles[i].target_mask,
                                 g17p_sparse_mrt_oracles[i].partition_mask))
         return 1;
   }

   /* No background case here. The wide-MRT class protocol is witnessed on
    * Apple's FRAGMENT programs; its BG constructors keep the ascending,
    * transaction-free shape, and agx3_g17p_rt0_bg_program_generate()'s loader
    * descriptor is built for that. Compiling a clear with the transaction
    * aborts KHR-GL30.draw_buffers.draw_buffers_1 on hardware at "background
    * Ioto program". */

   nir_builder mb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P MRT main");
   nir_store_output(&mb, nir_imm_vec4(&mb, 0.75f, 0.5f, 0.25f, 1.0f),
                    nir_imm_int(&mb, 0), .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .src_type = nir_type_float32);
   nir_store_output(&mb, nir_imm_float(&mb, 0.5f), nir_imm_int(&mb, 0),
                    .write_mask = 0x1,
                    .io_semantics.location = FRAG_RESULT_DATA1,
                    .src_type = nir_type_float32);
   mb.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0) |
                                     BITFIELD64_BIT(FRAG_RESULT_DATA1);
   struct agx_fs_epilog_link_info actual_link = {0};
   agx_nir_lower_fs_output_to_epilog_g17p(mb.shader, &actual_link);
   agx_preprocess_nir(mb.shader);
   struct agx_shader_key main_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .no_stop = true,
      .no_preamble = true,
      .promote_constants = true,
      .promote_textures = true,
   };
   struct agx_shader_part main_part = {0};
   if (!agx_compile_shader_nir(mb.shader, &main_key, &main_part)) {
      fprintf(stderr, "G17P RGBA16F+R8 MRT main did not compile\n");
      return 1;
   }
   if (actual_link.loc_written != 3 || actual_link.size_32 != 3 ||
       actual_link.loc0_w_1) {
      fprintf(stderr, "G17P MRT main did not preserve the full export ABI\n");
      return 1;
   }

   struct agx_shader_part vkquake_part = {0};
   const bool vkquake_ok =
      compile_vkquake_mboit_epilog(&actual_link, &vkquake_part) &&
      vkquake_part.binary && vkquake_part.info.main_offset == 0 &&
      vkquake_part.info.main_size == vkquake_part.info.binary_size &&
      vkquake_part.info.agx3_colour_link.entry_emitted &&
      vkquake_part.info.agx3_colour_link.straight_line &&
      vkquake_part.info.agx3_colour_link.colour_classes == 3 &&
      vkquake_part.info.agx3_colour_link.entry_offset == 0;
   if (!vkquake_ok) {
      fprintf(stderr,
              "G17P vkQuake MBOIT epilog did not preserve one transaction\n");
      return 1;
   }
   /* Full post-RA oracle for the exact vkQuake blend state.  Its partition
    * fences and tile-op order match the clean-room native witness cited in
    * agx3_pack_binary.c, while the complete byte string also keeps both MRT
    * payloads live through the descending stores. RT0's RGBA16F additive
    * blend reads the loaded half channels directly through native mixed-width
    * f32+f16 adds, the last of which takes the clamp as its own saturate,
    * and the second payload is produced directly in its store registers so
    * the second LSTCOL reads r6 without IADD payload copies. */
   static const uint8_t expected_vkquake_coalesced[] = {
      0x87,0x02,0x54,0x00,0x06,0x00,0x87,0x02,0x54,0x20,
      0x08,0x00,0x67,0x06,0x54,0x00,0x00,0x04,0x01,0xc2,
      0x02,0x00,0x00,0x00,0x87,0x02,0x54,0x08,0x08,0x00,
      0x67,0x06,0x54,0x04,0x00,0x00,0x01,0x8e,0x02,0x00,
      0x00,0x00,0x19,0x09,0x3c,0x04,0x00,0xc0,0x29,0x0b,
      0x3c,0x04,0x10,0x00,0x49,0x0d,0x3c,0x06,0x00,0x00,
      0x39,0x0f,0x3c,0x06,0x10,0x00,0x61,0x03,0x1c,0x81,
      0x00,0x02,0x61,0x05,0x1c,0x81,0x04,0x02,0x71,0x09,
      0x1c,0x81,0x00,0x02,0x71,0x07,0x1c,0x81,0x04,0x02,
      0x17,0x04,0x54,0x00,0x01,0x00,0x14,0x6a,0x19,0xb1,
      0x14,0x11,0x81,0x08,0x00,0x02,0x09,0x03,0x19,0x01,
      0x97,0x04,0x54,0x00,0x02,0x00,0x02,0x10,0x44,0xc0,
      0x87,0x02,0x54,0x10,0x08,0x00,0xe7,0x06,0x54,0x00,
      0x00,0x04,0x01,0x42,0x00,0x00,0x00,0x00,0x07,0x02,
      0x54,0x30,0x00,0x00,0x87,0x02,0x54,0x04,0x08,0x00,
      0xe7,0x06,0x54,0x0c,0x00,0x00,0x01,0x0e,0x00,0x00,
      0x00,0x00,0x07,0x02,0x54,0x0c,0x02,0x00,0x0e,0x00,
      0x00,0x00,
   };
   const uint8_t *vkquake_expected = expected_vkquake_coalesced;
   const size_t vkquake_expected_size = sizeof(expected_vkquake_coalesced);
   if (vkquake_part.info.main_size != vkquake_expected_size ||
       memcmp((uint8_t *)vkquake_part.binary + vkquake_part.info.main_offset,
              vkquake_expected, vkquake_expected_size)) {
      fprintf(stderr, "G17P vkQuake phased MRT bytes changed size=%u bytes=",
              vkquake_part.info.main_size);
      for (unsigned i = 0; i < vkquake_part.info.main_size; ++i)
         fprintf(stderr, "%02x", ((uint8_t *)vkquake_part.binary +
                                   vkquake_part.info.main_offset)[i]);
      fputc('\n', stderr);
      return 1;
   }
   free(vkquake_part.binary);

   /* 0.5 is used twice and takes the first constant uniform; the other
    * constants follow in first-use order (0.75, 0.25, 1.0). */
   static const uint8_t expected_main[] = {
      0x4b,0x02,0x01,0x08,0x5b,0x00,0x01,0x08,0x6b,0x04,
      0x01,0x08,0x7b,0x06,0x01,0x08,0x8b,0x00,0x01,0x08,
   };
   if (main_part.info.main_size != sizeof(expected_main) ||
       memcmp((uint8_t *)main_part.binary + main_part.info.main_offset,
              expected_main, sizeof(expected_main)) != 0) {
      fprintf(stderr, "G17P MRT main did not keep distinct RT0/RT1 exports\n");
      return 1;
   }

   struct agx_shader_part part = {0};
   const bool ok = compile_epilog(&actual_link, PIPE_FORMAT_R8_UNORM, false,
                                  true, &part) &&
                   part.info.agx3_colour_link.entry_emitted &&
                   part.info.agx3_colour_link.straight_line &&
                   part.info.agx3_colour_link.colour_classes == 3 &&
                   part.info.agx3_colour_link.entry_offset == 0 &&
                   part.info.main_offset == 0 &&
                   part.info.main_size == part.info.binary_size;
   if (!ok)
      fprintf(stderr, "G17P RGBA16F+R8 MRT epilog did not compile\n");
   static const uint8_t expected_epilog[] = {
      0x87,0x02,0x54,0x00,0x06,0x00,0x87,0x02,0x54,0x20,
      0x08,0x00,0x67,0x06,0x54,0x00,0x00,0x04,0x01,0xc2,
      0x02,0x00,0x00,0x00,0x21,0x09,0x1c,0x81,0x00,0x02,
      0x21,0x0b,0x1c,0x81,0x04,0x02,0x31,0x0d,0x1c,0x81,
      0x00,0x02,0x31,0x0f,0x1c,0x81,0x04,0x02,0x17,0x04,
      0x56,0x00,0x01,0x00,0x14,0x6a,0x19,0x11,0x1c,0x81,
      0x01,0x02,0x00,0x02,0x09,0x01,0x18,0x03,0x97,0x04,
      0x54,0x00,0x02,0x00,0x02,0x10,0x44,0xc0,0x87,0x02,
      0x54,0x10,0x08,0x00,0xe7,0x06,0x54,0x00,0x00,0x04,
      0x01,0x42,0x00,0x00,0x00,0x00,0x07,0x02,0x54,0x30,
      0x00,0x00,0x87,0x02,0x54,0x0c,0x08,0x00,0xe7,0x06,
      0x54,0x04,0x00,0x00,0x01,0x0e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,0x0e,0x00,0x00,0x00,
   };
   uint8_t entry[AGX3_PIXEL_MAX_LENGTH] = {0};
   uint8_t entry_size = 0;
   static const uint8_t stop[] = {0x0e, 0x00, 0x00, 0x00};
   if (ok &&
       (!agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3B, entry,
                                 &entry_size) ||
        entry_size != AGX3_PIXEL_MAX_LENGTH ||
        memcmp((uint8_t *)part.binary + part.info.main_offset, entry,
               entry_size) != 0 ||
        memcmp((uint8_t *)part.binary + part.info.main_offset +
                  part.info.main_size - sizeof(stop),
               stop, sizeof(stop)) != 0)) {
      fprintf(stderr, "G17P MRT epilog entry/stop ABI changed\n");
      return 1;
   }
   if (ok && (part.info.main_size != sizeof(expected_epilog) ||
              memcmp((uint8_t *)part.binary + part.info.main_offset,
                     expected_epilog, sizeof(expected_epilog)) != 0)) {
      fprintf(stderr, "G17P MRT epilog bytes changed size=%u bytes=",
              part.info.main_size);
      for (unsigned i = 0; i < part.info.main_size; ++i)
         fprintf(stderr, "%02x", ((uint8_t *)part.binary +
                                   part.info.main_offset)[i]);
      fputc('\n', stderr);
      return 1;
   }
   free(part.binary);

   memset(&part, 0, sizeof(part));
   if (!compile_rgba8_mrt_epilog(&actual_link,
                                 PIPE_FORMAT_R8G8B8A8_UNORM, false, &part)) {
      fprintf(stderr, "G17P two-RGBA8 MRT did not compile\n");
      return 1;
   }
   static const uint8_t expected_rgba8_mrt[] = {
      0x97,0x0c,0x54,0x00,0x02,0x10,0x2a,0x54,0x44,0xc2,
      0x97,0x04,0x54,0x01,0x02,0x18,0x3a,0x54,0x44,0xc2,
      0x97,0x04,0x54,0x02,0x02,0x20,0x4a,0x54,0x44,0xc2,
      0x97,0x04,0x54,0x03,0x02,0x28,0x5a,0x54,0x44,0xc2,
      0x87,0x02,0x54,0x00,0x06,0x00,
      0x87,0x02,0x54,0x30,0x08,0x00,
      0xe7,0x06,0x54,0x02,0x00,0x02,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x30,0x00,0x00,
      0x87,0x02,0x54,0x0c,0x08,0x00,
      0xe7,0x06,0x54,0x00,0x00,0x00,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,
      0x0e,0x00,0x00,0x00,
   };
   static const uint8_t apple_transaction[] = {
      0x87,0x02,0x54,0x00,0x06,0x00,
      0x87,0x02,0x54,0x30,0x08,0x00,
      0xe7,0x06,0x54,0x02,0x00,0x02,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x30,0x00,0x00,
      0x87,0x02,0x54,0x0c,0x08,0x00,
      0xe7,0x06,0x54,0x00,0x00,0x00,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,
      0x0e,0x00,0x00,0x00,
   };
   const uint8_t *rgba8_code =
      (uint8_t *)part.binary + part.info.main_offset;
   if (part.info.main_size != sizeof(expected_rgba8_mrt) ||
       memcmp(rgba8_code, expected_rgba8_mrt,
              sizeof(expected_rgba8_mrt)) ||
       !part.info.agx3_colour_link.entry_emitted ||
       !part.info.agx3_colour_link.straight_line ||
       part.info.agx3_colour_link.colour_classes != 3 ||
       part.info.agx3_colour_link.entry_offset != 40 ||
       memcmp(rgba8_code + 40, apple_transaction,
              sizeof(apple_transaction))) {
      fprintf(stderr, "G17P two-RGBA8 MRT transaction changed size=%u bytes=",
              part.info.main_size);
      for (unsigned i = 0; i < part.info.main_size; ++i)
         fprintf(stderr, "%02x", rgba8_code[i]);
      fputc('\n', stderr);
      return 1;
   }
   free(part.binary);

   free(main_part.binary);
   ralloc_free(mb.shader);
   return ok ? 0 : 1;
}
