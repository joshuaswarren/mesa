/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_shader.h"
#include "asahi/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct shader_counts {
   unsigned load_global;
   unsigned load_global_max_comps;
   unsigned load_global_max_bits;
   unsigned load_global_const;
   unsigned load_global_const_max_comps;
   unsigned load_global_const_off;
   unsigned load_global_bounded;
};

static struct shader_counts
count_ops(nir_shader *nir)
{
   struct shader_counts c = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global) {
               c.load_global++;
               if (intr->num_components > c.load_global_max_comps)
                  c.load_global_max_comps = intr->num_components;
               if (intr->def.bit_size > c.load_global_max_bits)
                  c.load_global_max_bits = intr->def.bit_size;
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               c.load_global_const++;
               if (intr->num_components > c.load_global_const_max_comps)
                  c.load_global_const_max_comps = intr->num_components;
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant_offset) {
               c.load_global_const_off++;
            } else if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
               c.load_global_bounded++;
            }
         }
      }
   }
   return c;
}

static nir_def *
make_input_u32(nir_builder *b, unsigned offset)
{
   return nir_load_global_constant(b, 1, 32,
                                   nir_imm_int64(b, 0x100000000ull + offset),
                                   .align_mul = 4);
}

static nir_def *
make_input_u64(nir_builder *b, unsigned offset)
{
   return nir_load_global_constant(b, 1, 64,
                                   nir_imm_int64(b, 0x100000000ull + offset),
                                   .align_mul = 8);
}

static void
store_at(nir_builder *b, uint64_t addr, nir_def *val)
{
   nir_store_global(b, val, nir_imm_int64(b, addr),
                    .align_mul = 4,
                    .write_mask = (1u << val->num_components) - 1);
}

static bool
run_g16_merge(nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT rob)
{
   bool merged = false;
   NIR_PASS(merged, nir, hk_nir_g16_merge_bounded_loads, rob, rob);
   return merged;
}

/* Regression: unbounded load_global at base + u2u64(x) and base + u2u64(x + 4)
 * with arbitrary 32-bit x must NOT merge because x = 0xfffffffc wraps the
 * second offset to 0, whereas a merged vec2 reads at base + 0x100000000. */
static void
test_unbounded_rejects_raw_global_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_raw_global_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *x = make_input_u32(&b, 8);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, x));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4)));
   nir_def *l0 = nir_load_global(&b, 1, 32, a0, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, a1, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_raw_global_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 1);
   ralloc_free(b.shader);
}

/* Regression: unbounded load_global_constant_offset(base, x) and
 * load_global_constant_offset(base, x + 4) with arbitrary 32-bit x must NOT
 * merge without a no-wrap proof. */
static void
test_unbounded_rejects_constant_offset_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_const_off_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *x = make_input_u32(&b, 8);

   nir_def *l0 = nir_load_global_constant_offset(&b, 1, 32, base, x,
                                                 .align_mul = 4,
                                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_constant_offset(&b, 1, 32, base,
                                                 nir_iadd_imm(&b, x, 4),
                                                 .align_mul = 4,
                                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_const_off_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_const_off == 2);
   CHECK(c.load_global_const == 2); /* make_input_u64 + make_input_u32 only */
   ralloc_free(b.shader);
}

/* Regression: x = idx << 3 is 8-byte aligned, so x + 4 and x + 8 straddle the
 * 8-byte alignment boundary (at idx = 0x1fffffff, x = 0xfffffff8, x + 4 =
 * 0xfffffffc, x + 8 wraps to 0). Must NOT merge. */
static void
test_unbounded_rejects_straddling_aligned_boundary(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_straddle_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *x = nir_ishl_imm(&b, idx, 3);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4)));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 8)));
   nir_def *l0 = nir_load_global(&b, 1, 32, a0, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, a1, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_straddle_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 1);
   ralloc_free(b.shader);
}

/* Regression: constant offsets 0xfffffffc and 0 wrap 32-bit addition and must
 * stay separate. */
static void
test_unbounded_rejects_const_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_const_wrap");
   nir_def *base = make_input_u64(&b, 0);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, nir_imm_int(&b, 0xfffffffcu)));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_imm_int(&b, 0u)));
   nir_def *l0 = nir_load_global(&b, 1, 32, a0, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, a1, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_const_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 1);
   ralloc_free(b.shader);
}

/* Trimming at wrap boundary: with x = idx << 3 (8B-aligned) and three dwords
 * at x + 0, x + 4, x + 8, the first two stay within [x, x + 7] (cannot wrap)
 * and merge into a vec2, while x + 8 crosses the 8B boundary and stays scalar. */
static void
test_unbounded_trims_run_at_wrap_boundary(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_trim_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *x = nir_ishl_imm(&b, idx, 3);

   nir_def *l0 = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, x)),
                                 .align_mul = 8, .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4))),
                                 .align_mul = 4, .access = ACCESS_CAN_REORDER);
   nir_def *l2 = nir_load_global(&b, 1, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 8))),
                                 .align_mul = 8, .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec3(&b, l0, l1, l2));

   CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_trim_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 2);
   ralloc_free(b.shader);
}

/* Positive unbounded case: 16B-aligned x = idx << 4 with 4 adjacent dwords at
 * x + 0..12 cannot wrap and merges into one vec4 load (both load_global and
 * load_global_constant_offset). */
static void
test_unbounded_merges_aligned_no_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_aligned_no_wrap");
   nir_def *base0 = make_input_u64(&b, 0);
   nir_def *base1 = make_input_u64(&b, 8);
   nir_def *idx = make_input_u32(&b, 16);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *g[4], *k[4];
   for (unsigned j = 0; j < 4; j++) {
      nir_def *off = j ? nir_iadd_imm(&b, x, j * 4) : x;
      g[j] = nir_load_global(&b, 1, 32, nir_iadd(&b, base0, nir_u2u64(&b, off)),
                             .align_mul = j == 0 ? 16 : 4,
                             .access = ACCESS_CAN_REORDER);
      k[j] = nir_load_global_constant_offset(&b, 1, 32, base1, off,
                                             .align_mul = j == 0 ? 16 : 4,
                                             .access = ACCESS_CAN_REORDER);
   }
   store_at(&b, 0x200000000ull, nir_vec4(&b, g[0], g[1], g[2], g[3]));
   store_at(&b, 0x200000010ull, nir_vec4(&b, k[0], k[1], k[2], k[3]));

   CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_aligned_no_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 4);
   CHECK(c.load_global_const_off == 0);
   CHECK(c.load_global_const == 4); /* 3 inputs + 1 merged vec4 */
   CHECK(c.load_global_const_max_comps == 4);
   ralloc_free(b.shader);
}

/* Positive unbounded case: non-power-of-two stride with explicit iadd.nuw
 * proves no unsigned wrap and still merges. */
static void
test_unbounded_merges_iadd_nuw(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_unbounded_nuw");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *row = nir_imul_imm(&b, idx, 12);

   nir_def *off0 = nir_iadd(&b, row, nir_imm_int(&b, 4));
   nir_def_as_alu(off0)->no_unsigned_wrap = true;
   nir_def *off1 = nir_iadd(&b, row, nir_imm_int(&b, 8));
   nir_def_as_alu(off1)->no_unsigned_wrap = true;

   nir_def *l0 = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                                 .align_mul = 4, .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off1)),
                                 .align_mul = 4, .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_unbounded_nuw");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 2);
   ralloc_free(b.shader);
}

/* 16-bit unbounded wrap boundary: with x = idx << 2 (4B-aligned), offsets x + 2
 * and x + 4 can wrap at x = 0xfffffffc and must stay scalar, while x + 0 and
 * x + 2 stay within [x, x + 3] and merge into a 2x16-bit load. */
static void
test_unbounded_16bit_wrap_boundary(void)
{
   /* Wrapping pair x + 2, x + 4: must NOT merge. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_16b_wrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *x = nir_ishl_imm(&b, idx, 2);

      nir_def *l0 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 2))),
                                    .align_mul = 2, .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4))),
                                    .align_mul = 4, .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, nir_u2u32(&b, l0), nir_u2u32(&b, l1)));

      CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
      nir_validate_shader(b.shader, "g16_16b_wrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global == 2);
      CHECK(c.load_global_max_comps == 1);
      ralloc_free(b.shader);
   }

   /* Non-wrapping pair x + 0, x + 2: merges to 2x16-bit load. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_16b_nowrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *x = nir_ishl_imm(&b, idx, 2);

      nir_def *l0 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, x)),
                                    .align_mul = 4, .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 2))),
                                    .align_mul = 2, .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, nir_u2u32(&b, l0), nir_u2u32(&b, l1)));

      CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
      nir_validate_shader(b.shader, "g16_16b_nowrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_max_comps == 2);
      CHECK(c.load_global_max_bits == 16);
      ralloc_free(b.shader);
   }
}

/* Regression: bounded loads mixing uadd_sat(x, 12) with wrapping iadd(x, 16)
 * when x is only 16B-aligned must NOT merge under either DISABLED or ROBUST. */
static void
test_bounded_rejects_wrapping_iadd(void)
{
   const VkPipelineRobustnessBufferBehaviorEXT modes[] = {
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
   };
   for (unsigned m = 0; m < ARRAY_SIZE(modes); m++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_bounded_wrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *x = nir_ishl_imm(&b, idx, 4);

      nir_def *off0 = nir_uadd_sat(&b, x, nir_imm_int(&b, 12));
      nir_def *off1 = nir_iadd_imm(&b, x, 16);
      nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, off0, size,
                                            .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base, off1, size,
                                            .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

      CHECK(!run_g16_merge(b.shader, modes[m]));
      nir_validate_shader(b.shader, "g16_bounded_wrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 2);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }
}

/* Positive bounded case: 16B-aligned uadd_sat structured-buffer loads under
 * robustBufferAccess2 merge into one 4x32-bit load_global. */
static void
test_bounded_merges_aligned_uadd_sat_vec4(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_bounded_vec4");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *l[4];
   for (unsigned j = 0; j < 4; j++) {
      nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
      l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                     .align_mul = j == 0 ? 16 : 4,
                                     .access = ACCESS_CAN_REORDER);
   }
   store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

   CHECK(run_g16_merge(b.shader,
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
   nir_validate_shader(b.shader, "g16_bounded_vec4");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 4);
   ralloc_free(b.shader);
}

/* Regression: a saturated uadd_sat nested under wrapping arithmetic (e.g.
 * iadd(uadd_sat(idx << 4, 16), 0x4000)) can saturate to UINT32_MAX and wrap to
 * 0x3fff (last byte of a 16 KiB page) while still satisfying x < bound.
 * g16_offset_aligned must NOT propagate the x < bound non-saturation guard
 * into nested wrapping arithmetic, so robust bounded loads stay scalar. */
static void
test_bounded_rejects_saturated_add_under_wrapping_arith(void)
{
   /* Case 1: iadd(uadd_sat(idx << 4, 16), 0x4000) -> 0x3fff on saturation. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_sat_under_iadd");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *inner = nir_uadd_sat(&b, nir_ishl_imm(&b, idx, 4),
                                    nir_imm_int(&b, 16));
      nir_def *x = nir_iadd_imm(&b, inner, 0x4000);

      nir_def *l[4];
      for (unsigned j = 0; j < 4; j++) {
         nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
         l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                        .align_mul = 4,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

      CHECK(!run_g16_merge(b.shader,
                           VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
      nir_validate_shader(b.shader, "g16_sat_under_iadd");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 4);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }

   /* Case 2: isub(uadd_sat(idx << 4, 16), 16) -> 0xffffffef on saturation. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_sat_under_isub");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *inner = nir_uadd_sat(&b, nir_ishl_imm(&b, idx, 4),
                                    nir_imm_int(&b, 16));
      nir_def *x = nir_isub(&b, inner, nir_imm_int(&b, 16));

      nir_def *l[4];
      for (unsigned j = 0; j < 4; j++) {
         nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
         l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                        .align_mul = 4,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

      CHECK(!run_g16_merge(b.shader,
                           VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
      nir_validate_shader(b.shader, "g16_sat_under_isub");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 4);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }

   /* Case 3 (positive control): top-level uadd_sat(idx << 4, 16) tested
    * directly by the bound cannot saturate when x < bound, so it still merges. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_sat_top_level");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *x = nir_uadd_sat(&b, nir_ishl_imm(&b, idx, 4),
                                nir_imm_int(&b, 16));

      nir_def *l[4];
      for (unsigned j = 0; j < 4; j++) {
         nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
         l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                        .align_mul = j == 0 ? 16 : 4,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

      CHECK(run_g16_merge(b.shader,
                          VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
      nir_validate_shader(b.shader, "g16_sat_top_level");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_max_comps == 4);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   test_unbounded_rejects_raw_global_wrap();
   test_unbounded_rejects_constant_offset_wrap();
   test_unbounded_rejects_straddling_aligned_boundary();
   test_unbounded_rejects_const_wrap();
   test_unbounded_trims_run_at_wrap_boundary();
   test_unbounded_merges_aligned_no_wrap();
   test_unbounded_merges_iadd_nuw();
   test_unbounded_16bit_wrap_boundary();
   test_bounded_rejects_wrapping_iadd();
   test_bounded_merges_aligned_uadd_sat_vec4();
   test_bounded_rejects_saturated_add_under_wrapping_arith();
   return 0;
}
