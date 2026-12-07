/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_shader.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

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
   nir_store_global(b, val, nir_imm_int64(b, addr), .align_mul = 4);
}

static nir_intrinsic_instr *
find_store_at(nir_shader *nir, uint64_t addr)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global &&
                nir_src_is_const(intr->src[1]) &&
                nir_src_as_uint(intr->src[1]) == addr)
               return intr;
         }
      }
   }
   return NULL;
}

static unsigned
count_alu_op(nir_shader *nir, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

/* Sharing limit = usub_sat(bound, 3) rewrites sibling constant-offset SSBO
 * bounds_agx and merged-word usub_sat(bound, x) checks so the raw descriptor
 * size has no remaining main-program uses, while leaving constant-buffer
 * bounds_agx(..., bound) untouched for preamble uniform DMA. */
static void
test_share_bound_limits_kills_raw_size_in_main(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "share_bound_limits");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *size = make_input_u32(&b, 8);
   nir_def *off0 = make_input_u32(&b, 12);
   nir_def *off1 = make_input_u32(&b, 16);

   /* Dynamic 32-bit SSBO read using bounds_lt_agx(..., usub_sat(size, 3)). */
   nir_def *d0 = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                                 .align_mul = 4);
   nir_def *lim = nir_usub_sat(&b, size, nir_imm_int(&b, 3));
   nir_def *r0 = nir_bounds_lt_agx(&b, d0, off0, lim);

   /* Constant-offset non-constant SSBO read: bounds_agx(d1, 20, size). */
   nir_def *d1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16),
                                 .align_mul = 4);
   nir_def *r1 = nir_bounds_agx(&b, d1, nir_imm_int(&b, 20), size);

   /* Merged vec2 remainder: rem = usub_sat(size, off1), bounds 4 and 8. */
   nir_def *v = nir_load_global(&b, 2, 32, nir_iadd(&b, base, nir_u2u64(&b, off1)),
                                .align_mul = 4);
   nir_def *rem = nir_usub_sat(&b, size, off1);
   nir_def *r2 = nir_bounds_agx(&b, nir_channel(&b, v, 0), nir_imm_int(&b, 4), rem);
   nir_def *r3 = nir_bounds_agx(&b, nir_channel(&b, v, 1), nir_imm_int(&b, 8), rem);

   store_at(&b, 0x200000000ull, nir_vec4(&b, r0, r1, r2, r3));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_share_bound_limits);
   CHECK(progress);
   nir_validate_shader(b.shader, "share_bound_limits");

   /* Raw size should now be used ONLY by the canonical usub_sat(size, 3). */
   unsigned size_uses = 0;
   nir_foreach_use_including_if(src, size) {
      CHECK(!nir_src_is_if(src));
      nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(src));
      CHECK(alu->op == nir_op_usub_sat &&
            nir_alu_src_as_uint(alu->src[1]) == 3u);
      size_uses++;
   }
   CHECK(size_uses == 1);

   /* r1 became bounds_lt_agx(d1, 16, limit); r2/r3 became 1 and 5 <= usub_sat(limit, off1). */
   nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
   CHECK(st);
   nir_scalar s1 = nir_scalar_resolved(st->src[0].ssa, 1);
   CHECK(nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_bounds_lt_agx);
   CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s1, 1)) == 16u);

   nir_scalar s2 = nir_scalar_resolved(st->src[0].ssa, 2);
   nir_scalar s3 = nir_scalar_resolved(st->src[0].ssa, 3);
   CHECK(nir_scalar_is_alu(s2) && nir_scalar_alu_op(s2) == nir_op_bounds_agx);
   CHECK(nir_scalar_is_alu(s3) && nir_scalar_alu_op(s3) == nir_op_bounds_agx);
   CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s2, 1)) == 1u);
   CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s3, 1)) == 5u);
   ralloc_free(b.shader);
}

/* Constant-offset load_global_constant keeps bounds_agx(..., size) untouched
 * while sibling non-constant SSBO checks still rewrite to limit. */
static void
test_share_bound_limits_preserves_const_ubo_bounds(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "share_bound_limits_ubo");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *size = make_input_u32(&b, 8);
   nir_def *off = make_input_u32(&b, 12);

   nir_def *d_dyn = nir_load_global_constant(
      &b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off)), .align_mul = 4);
   nir_def *r_dyn =
      nir_bounds_lt_agx(&b, d_dyn, off, nir_usub_sat(&b, size, nir_imm_int(&b, 3)));

   nir_def *d_ubo = nir_load_global_constant(
      &b, 1, 32, nir_iadd_imm(&b, base, 16), .align_mul = 4);
   nir_def *r_ubo = nir_bounds_agx(&b, d_ubo, nir_imm_int(&b, 20), size);

   store_at(&b, 0x200000000ull, nir_vec2(&b, r_dyn, r_ubo));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_share_bound_limits);
   CHECK(!progress);
   nir_validate_shader(b.shader, "share_bound_limits_ubo");

   nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
   CHECK(st);
   nir_scalar s1 = nir_scalar_resolved(st->src[0].ssa, 1);
   CHECK(nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_bounds_agx);
   CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s1, 1)) == 20u);
   ralloc_free(b.shader);
}

/* agx_nir_share_bounds shares bounds_lt_agx on iadd.nuw / uadd_sat offsets
 * without needing size_below_u32_max, and does NOT emit redundant usub_sat
 * for bare duplicate bounds_lt_agx(d, x, limit) checks. */
static void
test_share_bounds_handles_bounds_lt_agx(void)
{
   /* Case 1: uadd_sat(X, 4), uadd_sat(X, 8) under bounds_lt_agx share one
    * usub_sat(limit, uadd_sat(X, 4)) even with size_below_u32_max == false. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "share_bounds_lt_sat");
      nir_def *x = make_input_u32(&b, 0);
      nir_def *limit = make_input_u32(&b, 4);
      nir_def *d0 = make_input_u32(&b, 8);
      nir_def *d1 = make_input_u32(&b, 12);

      nir_def *r0 =
         nir_bounds_lt_agx(&b, d0, nir_uadd_sat(&b, x, nir_imm_int(&b, 4)), limit);
      nir_def *r1 =
         nir_bounds_lt_agx(&b, d1, nir_uadd_sat(&b, x, nir_imm_int(&b, 8)), limit);
      store_at(&b, 0x200000000ull, nir_vec2(&b, r0, r1));

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_share_bounds, false);
      CHECK(progress);
      nir_validate_shader(b.shader, "share_bounds_lt_sat");

      CHECK(count_alu_op(b.shader, nir_op_usub_sat) == 1);
      CHECK(count_alu_op(b.shader, nir_op_bounds_agx) == 2);
      CHECK(count_alu_op(b.shader, nir_op_bounds_lt_agx) == 0);

      nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
      CHECK(st);
      nir_scalar s0 = nir_scalar_resolved(st->src[0].ssa, 0);
      nir_scalar s1 = nir_scalar_resolved(st->src[0].ssa, 1);
      CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s0, 1)) == 1u);
      CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s1, 1)) == 5u);
      ralloc_free(b.shader);
   }

   /* Case 2: bare duplicate bounds_lt_agx(d0, x, limit) and
    * bounds_lt_agx(d1, x, limit) have zero offset ALU and must not be
    * rewritten into an extra usub_sat. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "share_bounds_lt_bare");
      nir_def *x = make_input_u32(&b, 0);
      nir_def *limit = make_input_u32(&b, 4);
      nir_def *d0 = make_input_u32(&b, 8);
      nir_def *d1 = make_input_u32(&b, 12);

      nir_def *r0 = nir_bounds_lt_agx(&b, d0, x, limit);
      nir_def *r1 = nir_bounds_lt_agx(&b, d1, x, limit);
      store_at(&b, 0x200000000ull, nir_vec2(&b, r0, r1));

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_share_bounds, false);
      CHECK(!progress);
      CHECK(count_alu_op(b.shader, nir_op_usub_sat) == 0);
      CHECK(count_alu_op(b.shader, nir_op_bounds_lt_agx) == 2);
      ralloc_free(b.shader);
   }
}

/* End-to-end AGX3B and AGX3C compile of a compute shader with bounds_lt_agx +
 * uniform usub_sat(size, 3) verifies preamble hoisting and clean packing. */
static void
test_agx3_compile_bounds_lt_agx(void)
{
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
   } targets[] = {
      {AGX_CHIP_G16S, AGX_ISA_ENCODING_AGX3B},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };

   for (unsigned t = 0; t < ARRAY_SIZE(targets); t++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "agx3_bounds_lt");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *desc = nir_load_preamble(&b, 4, 32, .base = 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *size = nir_channel(&b, desc, 2);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_ishl_imm(&b, gid, 2);

      nir_def *data = nir_load_global(
         &b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off)), .align_mul = 4);
      nir_def *lim = nir_usub_sat(&b, size, nir_imm_int(&b, 3));
      nir_def *checked = nir_bounds_lt_agx(&b, data, off, lim);
      nir_store_global(&b, checked, nir_iadd(&b, base, nir_u2u64(&b, off)),
                       .align_mul = 4);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = targets[t].chip, .encoding = targets[t].enc},
         .reserved_preamble = 8,
         .agx3_native_cprog = true,
         .has_scratch = true,
         .max_scratch_B = 1u << 16,
      };
      struct agx_shader_part out = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &out));
      CHECK(out.binary && out.info.binary_size > 0);
      CHECK(out.info.has_preamble);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* agx_nir_share_bounds handles record-field ior/redundant-iand low-bit proofs,
 * nir_unsigned_upper_bound no-wrap proofs, and 2-source loop induction phis. */
static void
test_share_bounds_low_bits_upper_bound_and_phi(void)
{
   /* 1. Record-field ior + redundant iand: iand(ior(0x10, iand(y, ~0x3f)), ~3)
    * has bits [5:0] == 0x10, so +0x18 and +0x20 cannot carry out of bit 5. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "share_bounds_low_bits");
      nir_def *y = make_input_u32(&b, 0);
      nir_def *limit = make_input_u32(&b, 4);
      nir_def *d0 = make_input_u32(&b, 8);
      nir_def *d1 = make_input_u32(&b, 12);
      nir_def *d2 = make_input_u32(&b, 16);

      nir_def *base = nir_iand_imm(
         &b, nir_ior_imm(&b, nir_iand_imm(&b, y, 0xffffffc0u), 0x10u),
         0xfffffffcu);
      nir_def *r0 = nir_bounds_lt_agx(&b, d0, base, limit);
      nir_def *r1 = nir_bounds_lt_agx(&b, d1, nir_iadd_imm(&b, base, 0x18), limit);
      nir_def *r2 = nir_bounds_lt_agx(&b, d2, nir_iadd_imm(&b, base, 0x20), limit);
      store_at(&b, 0x200000000ull, nir_vec3(&b, r0, r1, r2));

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_share_bounds, false);
      CHECK(progress);
      nir_validate_shader(b.shader, "share_bounds_low_bits");

      CHECK(count_alu_op(b.shader, nir_op_usub_sat) == 1);
      CHECK(count_alu_op(b.shader, nir_op_bounds_agx) == 3);
      CHECK(count_alu_op(b.shader, nir_op_bounds_lt_agx) == 0);
      ralloc_free(b.shader);
   }

   /* 2. Bounded upper bound: iand(y, 0x7ff0) + {0, 0xc, 0x14} cannot wrap
    * uint32_t even though 0x14 >= 16 (trailing-zero alignment alone fails). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "share_bounds_ub");
      nir_def *y = make_input_u32(&b, 0);
      nir_def *limit = make_input_u32(&b, 4);
      nir_def *d0 = make_input_u32(&b, 8);
      nir_def *d1 = make_input_u32(&b, 12);
      nir_def *d2 = make_input_u32(&b, 16);

      nir_def *x = nir_iand_imm(&b, y, 0x7ff0u);
      nir_def *r0 = nir_bounds_lt_agx(&b, d0, x, limit);
      nir_def *r1 = nir_bounds_lt_agx(&b, d1, nir_iadd_imm(&b, x, 0x0c), limit);
      nir_def *r2 = nir_bounds_lt_agx(&b, d2, nir_iadd_imm(&b, x, 0x14), limit);
      store_at(&b, 0x200000000ull, nir_vec3(&b, r0, r1, r2));

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_share_bounds, false);
      CHECK(progress);
      nir_validate_shader(b.shader, "share_bounds_ub");

      CHECK(count_alu_op(b.shader, nir_op_usub_sat) == 1);
      CHECK(count_alu_op(b.shader, nir_op_bounds_agx) == 3);
      CHECK(count_alu_op(b.shader, nir_op_bounds_lt_agx) == 0);
      ralloc_free(b.shader);
   }

   /* 3. Loop induction phi with init=0 and step=+64 preserves 64B alignment. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "share_bounds_phi");
      nir_def *limit = make_input_u32(&b, 4);
      nir_def *trip = make_input_u32(&b, 8);
      nir_def *d0 = make_input_u32(&b, 12);
      nir_def *d1 = make_input_u32(&b, 16);
      nir_def *d2 = make_input_u32(&b, 20);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_block *pre = nir_cursor_current_block(b.cursor);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_loop_first_block(loop);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr *acc = nir_phi_instr_create(b.shader);
      nir_def_init(&acc->instr, &acc->def, 1, 32);

      nir_def *idx = &phi->def;
      nir_def *r0 = nir_bounds_lt_agx(&b, d0, idx, limit);
      nir_def *r1 = nir_bounds_lt_agx(&b, d1, nir_iadd_imm(&b, idx, 16), limit);
      nir_def *r2 = nir_bounds_lt_agx(&b, d2, nir_iadd_imm(&b, idx, 32), limit);
      nir_def *acc_next = nir_iadd(&b, &acc->def, nir_iadd(&b, r0, nir_iadd(&b, r1, r2)));
      nir_def *next = nir_iadd_imm(&b, idx, 64);

      nir_push_if(&b, nir_uge(&b, next, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_pop_loop(&b, loop);

      nir_phi_instr_add_src(phi, pre, zero);
      nir_phi_instr_add_src(phi, latch, next);
      nir_phi_instr_add_src(acc, pre, zero);
      nir_phi_instr_add_src(acc, latch, acc_next);
      nir_instr_insert(nir_before_block(hdr), &phi->instr);
      nir_instr_insert(nir_before_block(hdr), &acc->instr);

      store_at(&b, 0x200000000ull, acc_next);

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_share_bounds, false);
      CHECK(progress);
      nir_validate_shader(b.shader, "share_bounds_phi");

      CHECK(count_alu_op(b.shader, nir_op_usub_sat) == 1);
      CHECK(count_alu_op(b.shader, nir_op_bounds_agx) == 3);
      CHECK(count_alu_op(b.shader, nir_op_bounds_lt_agx) == 0);
      ralloc_free(b.shader);
   }
}

/* agx_nir_lower_word_bounds must still run after uniform DMA lowering when
 * g17p_uniform_dma is active, so surviving preamble constant-offset checks
 * past 255 bytes keep immediate word bounds instead of materializing offsets. */
static void
test_g17p_word_bounds_runs_with_uniform_dma(void)
{
   unsigned instrs[2] = {0, 0};
   for (unsigned dma = 0; dma < 2; dma++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g17p_word_bounds_dma");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *desc = nir_load_preamble(&b, 4, 32, .base = 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *size = nir_channel(&b, desc, 2);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      nir_def *sum = gid;
      for (unsigned i = 0; i < 8; i++) {
         unsigned off = 320 + i * 32;
         nir_def *d = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, off),
                                      .align_mul = 4, .access = ACCESS_CAN_REORDER);
         nir_def *chk = nir_bounds_agx(&b, d, nir_imm_int(&b, off + 4), size);
         sum = nir_iadd(&b, sum, chk);
      }
      nir_store_global(&b, sum, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2))),
                       .align_mul = 4);

      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {
         .dev = {.chip = AGX_CHIP_G17P, .encoding = AGX_ISA_ENCODING_AGX3B},
         .reserved_preamble = 8,
         .agx3_native_cprog = true,
         .g17p_uniform_dma = (dma == 1),
         .has_scratch = true,
         .max_scratch_B = 1u << 16,
      };
      struct agx_shader_part out = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &out));
      CHECK(out.binary && out.info.binary_size > 0);
      CHECK(out.info.has_preamble);
      instrs[dma] = out.info.stats.instrs;
      free(out.binary);
      ralloc_free(b.shader);
   }
   CHECK(instrs[1] <= instrs[0]);
}

int
main(void)
{
   test_share_bound_limits_kills_raw_size_in_main();
   test_share_bound_limits_preserves_const_ubo_bounds();
   test_share_bounds_handles_bounds_lt_agx();
   test_agx3_compile_bounds_lt_agx();
   test_share_bounds_low_bits_upper_bound_and_phi();
   test_g17p_word_bounds_runs_with_uniform_dma();
   return 0;
}
