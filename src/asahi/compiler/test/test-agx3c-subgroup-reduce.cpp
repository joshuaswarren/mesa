/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <string.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "asahi/isa/disasm.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static struct agx_shader_key
agx3c_key(bool emit_agx3d = false)
{
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.emit_agx3d = emit_agx3d;
   key.reserved_preamble = 16;
   return key;
}

static struct agx_shader_key
agx3b_key(enum agx_chip chip)
{
   struct agx_shader_key key = {};
   key.dev.chip = chip;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 16;
   return key;
}

static bool
display_is(const char *display, const char *name)
{
   if (!display)
      return false;
   size_t len = strlen(name);
   if (strncmp(display, name, len) != 0)
      return false;
   return display[len] == '\0' || display[len] == ' ';
}

static unsigned
count_intr(const nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static void
emit_shared_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

/* Build a tree reduction over wg invocations (power of 2: 16, 32, or 64) for a
 * vec2 fadd array (at byte 0) and a scalar iadd array (at byte wg * 8). */
static nir_builder
build_tree_reduction(unsigned wg, bool read_intermediate, bool dynamic_reader,
                     bool all_lanes_read_slot0, bool divergent_guard,
                     bool exact_fadd = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tree-reduce");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = wg * 12;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *dyn_idx = nir_load_preamble(&b, 1, 32, .base = 8);

   nir_def *v = nir_load_global(&b, 3, 32,
                                nir_iadd(&b, in_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 12))),
                                .align_mul = 4);
   nir_def *vf = nir_vec2(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1));
   nir_def *vi = nir_channel(&b, v, 2);

   if (divergent_guard)
      nir_push_if(&b, nir_ine_imm(&b, tid, 31));

   nir_def *f_off = nir_ishl_imm(&b, tid, 3);
   nir_def *i_off = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), wg * 8);
   nir_store_shared(&b, vf, f_off, .base = 0, .write_mask = 0x3, .align_mul = 8);
   nir_store_shared(&b, vi, i_off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   emit_shared_barrier(&b);

   for (unsigned stride = wg / 2; stride >= 1; stride >>= 1) {
      nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                    : nir_ult_imm(&b, tid, stride);
      nir_push_if(&b, cond);
      nir_def *f_lo_off = (stride == 1) ? nir_imm_int(&b, 0) : f_off;
      nir_def *f_hi_off = (stride == 1) ? nir_imm_int(&b, 8)
                                        : nir_iadd_imm(&b, f_off, stride * 8);
      nir_def *flo = nir_load_shared(&b, 2, 32, f_lo_off, .base = 0, .align_mul = 8);
      nir_def *fhi = nir_load_shared(&b, 2, 32, f_hi_off, .base = 0, .align_mul = 8);
      b.fp_math_ctrl = exact_fadd ? nir_fp_exact : 0;
      nir_def *fx = nir_fadd(&b, nir_channel(&b, flo, 0), nir_channel(&b, fhi, 0));
      nir_def *fy = nir_fadd(&b, nir_channel(&b, flo, 1), nir_channel(&b, fhi, 1));
      b.fp_math_ctrl = 0;
      nir_store_shared(&b, nir_vec2(&b, fx, fy), f_lo_off, .base = 0,
                       .write_mask = 0x3, .align_mul = 8);

      nir_def *i_lo_off = (stride == 1) ? nir_imm_int(&b, wg * 8) : i_off;
      nir_def *i_hi_off = (stride == 1) ? nir_imm_int(&b, wg * 8 + 4)
                                        : nir_iadd_imm(&b, i_off, stride * 4);
      nir_def *ilo = nir_load_shared(&b, 1, 32, i_lo_off, .base = 0, .align_mul = 4);
      nir_def *ihi = nir_load_shared(&b, 1, 32, i_hi_off, .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, ilo, ihi), i_lo_off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
   }

   if (all_lanes_read_slot0) {
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, nir_iadd(&b, out_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 12))),
                       .align_mul = 4);
   } else {
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      if (read_intermediate) {
         nir_def *mid = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8 + 4),
                                        .base = 0, .align_mul = 4);
         ri = nir_iadd(&b, ri, mid);
      }
      if (dynamic_reader) {
         nir_def *dyn = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, dyn_idx, 2),
                                        .base = 0, .align_mul = 4);
         ri = nir_iadd(&b, ri, dyn);
      }
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }

   if (divergent_guard)
      nir_pop_if(&b, NULL);

   return b;
}

TEST(Agx3cSubgroupReduce, Wg32FullEliminationAndExactFloatButterfly)
{
   nir_builder b = build_tree_reduction(32, false, false, false, false, true);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg32 tree reduce");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 0u);
   EXPECT_EQ(b.shader->info.shared_size, 0u);
   /* 2 float channels * 5 butterfly steps = 10 shuffle_xor, 1 integer reduce. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);

   /* Verify exact fp_math_ctrl was preserved on every fadd. */
   unsigned fadd_exact = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_fadd) {
               EXPECT_EQ(nir_instr_as_alu(instr)->fp_math_ctrl, nir_fp_exact);
               fadd_exact++;
            }
         }
      }
   }
   EXPECT_EQ(fadd_exact, 10u);
   ralloc_free(b.shader);

   /* End-to-end AGX3C compile verification. */
   nir_builder e2e = build_tree_reduction(32, false, false, false, false, false);
   agx_preprocess_nir_m5(e2e.shader);
   struct agx_shader_key key = agx3c_key(false);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
   EXPECT_EQ(part.info.local_size, 0u);
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(e2e.shader);
}

TEST(Agx3cSubgroupReduce, Wg64KeepsCrossSubgroupStepLowersSubgroup0Tail)
{
   nir_builder b = build_tree_reduction(64, false, false, false, false, false);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg64 tree reduce");

   /* Initial stores (2) + stride=32 loads (4) remain; all stride=16..1 shared
    * ops and the 6 subgroup barriers vanish. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 4u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);

   /* End-to-end AGX3C compile verification. */
   nir_builder e2e = build_tree_reduction(64, false, false, false, false, false);
   agx_preprocess_nir_m5(e2e.shader);
   struct agx_shader_key key = agx3c_key(false);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(e2e.shader);
}

TEST(Agx3cSubgroupReduce, Wg16PartialSubgroup)
{
   nir_builder b = build_tree_reduction(16, false, false, false, false, false);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg16 tree reduce");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 8u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, AllLanesReadSlot0PreservesSlot0StoreAndBarrier)
{
   nir_builder b = build_tree_reduction(32, false, false, true, false, false);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "all lanes read slot 0");

   /* Intermediate steps removed; slot-0 stores (2) + trailing barrier (1) +
    * post-reduction reads (2) remain. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, Vec3SlotZeroStoreWithAllLaneReaders)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "vec3-tree-reduce");
   b.shader->info.workgroup_size[0] = 2;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 28;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *byte_offset = nir_imul_imm(&b, tid, 12);
   nir_def *in = nir_load_global(&b, 3, 32, nir_u2u64(&b, byte_offset),
                                 .align_mul = 4);
   nir_store_shared(&b, in, nir_iadd_imm(&b, byte_offset, 4),
                    .write_mask = 0x7, .align_mul = 4);
   emit_shared_barrier(&b);

   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *lo = nir_load_shared(&b, 3, 32, nir_imm_int(&b, 4), .align_mul = 4);
   nir_def *hi = nir_load_shared(&b, 3, 32, nir_imm_int(&b, 16), .align_mul = 4);
   nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 4),
                    .write_mask = 0x7, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   nir_def *result = nir_load_shared(&b, 3, 32, nir_imm_int(&b, 4), .align_mul = 4);
   nir_store_global(&b, result, nir_u2u64(&b, byte_offset), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "vec3 slot zero read by all lanes");
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 1u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeNonDeadIntermediateSlotRefused)
{
   nir_builder b = build_tree_reduction(32, true, false, false, false, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   EXPECT_GT(count_intr(b.shader, nir_intrinsic_load_shared), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeDynamicSharedReaderRefused)
{
   nir_builder b = build_tree_reduction(32, false, true, false, false, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeDivergentEnclosingIfRefused)
{
   nir_builder b = build_tree_reduction(32, false, false, false, true, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeCrossSubgroupOnlyStepRefused)
{
   /* Only a stride=32 step (cross-subgroup) with no intra-subgroup tail must
    * never be lowered to intra-subgroup shuffle. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cross-sg-only");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *off = nir_ishl_imm(&b, tid, 2);
   nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   emit_shared_barrier(&b);
   nir_push_if(&b, nir_ult_imm(&b, tid, 32));
   nir_def *lo = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
   nir_def *hi = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, off, 128), .base = 0, .align_mul = 4);
   nir_store_shared(&b, nir_iadd(&b, lo, hi), off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);
   nir_def *out = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
   nir_store_global(&b, out, nir_load_preamble(&b, 1, 64, .base = 0), .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   ralloc_free(b.shader);
}

static nir_builder
build_single_lane_prologue(unsigned wg, unsigned alu_chain_len, bool leak_mid)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "single-lane-prologue");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *acc = x;
   nir_def *leaked = NULL;
   for (unsigned i = 0; i < alu_chain_len; i++) {
      acc = nir_ffma(&b, acc, y, nir_imm_float(&b, (float)(i + 1) * 0.25f));
      if (i == alu_chain_len / 2)
         leaked = acc;
   }

   nir_def *is0 = nir_ieq_imm(&b, tid, 0);
   nir_def *sel = nir_bcsel(&b, is0, acc, nir_imm_float(&b, 0.0f));
   if (leak_mid)
      sel = nir_fadd(&b, sel, leaked);

   nir_store_global(&b, sel, nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                    .align_mul = 4);
   return b;
}

TEST(Agx3cSubgroupReduce, SinkSingleLanePrologueWg64AndNotWg32)
{
   /* wg=64 with 16 private ALU ops -> sunk into if (tid == 0). */
   nir_builder b64 = build_single_lane_prologue(64, 16, false);
   EXPECT_TRUE(agx_nir_opt_sink_single_lane_select(b64.shader));
   nir_validate_shader(b64.shader, "sink wg64");
   bool found_if = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(b64.shader);
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if)
         found_if = true;
   }
   EXPECT_TRUE(found_if);
   ralloc_free(b64.shader);

   /* wg=32 (single subgroup): must NOT wrap in if. */
   nir_builder b32 = build_single_lane_prologue(32, 16, false);
   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(b32.shader));
   ralloc_free(b32.shader);

   /* Short cone (< threshold): must NOT wrap in if. */
   nir_builder bshort = build_single_lane_prologue(64, 4, false);
   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(bshort.shader));
   ralloc_free(bshort.shader);

   /* Leaked intermediate value reduces private cone below threshold: must NOT sink. */
   nir_builder bleaked = build_single_lane_prologue(64, 16, true);
   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(bleaked.shader));
   ralloc_free(bleaked.shader);
}

TEST(Agx3cSubgroupReduce, Wg16ProdBound32RefusesStride16Step)
{
   /* wg=16 with guarded if (tid < 32) producer and stride=16..1: slots 16..31
    * are not backed by active lanes, so matching prod_bound=32 with stride=16
    * would either shuffle from nonexistent lanes 16..31 or drop slots 16..31
    * via nir_reduce. The pass must refuse prod_bound=32 (keeping the stride=16
    * shared loads of s[tid] and s[tid+16] and pre-fill/producer stores and
    * barriers) and may only lower the valid 16-lane stride=8..1 tail. */
   for (bool is_float : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         is_float ? "wg16-guard32-stride16-f32" : "wg16-guard32-stride16-i32");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 32 * 4;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      /* Pre-fill upper half slots 16..31 from lanes 0..15. */
      nir_def *upper_val = is_float ? nir_imm_float(&b, 1.0f) : nir_imm_int(&b, 1);
      nir_store_shared(&b, upper_val, nir_iadd_imm(&b, off, 64),
                       .base = 0, .write_mask = 0x1, .align_mul = 4);
      emit_shared_barrier(&b);

      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_def *lower_val = is_float ? nir_u2f32(&b, tid) : tid;
      nir_store_shared(&b, lower_val, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);

      for (unsigned stride = 16; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_def *lo_off = (stride == 1) ? nir_imm_int(&b, 0) : off;
         nir_def *hi_off = (stride == 1) ? nir_imm_int(&b, 4)
                                         : nir_iadd_imm(&b, off, stride * 4);
         nir_def *lo = nir_load_shared(&b, 1, 32, lo_off, .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, hi_off, .base = 0, .align_mul = 4);
         nir_def *sum = is_float ? nir_fadd(&b, lo, hi) : nir_iadd(&b, lo, hi);
         nir_store_shared(&b, sum, lo_off, .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg16 guard32 keeps stride16");

      /* Stride=16 loads (s[tid], s[tid+16]), pre-fill + tid<32 stores, and
       * both barriers before stride=16 must all remain intact. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 2u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 2u);

      if (is_float) {
         /* Only 4 butterfly steps (masks 8, 4, 2, 1), never mask 16. */
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 4u);
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_shuffle_xor) {
                     ASSERT_TRUE(nir_src_is_const(intr->src[1]));
                     EXPECT_LT(nir_src_as_uint(intr->src[1]), 16u);
                  }
               }
            }
         }
      } else {
         /* Integer tail reduces the stride=16 sum (load_shared + load_shared),
          * not raw tid, so slots 16..31 are preserved. */
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_reduce) {
                     nir_instr *src_instr = nir_def_instr(intr->src[0].ssa);
                     ASSERT_EQ(src_instr->type, nir_instr_type_alu);
                     EXPECT_EQ(nir_instr_as_alu(src_instr)->op, nir_op_iadd);
                  }
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

static nir_builder
build_uniform_if_wrapped_reduction(bool reader_in_else, bool with_trailing_barrier)
{
   const unsigned wg = 32;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      reader_in_else ? "uniform-if-else-reader" : "uniform-if-merge-reader");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = wg * 12;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *uflag = nir_load_preamble(&b, 1, 32, .base = 8);

   nir_def *v = nir_load_global(&b, 3, 32,
                                nir_iadd(&b, in_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 12))),
                                .align_mul = 4);
   nir_def *vf = nir_vec2(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1));
   nir_def *vi = nir_channel(&b, v, 2);

   /* Initialize slot 0 before the uniform branch so the else/skip path reads
    * a well-defined value. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_store_shared(&b, vf, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x3, .align_mul = 8);
   nir_store_shared(&b, vi, nir_imm_int(&b, wg * 8), .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   nir_push_if(&b, nir_ine_imm(&b, uflag, 0));
   {
      nir_def *f_off = nir_ishl_imm(&b, tid, 3);
      nir_def *i_off = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), wg * 8);
      nir_store_shared(&b, vf, f_off, .base = 0, .write_mask = 0x3, .align_mul = 8);
      nir_store_shared(&b, vi, i_off, .base = 0, .write_mask = 0x1, .align_mul = 4);
      emit_shared_barrier(&b);

      for (unsigned stride = wg / 2; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_def *f_lo_off = (stride == 1) ? nir_imm_int(&b, 0) : f_off;
         nir_def *f_hi_off = (stride == 1) ? nir_imm_int(&b, 8)
                                           : nir_iadd_imm(&b, f_off, stride * 8);
         nir_def *flo = nir_load_shared(&b, 2, 32, f_lo_off, .base = 0, .align_mul = 8);
         nir_def *fhi = nir_load_shared(&b, 2, 32, f_hi_off, .base = 0, .align_mul = 8);
         nir_def *fx = nir_fadd(&b, nir_channel(&b, flo, 0), nir_channel(&b, fhi, 0));
         nir_def *fy = nir_fadd(&b, nir_channel(&b, flo, 1), nir_channel(&b, fhi, 1));
         nir_store_shared(&b, nir_vec2(&b, fx, fy), f_lo_off, .base = 0,
                          .write_mask = 0x3, .align_mul = 8);

         nir_def *i_lo_off = (stride == 1) ? nir_imm_int(&b, wg * 8) : i_off;
         nir_def *i_hi_off = (stride == 1) ? nir_imm_int(&b, wg * 8 + 4)
                                           : nir_iadd_imm(&b, i_off, stride * 4);
         nir_def *ilo = nir_load_shared(&b, 1, 32, i_lo_off, .base = 0, .align_mul = 4);
         nir_def *ihi = nir_load_shared(&b, 1, 32, i_hi_off, .base = 0, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, ilo, ihi), i_lo_off, .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         if (stride > 1 || with_trailing_barrier)
            emit_shared_barrier(&b);
      }
   }
   if (reader_in_else) {
      nir_push_else(&b, NULL);
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   if (!reader_in_else) {
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }

   return b;
}

TEST(Agx3cSubgroupReduce, UniformIfWrappedReductionElseBranchReader)
{
   /* With a trailing barrier: lowers the then-branch reduction via slot-0
    * stores without rewriting the non-dominated else-branch loads to SSA. */
   nir_builder b = build_uniform_if_wrapped_reduction(true, true);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "uniform if else reader");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);

   /* Without a trailing barrier: slot-0 store cannot be safely emitted before
    * a trailing barrier, so the reduction must be refused with valid SSA. */
   nir_builder nb = build_uniform_if_wrapped_reduction(true, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(nb.shader));
   nir_validate_shader(nb.shader, "uniform if else reader no barrier");
   ralloc_free(nb.shader);
}

TEST(Agx3cSubgroupReduce, UniformIfWrappedReductionPostMergeReader)
{
   /* With a trailing barrier: lowers the then-branch reduction and stores
    * slot 0 before the trailing barrier; post-merge tid==0 reader stays a
    * shared load (not rewritten to non-dominating then-branch SSA). */
   nir_builder b = build_uniform_if_wrapped_reduction(false, true);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "uniform if post-merge reader");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);

   /* Without a trailing barrier: must be refused with valid SSA. */
   nir_builder nb = build_uniform_if_wrapped_reduction(false, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(nb.shader));
   nir_validate_shader(nb.shader, "uniform if post-merge reader no barrier");
   ralloc_free(nb.shader);
}

TEST(Agx3cSubgroupReduce, Wg64DisjointSharedNoTrailingBarrierPreservesWgBarrier)
{
   /* wg=64, no trailing barrier after stride=1. Subgroup 1 writes disjoint
    * shared array X before the producer and lane 0 reads X[32] after the final
    * step. Deleting all workgroup step barriers would introduce a race; the
    * pass must keep a workgroup-scope shared barrier (or refuse). */
   const unsigned wg = 64;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-disjoint-shared-no-trailing-bar");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   /* Array A (32 * 4 = 128 bytes at offset 0), disjoint array X (64 * 4 = 256 bytes at offset 256). */
   b.shader->info.shared_size = 512;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_ishl_imm(&b, tid, 2);

   /* Disjoint shared write by all 64 lanes (including subgroup 1) before producer. */
   nir_store_shared(&b, nir_iadd_imm(&b, tid, 100), nir_iadd_imm(&b, off, 256),
                    .base = 0, .write_mask = 0x1, .align_mul = 4);

   /* Subgroup-0 reduction on A[0..31], with WG barriers between steps and NO trailing barrier. */
   nir_push_if(&b, nir_ult_imm(&b, tid, 32));
   nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   for (unsigned stride = 16; stride >= 1; stride >>= 1) {
      nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                    : nir_ult_imm(&b, tid, stride);
      nir_push_if(&b, cond);
      nir_def *lo_off = (stride == 1) ? nir_imm_int(&b, 0) : off;
      nir_def *hi_off = (stride == 1) ? nir_imm_int(&b, 4)
                                      : nir_iadd_imm(&b, off, stride * 4);
      nir_def *lo = nir_load_shared(&b, 1, 32, lo_off, .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(&b, 1, 32, hi_off, .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, lo, hi), lo_off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      if (stride > 1)
         emit_shared_barrier(&b);
   }

   /* Lane 0 reads A[0] and subgroup 1's disjoint X[32] after the final step. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *ra = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
   nir_def *rx = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 256 + 32 * 4),
                                 .base = 0, .align_mul = 4);
   nir_store_global(&b, nir_iadd(&b, ra, rx), out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg64 disjoint shared barrier preservation");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 1u);

   /* Must preserve at least one workgroup-scope shared barrier. */
   unsigned wg_shared_bars = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier &&
                nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP &&
                nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP &&
                (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared))
               wg_shared_bars++;
         }
      }
   }
   EXPECT_EQ(wg_shared_bars, 1u);
   ralloc_free(b.shader);
}

TEST(AGX3SubgroupShuffleXor, FoldsConstantXorShuffle32And16OnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shuffle-xor-fold");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *val32 = nir_load_global(&b, 1, 32, out_addr, .align_mul = 4);
   nir_def *val16 = nir_u2u16(&b, val32);
   nir_def *peer32 =
      nir_shuffle(&b, val32, nir_ixor(&b, lane, nir_imm_int(&b, 16)));
   nir_def *peer16 =
      nir_shuffle(&b, val16, nir_ixor(&b, lane, nir_imm_int(&b, 8)));
   nir_def *sum = nir_iadd(&b, peer32, nir_u2u32(&b, peer16));
   nir_store_global(&b, sum, out_addr, .align_mul = 4);

   nir_shader *lowered = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_lower_subgroups_g17p(lowered));
   NIR_PASS(_, lowered, nir_opt_dce);
   nir_validate_shader(lowered, "agx3b shuffle xor fold");
   EXPECT_EQ(count_intr(lowered, nir_intrinsic_shuffle_xor), 2u);
   EXPECT_EQ(count_intr(lowered, nir_intrinsic_read_invocation), 0u);
   ralloc_free(lowered);

   /* Verify full end-to-end compile and binary packing across AGX3B, AGX3C,
    * and G18G targets. */
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };
   for (unsigned t = 0; t < ARRAY_SIZE(targets); ++t) {
      nir_shader *s = nir_shader_clone(NULL, b.shader);
      struct agx_shader_key key = {};
      key.dev.encoding = targets[t].enc;
      key.dev.chip = targets[t].chip;
      key.dev.emit_agx3d = targets[t].emit_agx3d;
      key.reserved_preamble = 24;
      struct agx_shader_part out = {};
      EXPECT_TRUE(agx_compile_shader_nir(s, &key, &out));
      EXPECT_NE(out.binary, nullptr);
      free(out.binary);
      ralloc_free(s);
   }

   ralloc_free(b.shader);
}

/* Once the pass drops `count & 31`, copy propagation hands the shift the half
 * the count was widened from. Every target has to encode the result. */
TEST(AGX3SubgroupShuffleXor, ShiftsByStrippedHalfCountsCompile)
{
   for (unsigned chip = 0; chip < AGX_CHIP_UNKNOWN; ++chip) {
      for (nir_op op : {nir_op_ushr, nir_op_ishl, nir_op_ishr}) {
         for (bool sysval : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "half-shift-count");
            b.shader->info.internal = false;
            b.shader->info.io_lowered = true;
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;

            nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
            nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
            nir_def *count =
               sysval ? nir_load_local_invocation_index(&b)
                      : nir_u2u32(&b, nir_iand_imm(
                           &b, nir_load_global(&b, 1, 16, addr, .align_mul = 4),
                           15));
            nir_def *res = nir_build_alu2(&b, op, val, count);
            nir_store_global(&b, res, addr, .align_mul = 4);

            struct agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, (enum agx_chip)chip);
            key.reserved_preamble = 24;
            struct agx_shader_part out = {};
            EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out))
               << agx_chip_infos[chip].name << " " << nir_op_infos[op].name
               << (sysval ? " local index" : " ushort");
            EXPECT_NE(out.binary, nullptr);

            free(out.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(AGX3SubgroupShuffleXor, StripsRedundantLateShiftMask)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late-shift-mask");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   /* Shift count = (lane & 7) << 2 is provably in [0, 28] <= 31. */
   nir_def *sh = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 7), 2);
   nir_def *res = nir_ushr(&b, val, sh);
   nir_store_global(&b, res, addr, .align_mul = 4);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G16G;
   key.reserved_preamble = 24;
   struct agx_shader_part out = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
   EXPECT_NE(out.binary, nullptr);

   /* Late algebraic lowering adds iand(sh, 31), which redundant shift mask
    * elimination removes because upper_bound((lane & 7) << 2) == 28 <= 31. */
   unsigned iand_31 = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iand)
               continue;
            for (unsigned c = 0; c < 2; ++c) {
               nir_scalar s = nir_scalar_resolved(alu->src[c].src.ssa,
                                                  alu->src[c].swizzle[0]);
               if (nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 31)
                  iand_31++;
            }
         }
      }
   }
   EXPECT_EQ(iand_31, 0u);

   free(out.binary);
   ralloc_free(b.shader);
}

/* Every implementation numbers its SSA defs from zero and the range cache is
 * keyed by index, so a bound proven in the main shader must not answer for the
 * def with the same index in the preamble. AGX shifts by 32 and up give zero,
 * so dropping the mask of an unbounded shift count changes the result. */
TEST(AGX3SubgroupShuffleXor, ShiftMaskRangesStayInTheirImpl)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late-shift-mask-two-impls");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *bounded = nir_load_local_invocation_index(&b);
   nir_intrinsic_instr *main = nir_store_global(
      &b, nir_iand_imm(&b, bounded, 31), nir_imm_int64(&b, 0), .align_mul = 4);

   nir_builder p =
      nir_builder_at(nir_after_impl(nir_shader_get_preamble(b.shader)));
   nir_def *unbounded = agx_test_load_preamble(&p, 1, 32, 0);
   nir_intrinsic_instr *preamble =
      agx_test_store_preamble(&p, nir_iand_imm(&p, unbounded, 31), 2);
   ASSERT_EQ(bounded->index, unbounded->index);

   EXPECT_TRUE(agx_nir_opt_redundant_shift_masks(b.shader));
   nir_validate_shader(b.shader, "late-shift-mask-two-impls result");

   /* The main shader's mask is redundant, the preamble's is not. */
   EXPECT_EQ(nir_scalar_chase_movs(nir_get_scalar(main->src[0].ssa, 0)).def,
             bounded);
   nir_scalar count =
      nir_scalar_chase_movs(nir_get_scalar(preamble->src[0].ssa, 0));
   EXPECT_NE(count.def, unbounded);
   ASSERT_TRUE(nir_scalar_is_alu(count));
   EXPECT_EQ(nir_scalar_alu_op(count), nir_op_iand);
   ralloc_free(b.shader);
}

/* llama.cpp's conv2d with a 2x1 kernel: a shuffled value becomes constant only
 * after the last nir_opt_uniform_subgroup(), so a shuffle of a constant reaches
 * instruction selection. Use a 64-bit shift-mask lowered by nir_lower_int64
 * after nir_opt_uniform_subgroup() so nir_opt_uub() does not fold it early. */
TEST(AGX3SubgroupShuffle, LateConstantDataCompiles)
{
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };
   for (unsigned t = 0; t < ARRAY_SIZE(targets); ++t) {
      SCOPED_TRACE(t);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "late-constant-shuffle");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *x = nir_load_subgroup_invocation(&b);
      nir_def *lane = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *shifted = nir_u2u32(
         &b, nir_ushr_imm(&b, nir_iand_imm(&b, nir_u2u64(&b, x), 1), 1));
      nir_def *sum = nir_iadd(&b, nir_shuffle(&b, shifted, lane), x);
      nir_store_global(
         &b, sum, nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, x, 2))),
         .align_mul = 4);

      agx_preprocess_nir_native(b.shader, targets[t].chip);
      struct agx_shader_key key = {};
      key.dev.encoding = targets[t].enc;
      key.dev.chip = targets[t].chip;
      key.dev.emit_agx3d = targets[t].emit_agx3d;
      key.reserved_preamble = 24;
      struct agx_shader_part out = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
      EXPECT_NE(out.binary, nullptr);

      unsigned constant_shuffles = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               constant_shuffles +=
                  intr->intrinsic == nir_intrinsic_read_invocation &&
                  nir_src_is_const(intr->src[0]);
            }
         }
      }
      EXPECT_EQ(constant_shuffles, 4u);

      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* nir_opt_uub() strips load_subgroup_invocation from
 * ((uniform_base & ~31) + load_subgroup_invocation) >> 5, making the derived
 * shared address subgroup-uniform so nir_opt_uniform_atomics() elects a single
 * lane for shared_atomic(xchg) and the subsequent shared load is convergent. */
TEST(AGX3SubgroupShuffle, UubUniformSharedAtomicXchg)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "uub-uniform-shared-xchg");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 8;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.min_subgroup_size = 32;

   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_iand_imm(&b, nir_read_first_invocation(&b, lid), ~31u);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *flat = nir_iadd(&b, base, lane);
   nir_def *half = nir_ushr_imm(&b, flat, 5);
   nir_def *bal = nir_ballot(&b, 1, 32, nir_ine_imm(&b, nir_iand_imm(&b, flat, 3), 0));
   nir_def *slot_off = nir_ishl_imm(&b, half, 2);
   nir_shared_atomic(&b, 32, slot_off, bal, .atomic_op = nir_atomic_op_xchg);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *pair_off = nir_ishl_imm(&b, nir_iand_imm(&b, half, ~1u), 2);
   nir_def *pair = nir_load_shared(&b, 2, 32, pair_off, .align_mul = 8);
   nir_def *res = nir_ior(&b, nir_channel(&b, pair, 0), nir_channel(&b, pair, 1));
   nir_store_global(
      &b, res, nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, flat, 2))),
      .align_mul = 4);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   struct agx_shader_key key = agx3b_key(AGX_CHIP_G17P);
   key.reserved_preamble = 24;
   struct agx_shader_part out = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
   EXPECT_NE(out.binary, nullptr);

   bool saw_guarded_atomic = false;
   bool saw_convergent_load = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_shared_atomic) {
               /* Must be wrapped inside an `if` (nir_elect) by nir_opt_uniform_atomics. */
               for (nir_cf_node *cf = block->cf_node.parent; cf; cf = cf->parent) {
                  if (cf->type == nir_cf_node_if)
                     saw_guarded_atomic = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_load_shared) {
               if (!intr->def.divergent)
                  saw_convergent_load = true;
            }
         }
      }
   }
   EXPECT_TRUE(saw_guarded_atomic);
   EXPECT_TRUE(saw_convergent_load);

   free(out.binary);
   ralloc_free(b.shader);
}

struct agx3b_decoded_counts {
   unsigned instrs;
   unsigned srediadd;
   unsigned simdbfly;
   unsigned cndst;
};

static agx3b_decoded_counts
decode_agx3b_main(const struct agx_shader_part *part)
{
   agx3b_decoded_counts c = {};
   const uint8_t *code =
      (const uint8_t *)part->binary + part->info.main_offset;
   size_t size = part->info.main_size;
   size_t off = 0;

   while (off < size) {
      const char *display = NULL;
      signed len = agx3b_instr_length(code + off, size - off, &display);
      EXPECT_GT(len, 0);
      if (len <= 0)
         break;
      if (display_is(display, "sRediadd"))
         c.srediadd++;
      else if (display_is(display, "simdbfly"))
         c.simdbfly++;
      else if (display_is(display, "cndst"))
         c.cndst++;
      off += (size_t)len;
      c.instrs++;
   }

   EXPECT_EQ(off, size);
   return c;
}

TEST(Agx3cSubgroupReduce, Agx3bWg32EndToEnd)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
      nir_builder e2e =
         build_tree_reduction(32, false, false, false, false, false);
      agx_preprocess_nir_native(e2e.shader, chip);
      struct agx_shader_key key = agx3b_key(chip);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.local_size, 0u);
      EXPECT_GT(part.info.main_size, 0u);

      agx3b_decoded_counts c = decode_agx3b_main(&part);
      EXPECT_GT(c.instrs, 0u);
      EXPECT_EQ(c.srediadd, 1u);
      EXPECT_EQ(c.simdbfly, 10u);

      free(part.binary);
      ralloc_free(e2e.shader);
   }
}

TEST(Agx3cSubgroupReduce, Agx3bWg64AndSingleLaneSinkEndToEnd)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
      /* wg=64 tree reduction keeps cross-subgroup step and lowers subgroup-0
       * tail to native AGX3B sRediadd + simdbfly. */
      nir_builder e2e =
         build_tree_reduction(64, false, false, false, false, false);
      agx_preprocess_nir_native(e2e.shader, chip);
      struct agx_shader_key key = agx3b_key(chip);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.main_size, 0u);

      agx3b_decoded_counts c = decode_agx3b_main(&part);
      EXPECT_GT(c.instrs, 0u);
      EXPECT_EQ(c.srediadd, 1u);
      EXPECT_EQ(c.simdbfly, 10u);

      free(part.binary);
      ralloc_free(e2e.shader);

      /* wg=64 single-lane select prologue sinks into if (tid == 0) (cndst). */
      nir_builder sink64 = build_single_lane_prologue(64, 16, false);
      agx_preprocess_nir_native(sink64.shader, chip);
      struct agx_shader_key skey = agx3b_key(chip);
      skey.no_preamble = true;
      struct agx_shader_part spart64 = {};
      ASSERT_TRUE(agx_compile_shader_nir(sink64.shader, &skey, &spart64));
      ASSERT_NE(spart64.binary, nullptr);
      EXPECT_GT(spart64.info.main_size, 0u);

      agx3b_decoded_counts c64 = decode_agx3b_main(&spart64);
      EXPECT_GT(c64.instrs, 0u);
      EXPECT_GT(c64.cndst, 0u);

      free(spart64.binary);
      ralloc_free(sink64.shader);

      /* wg=32 single-subgroup prologue stays branchless (no cndst). */
      nir_builder sink32 = build_single_lane_prologue(32, 16, false);
      agx_preprocess_nir_native(sink32.shader, chip);
      struct agx_shader_key skey32 = agx3b_key(chip);
      skey32.no_preamble = true;
      struct agx_shader_part spart32 = {};
      ASSERT_TRUE(agx_compile_shader_nir(sink32.shader, &skey32, &spart32));
      ASSERT_NE(spart32.binary, nullptr);
      EXPECT_GT(spart32.info.main_size, 0u);

      agx3b_decoded_counts c32 = decode_agx3b_main(&spart32);
      EXPECT_GT(c32.instrs, 0u);
      EXPECT_EQ(c32.cndst, 0u);

      free(spart32.binary);
      ralloc_free(sink32.shader);
   }
}

TEST(Agx3cSubgroupReduce, SpeculatableSharedAccessMatchesAndVolatileRejected)
{
   /* Real Vulkan compute shaders arrive with ACCESS_CAN_SPECULATE (set by
    * set_speculate()) and optionally ACCESS_CAN_REORDER on load/store_shared.
    * Verify those benign flags still match while VOLATILE/COHERENT reject. */
   auto tag_shared_access = [](nir_shader *s, enum gl_access_qualifier flags) {
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_shared ||
                   intr->intrinsic == nir_intrinsic_store_shared)
                  nir_intrinsic_set_access(intr, flags);
            }
         }
      }
   };

   nir_builder b_ok = build_tree_reduction(32, false, false, false, false, false);
   tag_shared_access(
      b_ok.shader,
      (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER));
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b_ok.shader));
   NIR_PASS(_, b_ok.shader, nir_opt_dce);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_load_shared), 0u);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_store_shared), 0u);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_reduce), 1u);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_shuffle_xor), 10u);
   ralloc_free(b_ok.shader);

   for (enum gl_access_qualifier bad : {ACCESS_VOLATILE, ACCESS_COHERENT}) {
      nir_builder b_bad =
         build_tree_reduction(32, false, false, false, false, false);
      tag_shared_access(b_bad.shader, bad);
      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b_bad.shader));
      ralloc_free(b_bad.shader);
   }
}

static void
emit_subgroup0_tree_steps(nir_builder *b, nir_def *tid, nir_def *off,
                          bool with_trailing_barrier)
{
   for (unsigned stride = 16; stride >= 1; stride >>= 1) {
      nir_def *cond = (stride == 1) ? nir_ieq_imm(b, tid, 0)
                                    : nir_ult_imm(b, tid, stride);
      nir_push_if(b, cond);
      nir_def *lo_off = (stride == 1) ? nir_imm_int(b, 0) : off;
      nir_def *hi_off = (stride == 1) ? nir_imm_int(b, 4)
                                      : nir_iadd_imm(b, off, stride * 4);
      nir_def *lo = nir_load_shared(b, 1, 32, lo_off, .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(b, 1, 32, hi_off, .base = 0, .align_mul = 4);
      nir_store_shared(b, nir_iadd(b, lo, hi), lo_off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(b, NULL);
      if (stride > 1 || with_trailing_barrier)
         emit_shared_barrier(b);
   }
}

static nir_def *
emit_txf_2d(nir_builder *b, nir_def *coord)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return nir_channel(b, &tex->def, 0);
}

static bool
shader_contains_instr(const nir_shader *nir, const nir_instr *target)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr == target)
               return true;
         }
      }
   }
   return false;
}

TEST(Agx3cSubgroupReduce, Wg64TrailingBarrierAfterNonSharedOpInMergeBlockKept)
{
   /* A barrier in after_last_blk that follows a non-shared memory read/write
    * (including a sampled txf fetch) or another barrier is not the reduction's
    * trailing barrier and must not be deleted when the reduction lowers. */
   for (int mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-merge-block-bar");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
      emit_subgroup0_tree_steps(&b, tid, off, false);

      nir_def *extra = tid;
      if (mode == 0) {
         /* Global store -> WG barrier -> global load in after_last_blk. */
         nir_store_global(&b, tid, nir_iadd(&b, out_addr, nir_u2u64(&b, off)),
                          .align_mul = 4);
         emit_shared_barrier(&b);
         nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, tid, nir_imm_int(&b, 32)), 2);
         extra = nir_load_global(
            &b, 1, 32, nir_iadd(&b, out_addr, nir_u2u64(&b, peer)),
            .align_mul = 4);
      } else if (mode == 1) {
         /* Storage image load -> WG barrier -> storage image store (WAR). */
         nir_def *handle = nir_imm_int(&b, 0);
         nir_def *peer_coord =
            nir_vec4(&b, nir_imm_int(&b, 0), nir_ixor(&b, tid, nir_imm_int(&b, 32)),
                     nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_def *self_coord =
            nir_vec4(&b, nir_imm_int(&b, 0), tid, nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0));
         extra = nir_channel(
            &b,
            nir_bindless_image_load(&b, 4, 32, handle, peer_coord,
                                    nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                    .image_dim = GLSL_SAMPLER_DIM_2D,
                                    .format = PIPE_FORMAT_R32_UINT,
                                    .dest_type = nir_type_uint32),
            0);
         emit_shared_barrier(&b);
         nir_bindless_image_store(&b, handle, self_coord, nir_imm_int(&b, 0),
                                  nir_vec4(&b, tid, tid, tid, tid),
                                  nir_imm_int(&b, 0),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .format = PIPE_FORMAT_R32_UINT,
                                  .src_type = nir_type_uint32);
      } else if (mode == 2) {
         /* Memory-only barrier before WG barrier in after_last_blk. */
         nir_barrier(&b, .execution_scope = SCOPE_NONE,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);
         emit_shared_barrier(&b);
      } else {
         /* Sampled txf fetch -> WG barrier -> aliasing storage image write. */
         nir_def *peer_coord2 =
            nir_vec2(&b, nir_imm_int(&b, 0), nir_ixor(&b, tid, nir_imm_int(&b, 32)));
         nir_def *self_coord =
            nir_vec4(&b, nir_imm_int(&b, 0), tid, nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0));
         extra = emit_txf_2d(&b, peer_coord2);
         emit_shared_barrier(&b);
         nir_bindless_image_store(&b, nir_imm_int(&b, 0), self_coord,
                                  nir_imm_int(&b, 0),
                                  nir_vec4(&b, tid, tid, tid, tid),
                                  nir_imm_int(&b, 0),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .format = PIPE_FORMAT_R32_UINT,
                                  .src_type = nir_type_uint32);
      }

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, res, extra), out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader)) << "mode=" << mode;
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg64 merge block barrier kept");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u)
         << "mode=" << mode;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier),
                mode == 2 ? 2u : 1u)
         << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, Wg64ReleaseAcquireFencesAroundReductionPreserveRendezvous)
{
   /* global store -> kept WG barrier -> global release fence -> subgroup-0
    * reduction with WG barriers -> global acquire fence -> peer load.
    * The earlier kept WG barrier runs BEFORE the release fence, so a WG
    * rendezvous must survive between the release and acquire fences. */
   for (bool single_step : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-rel-acq-reduction");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_store_global(&b, tid, nir_iadd(&b, addr, nir_u2u64(&b, off)),
                       .align_mul = 4);
      emit_shared_barrier(&b);
      nir_intrinsic_instr *rel = nir_barrier(
         &b, .execution_scope = SCOPE_NONE,
         .memory_scope = SCOPE_WORKGROUP,
         .memory_semantics = NIR_MEMORY_RELEASE,
         .memory_modes = nir_var_mem_ssbo);

      nir_push_if(&b, nir_ult_imm(&b, tid, single_step ? 2 : 32));
      nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
      if (single_step) {
         nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
         nir_def *lo = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4),
                                       .base = 0, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 0),
                          .base = 0, .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      } else {
         emit_subgroup0_tree_steps(&b, tid, off, true);
      }

      nir_intrinsic_instr *acq = nir_barrier(
         &b, .execution_scope = SCOPE_NONE,
         .memory_scope = SCOPE_WORKGROUP,
         .memory_semantics = NIR_MEMORY_ACQUIRE,
         .memory_modes = nir_var_mem_ssbo);
      nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, tid, nir_imm_int(&b, 32)), 2);
      nir_def *loaded = nir_load_global(
         &b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, peer)), .align_mul = 4);
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, res, loaded), addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      bool changed = agx_nir_opt_shared_tree_reduce(b.shader);
      nir_validate_shader(b.shader, "wg64 release acquire fences");
      if (single_step)
         EXPECT_FALSE(changed);

      /* Verify at least one SCOPE_WORKGROUP barrier survives strictly between
       * rel and acq. */
      bool seen_rel = false, seen_wg_between = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr == &rel->instr)
                  seen_rel = true;
               else if (instr == &acq->instr)
                  seen_rel = false;
               else if (seen_rel && instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_barrier &&
                      nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP)
                     seen_wg_between = true;
               }
            }
         }
      }
      EXPECT_TRUE(seen_wg_between) << "single_step=" << single_step;
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, Wg64LeadingBarrierFollowedByNonWgBarrierPreserved)
{
   /* remove_dead_leading_shared_barrier() must keep scanning past a memory-only
    * (SCOPE_NONE) or subgroup-only (SCOPE_SUBGROUP) barrier in the same block,
    * and must not drop first_bar when an intervening non-shared memory fence
    * precedes a same-block SCOPE_WORKGROUP barrier.
    *
    * Here only a read (pre_reads=true, pre_writes=false) precedes first_bar and
    * the only non-shared write is in block 0 after the inner barrier, so the
    * generated nir_reduce in a later block (a read) cannot mask a missed write. */
   for (int mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-leading-nonwg-bar");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);
      nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, tid, nir_imm_int(&b, 32)), 2);

      /* Read (mode 3 uses sampled txf; modes 0..2 use global load) before first_bar. */
      nir_def *loaded = (mode == 3)
         ? emit_txf_2d(&b, nir_vec2(&b, nir_imm_int(&b, 0),
                                    nir_ixor(&b, tid, nir_imm_int(&b, 32))))
         : nir_load_global(&b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, peer)),
                           .align_mul = 4);

      nir_intrinsic_instr *first_bar =
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      nir_intrinsic_instr *second_bar = NULL;

      if (mode == 0) {
         nir_barrier(&b, .execution_scope = SCOPE_NONE,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);
      } else if (mode == 1) {
         nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                     .memory_scope = SCOPE_SUBGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      } else if (mode == 2) {
         /* Immediately adjacent same-block SCOPE_WORKGROUP barrier subsumes first_bar. */
         second_bar = nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                                  .memory_scope = SCOPE_WORKGROUP,
                                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                                  .memory_modes = nir_var_mem_shared);
      } else {
         /* Intervening non-shared acquire fence before second WG barrier:
          * first_bar sits before the fence and must survive. */
         nir_barrier(&b, .execution_scope = SCOPE_NONE,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQUIRE,
                     .memory_modes = nir_var_image);
         second_bar = nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                                  .memory_scope = SCOPE_WORKGROUP,
                                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                                  .memory_modes = nir_var_mem_shared);
      }

      /* The shader's ONLY non-shared write is right here in block 0. */
      nir_store_global(&b, loaded, nir_iadd(&b, addr, nir_u2u64(&b, off)),
                       .align_mul = 4);

      /* Subgroup-0 reduction with no post-reduction global write. */
      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_store_shared(&b, loaded, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
      emit_subgroup0_tree_steps(&b, tid, off, true);

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_shared(&b, res, nir_imm_int(&b, 0), .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader)) << "mode=" << mode;
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg64 leading non-wg barrier");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u)
         << "mode=" << mode;

      if (mode == 2) {
         EXPECT_FALSE(shader_contains_instr(b.shader, &first_bar->instr));
         EXPECT_TRUE(shader_contains_instr(b.shader, &second_bar->instr));
      } else {
         EXPECT_TRUE(shader_contains_instr(b.shader, &first_bar->instr))
            << "mode=" << mode;
      }
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, TreeReduceSizedVectorConditionDoesNotAbort)
{
   /* A 2-input vector-reduction comparison like ball_iequal2 has num_inputs==2
    * and input_sizes=={2,2}, which aborts nir_scalar_chase_alu_src() unless
    * cond_exact_tid_lt() rejects non-scalar ops first. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tree-reduce-ball-iequal2");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *v = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *cond = nir_ball_iequal2(
      &b, nir_vec2(&b, tid, v), nir_vec2(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1)));
   nir_push_if(&b, cond);
   nir_store_shared(&b, v, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1,
                    .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   nir_validate_shader(b.shader, "tree-reduce ball_iequal2");
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, SinkSelectSizedVectorConditionDoesNotAbort)
{
   /* Same bug in cond_exact_tid_eq() via agx_nir_opt_sink_single_lane_select(). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-select-ball-iequal2");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *cond = nir_ball_iequal2(
      &b, nir_vec2(&b, tid, x), nir_vec2(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1)));
   nir_def *acc = x;
   for (unsigned k = 0; k < 14; ++k)
      acc = nir_iadd_imm(&b, nir_imul(&b, acc, x), k + 1);
   nir_def *sel = nir_bcsel(&b, cond, acc, nir_imm_int(&b, 0));
   nir_store_global(&b, sel, addr, .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(b.shader));
   nir_validate_shader(b.shader, "sink-select ball_iequal2");
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, StepIfEscapingDefAndMergePhiRefused)
{
   /* Mode 0: an ALU value computed inside the final step `if (tid == 0)`
    * escapes into a merge-block phi.
    * Mode 1: the final step `if (tid == 0)` carries a merge-block phi selecting
    * between pre-existing constants (`did_reduce = true : false`).
    * Deleting the step `if` would silently collapse the phi to the else arm. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "step-if-escaping-phi");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *in_val = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *c_one = nir_imm_int(&b, 1);
      nir_def *c_zero = nir_imm_int(&b, 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_store_shared(&b, nir_iadd(&b, in_val, tid), off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      emit_shared_barrier(&b);

      for (unsigned stride = 16; stride >= 2; stride >>= 1) {
         nir_push_if(&b, nir_ult_imm(&b, tid, stride));
         nir_def *lo = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, off, stride * 4),
                                       .base = 0, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, lo, hi), off, .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      /* Final stride == 1 step with an escaping side value / merge phi. */
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *lo = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4),
                                    .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0x1, .align_mul = 4);
      nir_def *then_val = (mode == 0) ? nir_iadd_imm(&b, in_val, 7) : c_one;
      nir_pop_if(&b, NULL);
      nir_def *escaped = nir_if_phi(&b, then_val, c_zero);
      emit_shared_barrier(&b);

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, res, escaped), out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "step-if escaping phi");
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, JumpTerminatedProdBlockRefused)
{
   /* If `if (tid < 2)` ends in a jump (halt), `then_blk` is not a
    * predecessor of `merge_blk`; building an export phi from `then_blk`
    * produces invalid NIR and aborts nir_validate_shader(). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "jump-terminated-prod-if");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *in_val = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_ishl_imm(&b, tid, 2);

   nir_push_if(&b, nir_ult_imm(&b, tid, 2));
   nir_store_shared(&b, nir_iadd(&b, in_val, tid), off, .base = 0,
                    .write_mask = 0x1, .align_mul = 4);
   nir_jump(&b, nir_jump_halt);
   nir_pop_if(&b, NULL);

   emit_shared_barrier(&b);
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *lo = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                 .base = 0, .align_mul = 4);
   nir_def *hi = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4),
                                 .base = 0, .align_mul = 4);
   nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                  .base = 0, .align_mul = 4);
   nir_store_global(&b, res, out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   nir_validate_shader(b.shader, "jump-terminated prod if");
   ralloc_free(b.shader);
}

} /* namespace */
