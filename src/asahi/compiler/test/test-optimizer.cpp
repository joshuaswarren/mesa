/*
 * Copyright 2021 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx3_pack.h"
#include "agx3_select_core.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <vector>
#include "util/u_debug.h"
#include <gtest/gtest.h>

static void
agx_optimize_and_dce(agx_context *ctx)
{
   agx_optimizer_backward(ctx);
   agx_optimizer_forward(ctx);
   agx_dce(ctx, true);
}

#define CASE(instr, expected, size, returns)                                   \
   INSTRUCTION_CASE(                                                           \
      {                                                                        \
         UNUSED agx_index out = agx_temp(b->shader, AGX_SIZE_##size);          \
         instr;                                                                \
         if (returns)                                                          \
            agx_unit_test(b, out);                                             \
      },                                                                       \
      {                                                                        \
         UNUSED agx_index out = agx_temp(b->shader, AGX_SIZE_##size);          \
         expected;                                                             \
         if (returns)                                                          \
            agx_unit_test(b, out);                                             \
      },                                                                       \
      agx_optimize_and_dce)

#define NEGCASE(instr, size) CASE(instr, instr, size, true)

#define CASE16(instr, expected) CASE(instr, expected, 16, true)
#define CASE32(instr, expected) CASE(instr, expected, 32, true)
#define CASE64(instr, expected) CASE(instr, expected, 64, true)

#define CASE_NO_RETURN(instr, expected)                                        \
   CASE(instr, expected, 32 /* irrelevant */, false)

#define NEGCASE16(instr) NEGCASE(instr, 16)
#define NEGCASE32(instr) NEGCASE(instr, 32)

static inline agx_index
agx_fmov(agx_builder *b, agx_index s0)
{
   agx_index tmp = agx_temp(b->shader, s0.size);
   agx_fmov_to(b, tmp, s0);
   return tmp;
}

class Optimizer : public testing::Test {
 protected:
   Optimizer()
   {
      mem_ctx = ralloc_context(NULL);

      dx = agx_register(0, AGX_SIZE_64);
      dz = agx_register(4, AGX_SIZE_64);

      wx = agx_register(0, AGX_SIZE_32);
      wy = agx_register(2, AGX_SIZE_32);
      wz = agx_register(4, AGX_SIZE_32);

      hx = agx_register(0, AGX_SIZE_16);
      hy = agx_register(1, AGX_SIZE_16);
      hz = agx_register(2, AGX_SIZE_16);
   }

   ~Optimizer()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;

   agx_index dx, dz, wx, wy, wz, hx, hy, hz;
};

TEST_F(Optimizer, FloatCopyprop)
{
   CASE32(agx_fadd_to(b, out, agx_abs(agx_fmov(b, wx)), wy),
          agx_fadd_to(b, out, agx_abs(wx), wy));

   CASE32(agx_fadd_to(b, out, agx_neg(agx_fmov(b, wx)), wy),
          agx_fadd_to(b, out, agx_neg(wx), wy));
}

TEST_F(Optimizer, FloatConversion)
{
   CASE32(
      {
         agx_index cvt = agx_temp(b->shader, AGX_SIZE_32);
         agx_fmov_to(b, cvt, hx);
         agx_fadd_to(b, out, cvt, wy);
      },
      { agx_fadd_to(b, out, hx, wy); });

   CASE16(
      {
         agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
         agx_fadd_to(b, sum, wx, wy);
         agx_fmov_to(b, out, sum);
      },
      { agx_fadd_to(b, out, wx, wy); });
}

TEST_F(Optimizer, G17PPreservesHalfNotAfterBitwise)
{
   for (unsigned table : {AGX3_SEL_TT_AND, AGX3_SEL_TT_OR, AGX3_SEL_TT_XOR}) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      for (agx_builder *b : {actual, expected}) {
         b->shader->key = &key;
         agx_index value = agx_bitop(b, hx, hy, table);
         agx_index inverted = agx_not(b, value);
         agx_unit_test(b, inverted);
      }
      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

/* AGX3 FMA has no form with two immediate multiplicands: the first constant
 * folds as the minifloat multiplier, the second stays in its register. */
TEST_F(Optimizer, AGX3FmaInlinesOneConstantMultiplicand)
{
   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = encoding;
      actual->shader->key = &key;
      expected->shader->key = &key;

      agx_index one = agx_mov_imm(actual, 16, 0x3c00);
      agx_index two = agx_mov_imm(actual, 16, 0x4000);
      agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
      agx_ffma_to(actual, out, one, two, wx);
      agx_unit_test(actual, out);

      agx_temp(expected->shader, AGX_SIZE_16); /* the dead mov of 1.0 */
      two = agx_mov_imm(expected, 16, 0x4000);
      out = agx_temp(expected->shader, AGX_SIZE_32);
      agx_ffma_to(expected, out, agx_immediate_f(1.0f), two, wx);
      agx_unit_test(expected, out);

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

/* The data of an AGX3 shuffle is a register. Its lane or delta folds. */
TEST_F(Optimizer, AGX3ShuffleKeepsConstantDataInARegister)
{
   const enum agx_opcode ops[] = {
      AGX_OPCODE_SHUFFLE,         AGX_OPCODE_SHUFFLE_XOR,
      AGX_OPCODE_SHUFFLE_UP,      AGX_OPCODE_SHUFFLE_DOWN,
      AGX_OPCODE_QUAD_SHUFFLE,    AGX_OPCODE_QUAD_SHUFFLE_XOR,
      AGX_OPCODE_QUAD_SHUFFLE_UP, AGX_OPCODE_QUAD_SHUFFLE_DOWN,
   };

   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3B,
         AGX_ISA_ENCODING_AGX3C}) {
      for (bool agx3d : {false, true}) {
         if (agx3d && encoding != AGX_ISA_ENCODING_AGX3C)
            continue;

         for (enum agx_opcode op : ops) {
            for (unsigned size : {16, 32}) {
               SCOPED_TRACE(testing::Message()
                            << "encoding " << encoding << " agx3d " << agx3d
                            << " op " << op << " size " << size);
               agx_builder *actual = agx_test_builder(mem_ctx);
               agx_builder *expected = agx_test_builder(mem_ctx);
               struct agx_shader_key key = {};
               key.dev.encoding = encoding;
               key.dev.emit_agx3d = agx3d;
               actual->shader->key = &key;
               expected->shader->key = &key;

               for (agx_builder *b : {actual, expected}) {
                  const enum agx_size agx_size =
                     size == 16 ? AGX_SIZE_16 : AGX_SIZE_32;
                  agx_index data = agx_mov_imm(b, size, 7);
                  agx_index lane = agx_mov_imm(b, 32, 2);
                  agx_index out = agx_temp(b->shader, agx_size);
                  agx_instr *I = agx_shuffle_to(b, out, data, lane);
                  I->op = op;

                  if (b == expected) {
                     I->src[1] = agx_immediate(2);
                     if (encoding == AGX_ISA_ENCODING_AGX2)
                        I->src[0] = agx_immediate(7);
                  }
                  agx_unit_test(b, out);
               }

               agx_optimize_and_dce(actual->shader);
               agx_dce(expected->shader, true);
               ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
            }
         }
      }
   }
}

TEST_F(Optimizer, G17PPreservesNarrowingAfterAdd)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index sum = agx_temp(actual->shader, AGX_SIZE_32);
   agx_fadd_to(actual, sum, wx, wy);
   agx_index narrowed = agx_temp(actual->shader, AGX_SIZE_16);
   agx_fmov_to(actual, narrowed, sum);
   agx_unit_test(actual, narrowed);

   sum = agx_temp(expected->shader, AGX_SIZE_32);
   agx_fadd_to(expected, sum, wx, wy);
   narrowed = agx_temp(expected->shader, AGX_SIZE_16);
   agx_fmov_to(expected, narrowed, sum);
   agx_unit_test(expected, narrowed);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, G17PPreservesZeroExtensionsBeforeExtract)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (agx_builder *b : {actual, expected}) {
      b->shader->key = &key;
      agx_index lo = agx_temp(b->shader, AGX_SIZE_32);
      agx_index hi = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, lo, hx);
      agx_mov_to(b, hi, hy);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_extr_to(b, out, lo, hi, agx_immediate(4), 0);
      agx_unit_test(b, out);
   }
   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, AGX3PreservesImmediateValueOperandsBeforeExtract)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = enc;
      for (agx_builder *b : {actual, expected}) {
         b->shader->key = &key;
         agx_index imm_lo = agx_mov_imm(b, 32, 0);
         agx_index imm_hi = agx_mov_imm(b, 32, 7);
         agx_index out_hi = agx_temp(b->shader, AGX_SIZE_32);
         agx_index out_lo = agx_temp(b->shader, AGX_SIZE_32);
         agx_extr_to(b, out_hi, wx, imm_hi, agx_immediate(24), 0);
         agx_extr_to(b, out_lo, imm_lo, wy, agx_immediate(8), 0);
         agx_unit_test(b, out_hi);
         agx_unit_test(b, out_lo);
      }
      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(Optimizer, G17PPreservesHalfWidenBeforeFltnorm)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index lo = agx_temp(actual->shader, AGX_SIZE_32);
   agx_index hi = agx_temp(actual->shader, AGX_SIZE_32);
   agx_fmov_to(actual, lo, hx);
   agx_fmov_to(actual, hi, hy);
   agx_index packed = agx_temp(actual->shader, AGX_SIZE_16);
   agx_fltnorm_agx3_to(actual, packed, lo, hi, AGX_FORMAT_U8NORM);
   agx_unit_test(actual, packed);

   lo = agx_temp(expected->shader, AGX_SIZE_32);
   hi = agx_temp(expected->shader, AGX_SIZE_32);
   agx_fmov_to(expected, lo, hx);
   agx_fmov_to(expected, hi, hy);
   packed = agx_temp(expected->shader, AGX_SIZE_16);
   agx_fltnorm_agx3_to(expected, packed, lo, hi, AGX_FORMAT_U8NORM);
   agx_unit_test(expected, packed);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, G18GPreservesEpilogConversions)
{
   /* A G18G mediump fragment epilog widens half exports, blends in f32, then
    * packs normalized color. All three boundaries must keep their widths. */
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.emit_agx3d = true;
   for (agx_builder *b : {actual, expected}) {
      b->shader->key = &key;
      agx_index wide = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, wide, hx);
      agx_index sum = agx_fadd(b, wide, wy);
      agx_index narrow = agx_temp(b->shader, AGX_SIZE_16);
      agx_fmov_to(b, narrow, sum);
      agx_unit_test(b, narrow);
      agx_index packed = agx_temp(b->shader, AGX_SIZE_16);
      agx_fltnorm_agx3_to(b, packed, wide, sum, AGX_FORMAT_U8NORM);
      agx_unit_test(b, packed);
   }
   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/*
 * The projective multiply and reciprocal only have a plain 32-bit destination
 * and no saturating form. A mediump perspective varying narrows the product to
 * 16 bits and clamp() saturates it; both moves have to stay separate on every
 * AGX3 encoding (G17S refused `persp_mul_agx3 d16, r32, r32`).
 */
TEST_F(Optimizer, AGX3KeepsMovesAfterProjectiveMultiply)
{
   const struct {
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, false},
      {AGX_ISA_ENCODING_AGX3C, false},
      {AGX_ISA_ENCODING_AGX3C, true},
   };

   for (const auto &target : targets) {
      for (bool saturate : {false, true}) {
         agx_builder *actual = agx_test_builder(mem_ctx);
         agx_builder *expected = agx_test_builder(mem_ctx);
         struct agx_shader_key key = {};
         key.dev.encoding = target.encoding;
         key.dev.emit_agx3d = target.emit_agx3d;
         for (agx_builder *b : {actual, expected}) {
            b->shader->key = &key;
            agx_index rcp = agx_persp_rcp_agx3(b, wx, 3);
            agx_index product = agx_persp_mul_agx3(b, wy, rcp, 4);
            agx_index out =
               agx_temp(b->shader, saturate ? AGX_SIZE_32 : AGX_SIZE_16);
            agx_fmov_to(b, out, product)->saturate = saturate;
            agx_unit_test(b, out);
         }
         agx_optimize_and_dce(actual->shader);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }
}

/*
 * AGX3 has no select form without a register compare operand, so a select of
 * two immediates -- here fused out of a compare of two constants -- has to
 * fold to the chosen operand.
 */
TEST_F(Optimizer, G17PFoldsAConstantSelect)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index two = agx_mov_imm(actual, 32, 2);
   agx_index five = agx_mov_imm(actual, 32, 5);
   agx_index lt = agx_icmp(actual, two, five, AGX_ICOND_ULT, false);
   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_icmpsel_to(actual, out, lt, agx_zero(), wx, wy, AGX_ICOND_UEQ);
   agx_unit_test(actual, out);

   /* Burn the indices of the dead constants, compare and select; the chosen
    * operand then propagates into the use. */
   for (unsigned i = 0; i < 4; ++i)
      (void)agx_temp(expected->shader, AGX_SIZE_32);
   agx_unit_test(expected, wy);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* A compare of two constants used as a value folds the same way, before it is
 * lowered to a select of two immediates.
 */
TEST_F(Optimizer, G17PFoldsAConstantCompare)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index zero = agx_mov_imm(actual, 16, 0);
   agx_index six = agx_mov_imm(actual, 16, 6);
   agx_index eq = agx_icmp(actual, zero, six, AGX_ICOND_UEQ, true);
   agx_index out = agx_temp(actual->shader, AGX_SIZE_16);
   agx_iadd_to(actual, out, eq, hx, 0);
   agx_unit_test(actual, out);

   for (unsigned i = 0; i < 3; ++i)
      (void)agx_temp(expected->shader, AGX_SIZE_16);
   out = agx_temp(expected->shader, AGX_SIZE_16);
   agx_iadd_to(expected, out, agx_immediate(1), hx, 0);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* The comparison width is unknown once both operands are immediates, so a
 * signed compare of a 16-bit immediate with its top bit set stays a select.
 */
TEST_F(Optimizer, G17PKeepsASignDependentConstantSelect)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_16);
   agx_icmpsel_to(actual, out, agx_abs(agx_immediate(0x8000)),
                  agx_immediate(1), hx, hy, AGX_ICOND_SLT);
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_16);
   agx_icmpsel_to(expected, out, agx_abs(agx_immediate(0x8000)),
                  agx_immediate(1), hx, hy, AGX_ICOND_SLT);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/*
 * A tied fcmpsel with a GTN or LTN condition is G17P's native minimum or
 * maximum, and Apple's encoding carries the constant operand as one minifloat
 * that serves as both the compared and the selected value. Fold the constant
 * into both slots: folding into only the comparison -- which is what the
 * generic rule does, because source 3 of a select is not a float source --
 * leaves the packer a mixed-width general select it has no encoding for, and
 * that is what made every max(x, 0.0) fail the shader closed.
 */
TEST_F(Optimizer, G17PFoldsBothHalvesOfATiedConstantFmax)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index minus_one = agx_mov_imm(actual, 32, 0xbf800000);
   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_fcmpsel_to(actual, out, wx, minus_one, wx, minus_one,
                  AGX_FCOND_GTN);
   agx_unit_test(actual, out);

   const agx_index folded = agx_immediate_f(-1.0f);
   /* Burn the index the dead constant held, so only the folding differs. */
   (void)agx_temp(expected->shader, AGX_SIZE_32);
   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_fcmpsel_to(expected, out, wx, folded, wx, folded, AGX_FCOND_GTN)
      ->fcmpsel_minifloat_select = true;
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, G17PVertexConstantWidth)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = mode == 3 ? AGX_ISA_ENCODING_AGX2 : AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;
      b->shader->stage = mode == 1 ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
      b->shader->is_preamble = mode == 2;
      agx_index constant = agx_mov_imm(b, 32, fui(1.0f / 1024.0f));
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_ffma_to(b, out, wx, constant, wy);
      agx_unit_test(b, out);
      agx_opt_compact_constants(b->shader);
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FFMA) {
            EXPECT_EQ(I->src[1].size, AGX_SIZE_16);
         }
         if (I->op == AGX_OPCODE_MOV_IMM) {
            EXPECT_EQ(I->imm, 0x1400u);
         }
      }
   }
}

/* The constant may be written on either side. Half-folding the first pair is
 * worse than the second: agx_opt_compact_constants then sees the surviving
 * reference as the constant's only float use and narrows it to 16 bits,
 * leaving a 32-bit maximum compared against a 16-bit register. */
TEST_F(Optimizer, G17PFoldsBothHalvesOfATiedConstantFmaxWrittenFirst)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index zero = agx_mov_imm(actual, 32, 0);
   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_fcmpsel_to(actual, out, zero, wx, zero, wx, AGX_FCOND_GTN);
   agx_unit_test(actual, out);

   const agx_index folded = agx_immediate_f(0.0f);
   (void)agx_temp(expected->shader, AGX_SIZE_32);
   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_fcmpsel_to(expected, out, folded, wx, folded, wx, AGX_FCOND_GTN)
      ->fcmpsel_minifloat_select = true;
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* A constant that is not an exact minifloat has no immediate encoding, so the
 * tie stays in a register -- in both slots, never one. */
TEST_F(Optimizer, G17PPreservesTiedConstantFmaxThatIsNotAMinifloat)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   /* 0.1f is not representable as an AGX minifloat. */
   agx_index tenth = agx_mov_imm(actual, 32, 0x3dcccccd);
   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_fcmpsel_to(actual, out, wx, tenth, wx, tenth, AGX_FCOND_GTN);
   agx_unit_test(actual, out);

   tenth = agx_mov_imm(expected, 32, 0x3dcccccd);
   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_fcmpsel_to(expected, out, wx, tenth, wx, tenth, AGX_FCOND_GTN);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/*
 * A clamp against zero written as a compare and a select -- (0 < x) ? x : 0,
 * (0 > x) ? x : 0, (x < 0) ? x : 0 or (x > 0) ? x : 0 -- is exactly the tied
 * maximum (x GTN 0) ? x : 0 or minimum (x LTN 0) ? x : 0: a NaN or a zero of
 * either sign compares false in both forms. Fusion leaves the comparator zero
 * as a minifloat and the selected zero as a bit pattern; they are the same
 * +0.0, so the select becomes the tied form.
 */
struct ZeroClamp {
   bool zero_first;
   enum agx_fcond cond;
   enum agx_fcond tied;
};

static const ZeroClamp zero_clamps[] = {
   {true, AGX_FCOND_LT, AGX_FCOND_GTN},
   {true, AGX_FCOND_GT, AGX_FCOND_LTN},
   {false, AGX_FCOND_LT, AGX_FCOND_LTN},
   {false, AGX_FCOND_GT, AGX_FCOND_GTN},
};

static void
build_zero_clamp(agx_builder *b, agx_index x, const ZeroClamp &c,
                 uint32_t constant, bool abs_x)
{
   agx_index k = agx_mov_imm(b, 32, constant);
   agx_index xs = abs_x ? agx_abs(x) : x;
   agx_index cmp = c.zero_first ? agx_fcmp(b, k, xs, c.cond, false)
                                : agx_fcmp(b, xs, k, c.cond, false);
   agx_index out = agx_temp(b->shader, AGX_SIZE_32);
   agx_icmpsel_to(b, out, cmp, agx_zero(), k, x, AGX_ICOND_UEQ);
   agx_unit_test(b, out);
}

TEST_F(Optimizer, G17PTiesAClampAgainstZero)
{
   for (const ZeroClamp &c : zero_clamps) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      actual->shader->key = &key;
      expected->shader->key = &key;

      agx_index x = agx_fadd(actual, wx, wy);
      build_zero_clamp(actual, x, c, 0, false);

      x = agx_fadd(expected, wx, wy);
      /* Burn the indices of the dead constant and compare. */
      (void)agx_temp(expected->shader, AGX_SIZE_32);
      (void)agx_temp(expected->shader, AGX_SIZE_16);
      agx_index out = agx_temp(expected->shader, AGX_SIZE_32);
      agx_fcmpsel_to(expected, out, x, agx_immediate(0), x, agx_immediate(0),
                     c.tied);
      agx_unit_test(expected, out);

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

/* Only a zero is the same value in both roles, and a modified x is a
 * different value from the one selected; AGX2 has no tied form. */
TEST_F(Optimizer, G17PKeepsOtherClampsGeneral)
{
   for (const ZeroClamp &c : zero_clamps) {
      for (unsigned variant = 0; variant < 3; ++variant) {
         agx_builder *b = agx_test_builder(mem_ctx);
         struct agx_shader_key key = {};
         key.dev.encoding =
            variant == 2 ? AGX_ISA_ENCODING_AGX2 : AGX_ISA_ENCODING_AGX3B;
         b->shader->key = &key;

         agx_index x = agx_fadd(b, wx, wy);
         build_zero_clamp(b, x, c, variant == 0 ? 0x3f800000 : 0,
                          variant == 1);
         agx_optimize_and_dce(b->shader);

         unsigned selects = 0;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op != AGX_OPCODE_FCMPSEL)
               continue;
            selects++;
            EXPECT_EQ(I->fcond, c.cond);
         }
         EXPECT_EQ(selects, 1u);
      }
   }
}

/* A general select is not a minimum: its selected operands are not tied to the
 * compared ones, so the compare-slot fold must stay compare-only. */
TEST_F(Optimizer, G17PDoesNotFoldTheSelectSlotOfAnUntiedFcmpsel)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index minus_one = agx_mov_imm(actual, 32, 0xbf800000);
   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_fcmpsel_to(actual, out, wx, minus_one, wy, wz, AGX_FCOND_GTN);
   agx_unit_test(actual, out);

   (void)agx_temp(expected->shader, AGX_SIZE_32);
   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_fcmpsel_to(expected, out, wx, agx_immediate_f(-1.0f), wy, wz,
                  AGX_FCOND_GTN);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, NativePreservesWideningBeforeWidthMatchedIntegerALU)
{
   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = encoding;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index widened = agx_temp(actual->shader, AGX_SIZE_32);
   agx_mov_to(actual, widened, hx);
   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_xor_to(actual, out, widened, wy);
   agx_unit_test(actual, out);
   agx_index right_out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_or_to(actual, right_out, wy, widened);
   agx_unit_test(actual, right_out);
   agx_index selected = agx_temp(actual->shader, AGX_SIZE_32);
   agx_icmpsel_to(actual, selected, widened, wz, wx, wy, AGX_ICOND_ULT);
   agx_unit_test(actual, selected);

   widened = agx_temp(expected->shader, AGX_SIZE_32);
   agx_mov_to(expected, widened, hx);
   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_xor_to(expected, out, widened, wy);
   agx_unit_test(expected, out);
   right_out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_or_to(expected, right_out, wy, widened);
   agx_unit_test(expected, right_out);
   selected = agx_temp(expected->shader, AGX_SIZE_32);
   agx_icmpsel_to(expected, selected, widened, wz, wx, wy, AGX_ICOND_ULT);
   agx_unit_test(expected, selected);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(Optimizer, FusedFABSNEG)
{
   CASE32(agx_fadd_to(b, out, agx_fmov(b, agx_abs(wx)), wy),
          agx_fadd_to(b, out, agx_abs(wx), wy));

   CASE32(agx_fmul_to(b, out, wx, agx_fmov(b, agx_neg(agx_abs(wx)))),
          agx_fmul_to(b, out, wx, agx_neg(agx_abs(wx))));
}

TEST_F(Optimizer, FusedFabsAbsorb)
{
   CASE32(agx_fadd_to(b, out, agx_abs(agx_fmov(b, agx_abs(wx))), wy),
          agx_fadd_to(b, out, agx_abs(wx), wy));
}

TEST_F(Optimizer, FusedFnegCancel)
{
   CASE32(agx_fmul_to(b, out, wx, agx_neg(agx_fmov(b, agx_neg(wx)))),
          agx_fmul_to(b, out, wx, wx));

   CASE32(agx_fmul_to(b, out, wx, agx_neg(agx_fmov(b, agx_neg(agx_abs(wx))))),
          agx_fmul_to(b, out, wx, agx_abs(wx)));
}

TEST_F(Optimizer, FusedNot)
{
   CASE32(agx_not_to(b, out, agx_and(b, wx, wx)), agx_nand_to(b, out, wx, wx));

   CASE32(agx_not_to(b, out, agx_or(b, wx, wx)), agx_nor_to(b, out, wx, wx));

   CASE32(agx_not_to(b, out, agx_xor(b, wx, wx)), agx_xnor_to(b, out, wx, wx));

   CASE32(agx_xor_to(b, out, agx_not(b, wx), agx_not(b, wx)),
          agx_xor_to(b, out, wx, wx));

   CASE32(agx_xor_to(b, out, agx_not(b, wx), wx), agx_xnor_to(b, out, wx, wx));

   CASE32(agx_xor_to(b, out, wx, agx_not(b, wx)), agx_xnor_to(b, out, wx, wx));

   CASE32(agx_nand_to(b, out, agx_not(b, wx), agx_not(b, wx)),
          agx_or_to(b, out, wx, wx));

   CASE32(agx_andn1_to(b, out, agx_not(b, wx), wx), agx_and_to(b, out, wx, wx));

   CASE32(agx_andn1_to(b, out, wx, agx_not(b, wx)), agx_nor_to(b, out, wx, wx));

   CASE32(agx_andn2_to(b, out, agx_not(b, wx), wx), agx_nor_to(b, out, wx, wx));

   CASE32(agx_andn2_to(b, out, wx, agx_not(b, wx)), agx_and_to(b, out, wx, wx));

   CASE32(agx_xor_to(b, out, agx_not(b, wx), agx_uniform(8, AGX_SIZE_32)),
          agx_xnor_to(b, out, wx, agx_uniform(8, AGX_SIZE_32)));

   CASE32(agx_or_to(b, out, agx_immediate(123), agx_not(b, wx)),
          agx_orn2_to(b, out, agx_immediate(123), wx));

   CASE32(agx_xor_to(b, out, wx, agx_not(b, wy)), agx_xnor_to(b, out, wx, wy));

   CASE32(agx_xor_to(b, out, wy, agx_not(b, wx)), agx_xnor_to(b, out, wy, wx));

   CASE32(agx_and_to(b, out, agx_not(b, wx), wy), agx_andn1_to(b, out, wx, wy));

   CASE32(agx_or_to(b, out, wx, agx_not(b, wy)), agx_orn2_to(b, out, wx, wy));
}

TEST_F(Optimizer, FmulFsatF2F16)
{
   CASE16(
      {
         agx_index tmp = agx_temp(b->shader, AGX_SIZE_32);
         agx_fmov_to(b, tmp, agx_fmul(b, wx, wy))->saturate = true;
         agx_fmov_to(b, out, tmp);
      },
      { agx_fmul_to(b, out, wx, wy)->saturate = true; });
}

TEST_F(Optimizer, G17PPreservesStandaloneSaturate)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_index recip = agx_temp(actual->shader, AGX_SIZE_32);
   agx_rcp_to(actual, recip, wx);
   agx_instr *sat = agx_fmov_to(actual, out, recip);
   sat->saturate = true;
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_32);
   recip = agx_temp(expected->shader, AGX_SIZE_32);
   agx_rcp_to(expected, recip, wx);
   sat = agx_fmov_to(expected, out, recip);
   sat->saturate = true;
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* AGX3B FFMA, FADD, and FMUL take the saturate of their result; transcendentals
 * and G18G keep the standalone saturate. */
TEST_F(Optimizer, Agx3bFoldsSaturateIntoFfmaFaddAndFmul)
{
   struct Case {
      const char *name;
      enum agx_isa_encoding enc;
      bool emit_agx3d;
      enum agx_opcode op;
      bool expect_folded;
   } cases[] = {
      {"agx3b_ffma", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FFMA, true},
      {"agx3b_fadd", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FADD, true},
      {"agx3b_fmul", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FMUL, true},
      {"agx3b_rcp", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_RCP, false},
      {"g18g_ffma", AGX_ISA_ENCODING_AGX3C, true, AGX_OPCODE_FFMA, false},
      {"g18g_fadd", AGX_ISA_ENCODING_AGX3C, true, AGX_OPCODE_FADD, false},
      {"g18g_fmul", AGX_ISA_ENCODING_AGX3C, true, AGX_OPCODE_FMUL, false},
   };

   for (const Case &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.enc;
      key.dev.emit_agx3d = c.emit_agx3d;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx), y = agx_preload(b, wy),
                z = agx_preload(b, wz);
      agx_index value = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = c.op == AGX_OPCODE_FFMA  ? agx_ffma_to(b, value, x, y, z)
                     : c.op == AGX_OPCODE_FADD ? agx_fadd_to(b, value, x, y)
                     : c.op == AGX_OPCODE_FMUL ? agx_fmul_to(b, value, x, y)
                                               : agx_rcp_to(b, value, x);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, out, value)->saturate = true;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      unsigned fmovs = 0;
      agx_foreach_instr_global(b->shader, J)
         fmovs += J->op == AGX_OPCODE_FADD &&
                  agx_is_equiv(J->src[1], agx_negzero());
      EXPECT_EQ(I->saturate, c.expect_folded) << c.name;
      EXPECT_EQ(fmovs, c.expect_folded ? 0u : 1u) << c.name;
   }
}

/* AGX3B saturate folding must stay 32-bit and must not leave an immediate
 * addend on a saturated FFMA (nor inline one afterwards). */
TEST_F(Optimizer, Agx3bSaturateFoldGuardsHalfDestAndImmediateAddend)
{
   /* 1. 16-bit-dest FADD with a negated source (f2f16(-x) and -h) must keep
    *    its standalone 16-bit saturate. */
   for (unsigned wide_src = 0; wide_src < 2; ++wide_src) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wide_src ? wx : hx);
      agx_index narrowed = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *I = agx_fmov_to(b, narrowed, agx_neg(x));
      agx_index out = agx_temp(b->shader, AGX_SIZE_16);
      agx_fmov_to(b, out, narrowed)->saturate = true;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_FALSE(I->saturate) << "wide_src=" << wide_src;
      unsigned sat_fmovs = 0;
      agx_foreach_instr_global(b->shader, J)
         sat_fmovs += J->op == AGX_OPCODE_FADD && J->saturate &&
                      J->dest[0].size == AGX_SIZE_16;
      EXPECT_EQ(sat_fmovs, 1u) << "wide_src=" << wide_src;
   }

   /* 2. FFMA followed by saturate where src[2] is a minifloat constant
    *    (1.0f): backward folds saturate before forward inlines immediates, so
    *    src[2] must stay in its register rather than being inlined into a
    *    saturated AGX3B FFMA. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx), y = agx_preload(b, wy);
      agx_index one = agx_mov_imm(b, 32, fui(1.0f));
      agx_index val = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_ffma_to(b, val, x, y, one);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, out, val)->saturate = true;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_TRUE(I->saturate);
      EXPECT_NE(I->src[2].type, AGX_INDEX_IMMEDIATE);
   }

   /* 3. Pre-existing immediate src[2] on FFMA must refuse backward saturate
    *    folding rather than creating an unencodable saturated immediate-addend
    *    FFMA. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx), y = agx_preload(b, wy);
      agx_index val = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_ffma_to(b, val, x, y, agx_immediate_f(1.0f));
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, out, val)->saturate = true;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_FALSE(I->saturate);
      EXPECT_EQ(I->src[2].type, AGX_INDEX_IMMEDIATE);
   }

   /* 4. Immediate multiplier (src[0]) + register addend still folds saturate
    *    cleanly. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx), z = agx_preload(b, wz);
      agx_index half = agx_mov_imm(b, 32, fui(0.5f));
      agx_index val = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_ffma_to(b, val, half, x, z);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, out, val)->saturate = true;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_TRUE(I->saturate);
      EXPECT_EQ(I->src[0].type, AGX_INDEX_IMMEDIATE);
   }
}

/* AGX3B saturated FMUL guards: no immediate operand inlining, no folding onto
 * a pre-existing immediate, no narrowing f2f16 fold into saturated FMUL,
 * materialization of any surviving immediate, and full G17P packing for GPR,
 * uniform, modifier, and mixed-width forms. */
TEST_F(Optimizer, Agx3bSaturateFoldFmulGuardsAndPacking)
{
   /* 1. FMUL(r, mov_imm(0.5f)) followed by saturate folds saturate and keeps
    *    the constant in a register (must not inline immediate into FMUL.sat). */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx);
      agx_index half = agx_mov_imm(b, 32, fui(0.5f));
      agx_index val = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_fmul_to(b, val, x, half);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, out, val)->saturate = true;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_TRUE(I->saturate);
      EXPECT_NE(I->src[0].type, AGX_INDEX_IMMEDIATE);
      EXPECT_NE(I->src[1].type, AGX_INDEX_IMMEDIATE);
   }

   /* 2. Pre-existing immediate on FMUL refuses backward saturate fold. */
   for (unsigned imm_slot = 0; imm_slot < 2; ++imm_slot) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx);
      agx_index val = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I =
         imm_slot == 0 ? agx_fmul_to(b, val, agx_immediate_f(0.5f), x)
                       : agx_fmul_to(b, val, x, agx_immediate_f(0.5f));
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, out, val)->saturate = true;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_FALSE(I->saturate) << "imm_slot=" << imm_slot;
      EXPECT_EQ(I->src[imm_slot].type, AGX_INDEX_IMMEDIATE);
   }

   /* 3. Narrowing f2f16 must never fold into an already-saturated FMUL, and
    *    narrowing saturate must not fold into FMUL. */
   for (unsigned combined = 0; combined < 2; ++combined) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx), y = agx_preload(b, wy);
      agx_index val = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_fmul_to(b, val, x, y);
      agx_index out = agx_temp(b->shader, AGX_SIZE_16);
      if (combined) {
         agx_fmov_to(b, out, val)->saturate = true;
      } else {
         I->saturate = true;
         agx_fmov_to(b, out, val);
      }
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_EQ(I->dest[0].size, AGX_SIZE_32) << "combined=" << combined;
      EXPECT_EQ(I->saturate, !combined) << "combined=" << combined;
   }

   /* 4. agx_materialize_agx3_alu_constants materializes any immediate operand
    *    that reaches a saturated AGX3B FMUL (both slots, preserving abs/neg). */
   for (unsigned imm_slot = 0; imm_slot < 2; ++imm_slot) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx);
      agx_index imm = agx_immediate_f(0.5f);
      if (imm_slot == 0) {
         imm.abs = true;
         imm.neg = true;
      }
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I =
         imm_slot == 0 ? agx_fmul_to(b, out, imm, x) : agx_fmul_to(b, out, x, imm);
      I->saturate = true;
      agx_unit_test(b, out);

      agx_materialize_agx3_alu_constants(b->shader);

      EXPECT_EQ(I->src[imm_slot].type, AGX_INDEX_NORMAL) << "slot=" << imm_slot;
      EXPECT_EQ(I->src[imm_slot].size, AGX_SIZE_32) << "slot=" << imm_slot;
      EXPECT_FALSE(I->src[imm_slot].abs) << "slot=" << imm_slot;
      EXPECT_FALSE(I->src[imm_slot].neg) << "slot=" << imm_slot;
      bool found_expected_imm = false;
      const uint32_t expected_bits = fui(imm_slot == 0 ? -0.5f : 0.5f);
      agx_foreach_instr_global(b->shader, J) {
         if (J->op == AGX_OPCODE_MOV_IMM &&
             J->dest[0].value == I->src[imm_slot].value &&
             J->imm == expected_bits)
            found_expected_imm = true;
      }
      EXPECT_TRUE(found_expected_imm) << "slot=" << imm_slot;
   }

   /* 5. agx_lower_uniform_sources handles saturated FMUL with u16, neg(u32),
    *    and h16 GPR + u32 without leaving unencodable operand combinations. */
   struct LowerCase {
      const char *name;
      agx_index s0;
      agx_index s1;
      bool expect_u0;
      bool expect_u1;
   } lower_cases[] = {
      {"u16_with_r32", agx_register(2, AGX_SIZE_32),
       agx_uniform(4, AGX_SIZE_16), false, false},
      {"neg_u32_with_r32", agx_register(2, AGX_SIZE_32),
       agx_neg(agx_uniform(4, AGX_SIZE_32)), false, true},
      {"h16_with_u32", agx_register(3, AGX_SIZE_16),
       agx_uniform(4, AGX_SIZE_32), false, false},
   };

   for (const LowerCase &lc : lower_cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index s0 = agx_preload(b, lc.s0);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_fmul_to(b, out, s0, lc.s1);
      I->saturate = true;
      agx_unit_test(b, out);

      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(I->src[0].type == AGX_INDEX_UNIFORM, lc.expect_u0) << lc.name;
      EXPECT_EQ(I->src[1].type == AGX_INDEX_UNIFORM, lc.expect_u1) << lc.name;
   }

   /* 6. G17P (AGX3B) binary packing of FMUL.sat across GPR, modifier,
    *    modified-half, mixed-width f16/f32, cache/discard hints, and uniform
    *    forms must succeed with zero refusals. */
   struct PackCase {
      const char *name;
      agx_index s0;
      agx_index s1;
      bool s0_cache;
      bool s1_discard;
      bool dst_cache;
   } pack_cases[] = {
      {"gpr_gpr", agx_register(2, AGX_SIZE_32), agx_register(4, AGX_SIZE_32),
       false, false, false},
      {"gpr_gpr_hints", agx_register(2, AGX_SIZE_32),
       agx_register(4, AGX_SIZE_32), true, true, true},
      {"gpr_abs_neg", agx_abs(agx_register(2, AGX_SIZE_32)),
       agx_neg(agx_register(4, AGX_SIZE_32)), false, false, false},
      {"gpr_h16", agx_register(2, AGX_SIZE_32), agx_register(5, AGX_SIZE_16),
       false, false, false},
      {"abs_h16_r32", agx_abs(agx_register(5, AGX_SIZE_16)),
       agx_register(2, AGX_SIZE_32), false, false, false},
      {"neg_h16_r32", agx_neg(agx_register(5, AGX_SIZE_16)),
       agx_register(2, AGX_SIZE_32), false, false, false},
      {"neg_h16_h16", agx_neg(agx_register(3, AGX_SIZE_16)),
       agx_register(5, AGX_SIZE_16), false, false, false},
      {"h16_h16", agx_register(3, AGX_SIZE_16), agx_register(5, AGX_SIZE_16),
       false, false, false},
      {"gpr_u32_low", agx_register(2, AGX_SIZE_32),
       agx_uniform(4, AGX_SIZE_32), false, false, false},
      {"gpr_u32_high", agx_register(2, AGX_SIZE_32),
       agx_uniform(508, AGX_SIZE_32), false, false, false},
      {"gpr_abs_u32", agx_abs(agx_register(2, AGX_SIZE_32)),
       agx_uniform(6, AGX_SIZE_32), false, false, false},
      {"gpr_neg_u32", agx_neg(agx_register(2, AGX_SIZE_32)),
       agx_uniform(6, AGX_SIZE_32), false, false, false},
   };

   for (const PackCase &pc : pack_cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;
      b->shader->out = rzalloc(mem_ctx, struct agx_shader_info);
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index dst = agx_register(0, AGX_SIZE_32);
      dst.cache = pc.dst_cache;
      agx_index s0 = pc.s0;
      agx_index s1 = pc.s1;
      s0.cache = pc.s0_cache;
      s1.discard = pc.s1_discard;
      agx_instr *I = agx_fmul_to(b, dst, s0, s1);
      I->saturate = true;
      agx_stop(b);

      struct util_dynarray emission;
      util_dynarray_init(&emission, mem_ctx);
      EXPECT_TRUE(agx3_pack_program(b->shader, &emission)) << pc.name;
      EXPECT_GT(emission.size, 0u) << pc.name;
   }
}

TEST_F(Optimizer, FsatWithPhi)
{
   /*
    * Construct the loop:
    *
    * A:
    *   ...
    *
    * B:
    *    phi ..., u
    *    u = wx * phi
    *    out = fsat u
    *    --> B
    *
    * This example shows that phi sources are read at the end of the
    * predecessor, not at the start of the successor. If phis are not handled
    * properly, the fsat would be fused incorrectly.
    *
    * This reproduces an issue hit in a Control shader. Astonishingly, it is not
    * hit anywhere in CTS.
    */
   NEGCASE32({
      agx_block *A = agx_start_block(b->shader);
      agx_block *B = agx_test_block(b->shader);

      agx_block_add_successor(A, B);
      agx_block_add_successor(B, B);

      b->cursor = agx_after_block(B);
      agx_index u = agx_temp(b->shader, AGX_SIZE_32);

      agx_instr *phi = agx_phi_to(b, agx_temp(b->shader, AGX_SIZE_32), 2);
      phi->src[0] = wx;
      phi->src[1] = u;

      agx_fmul_to(b, u, wx, phi->dest[0]);
      agx_fmov_to(b, out, u)->saturate = true;
   });
}

TEST_F(Optimizer, Copyprop)
{
   CASE32(agx_fmul_to(b, out, wx, agx_mov(b, wy)), agx_fmul_to(b, out, wx, wy));
   CASE32(agx_fmul_to(b, out, agx_mov(b, wx), agx_mov(b, wy)),
          agx_fmul_to(b, out, wx, wy));
}

TEST_F(Optimizer, SourceZeroExtend)
{
   CASE32(
      {
         agx_index t = agx_temp(b->shader, AGX_SIZE_32);
         agx_mov_to(b, t, hy);
         agx_ffs_to(b, out, t);
      },
      agx_ffs_to(b, out, hy));
}

TEST_F(Optimizer, AddSourceZeroExtend)
{
   CASE32(
      {
         agx_index t = agx_temp(b->shader, AGX_SIZE_32);
         agx_mov_to(b, t, hy);
         agx_iadd_to(b, out, wx, t, 1);
      },
      agx_iadd_to(b, out, wx, agx_abs(hy), 1));
}

TEST_F(Optimizer, AddSourceSignExtend)
{
   CASE32(
      {
         agx_index t = agx_temp(b->shader, AGX_SIZE_32);
         agx_signext_to(b, t, hy);
         agx_iadd_to(b, out, wx, t, 1);
      },
      agx_iadd_to(b, out, wx, hy, 1));
}

TEST_F(Optimizer, ProductSourceSignExtend)
{
   /* A signed 64-bit product extends the half itself. */
   CASE64(
      {
         agx_index t = agx_temp(b->shader, AGX_SIZE_32);
         agx_signext_to(b, t, hy);
         agx_imad_to(b, out, t, wx, agx_zero(), 0);
      },
      agx_imad_to(b, out, hy, wx, agx_zero(), 0));

   /* An unsigned one zero-extends its sources (abs), so the sign-extended
    * word stays: the half in its place would lose bits 16..31. */
   NEGCASE(
      {
         agx_index t = agx_temp(b->shader, AGX_SIZE_32);
         agx_signext_to(b, t, hy);
         agx_imad_to(b, out, agx_abs(t), agx_abs(wx), agx_zero(), 0);
      },
      64);

   NEGCASE32({
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_signext_to(b, t, hy);
      agx_iadd_to(b, out, wx, agx_abs(t), 0);
   });
}

TEST_F(Optimizer, SubInlineImmediate)
{
   CASE16(agx_iadd_to(b, out, hx, agx_mov_imm(b, 16, -2), 0),
          agx_iadd_to(b, out, hx, agx_neg(agx_immediate(2)), 0));

   CASE32(agx_iadd_to(b, out, wx, agx_mov_imm(b, 32, -1), 0),
          agx_iadd_to(b, out, wx, agx_neg(agx_immediate(1)), 0));

   CASE64(agx_iadd_to(b, out, dx, agx_mov_imm(b, 64, -17), 0),
          agx_iadd_to(b, out, dx, agx_neg(agx_immediate(17)), 0));

   CASE16(agx_imad_to(b, out, hx, hy, agx_mov_imm(b, 16, -2), 0),
          agx_imad_to(b, out, hx, hy, agx_neg(agx_immediate(2)), 0));

   CASE32(agx_imad_to(b, out, wx, wy, agx_mov_imm(b, 32, -1), 0),
          agx_imad_to(b, out, wx, wy, agx_neg(agx_immediate(1)), 0));

   CASE64(agx_imad_to(b, out, dx, dz, agx_mov_imm(b, 64, -17), 0),
          agx_imad_to(b, out, dx, dz, agx_neg(agx_immediate(17)), 0));
}

TEST_F(Optimizer, InlineHazards)
{
   NEGCASE32({
      agx_index zero = agx_mov_imm(b, AGX_SIZE_32, 0);
      agx_instr *I = agx_collect_to(b, out, 4);

      I->src[0] = zero;
      I->src[1] = wy;
      I->src[2] = wz;
      I->src[3] = wz;
   });
}

TEST_F(Optimizer, CopypropRespectsAbsNeg)
{
   CASE32(agx_fadd_to(b, out, agx_abs(agx_mov(b, wx)), wy),
          agx_fadd_to(b, out, agx_abs(wx), wy));

   CASE32(agx_fadd_to(b, out, agx_neg(agx_mov(b, wx)), wy),
          agx_fadd_to(b, out, agx_neg(wx), wy));

   CASE32(agx_fadd_to(b, out, agx_neg(agx_abs(agx_mov(b, wx))), wy),
          agx_fadd_to(b, out, agx_neg(agx_abs(wx)), wy));
}

TEST_F(Optimizer, IntCopyprop)
{
   CASE32(agx_xor_to(b, out, agx_mov(b, wx), wy), agx_xor_to(b, out, wx, wy));
}

TEST_F(Optimizer, CopypropSplitMovedUniform64)
{
   CASE32(
      {
         /* emit_load_preamble puts in the move, so we do too */
         agx_index mov = agx_mov(b, agx_uniform(40, AGX_SIZE_64));
         agx_instr *spl = agx_split(b, 2, mov);
         spl->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         spl->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
         agx_xor_to(b, out, spl->dest[0], spl->dest[1]);
      },
      {
         agx_xor_to(b, out, agx_uniform(40, AGX_SIZE_32),
                    agx_uniform(42, AGX_SIZE_32));
      });
}

TEST_F(Optimizer, IntCopypropDoesntConvert)
{
   NEGCASE32({
      agx_index cvt = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, cvt, hx);
      agx_fmul_to(b, out, cvt, wy);
   });
}

TEST_F(Optimizer, SkipPreloads)
{
   NEGCASE32({
      agx_index preload = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_xor_to(b, out, preload, wy);
   });
}

TEST_F(Optimizer, NoConversionsOn16BitALU)
{
   NEGCASE16({
      agx_index cvt = agx_temp(b->shader, AGX_SIZE_16);
      agx_fmov_to(b, cvt, wx);
      agx_fadd_to(b, out, cvt, hy);
   });

   NEGCASE32(agx_fmov_to(b, out, agx_fadd(b, hx, hy)));
}

TEST_F(Optimizer, BallotCondition)
{
   CASE32(agx_ballot_to(b, out, agx_icmp(b, wx, wy, AGX_ICOND_UEQ, true)),
          agx_icmp_ballot_to(b, out, wx, wy, AGX_ICOND_UEQ, true));

   CASE32(agx_ballot_to(b, out, agx_fcmp(b, wx, wy, AGX_FCOND_GE, false)),
          agx_fcmp_ballot_to(b, out, wx, wy, AGX_FCOND_GE, false));

   CASE32(agx_quad_ballot_to(b, out, agx_icmp(b, wx, wy, AGX_ICOND_UEQ, true)),
          agx_icmp_quad_ballot_to(b, out, wx, wy, AGX_ICOND_UEQ, true));

   CASE32(agx_quad_ballot_to(b, out, agx_fcmp(b, wx, wy, AGX_FCOND_GT, false)),
          agx_fcmp_quad_ballot_to(b, out, wx, wy, AGX_FCOND_GT, false));
}

TEST_F(Optimizer, G17PBallotOfTwoRegistersKeepsTheComparison)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_ballot_to(actual, out, agx_icmp(actual, hx, hy, AGX_ICOND_UEQ, true));
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_temp(expected->shader, AGX_SIZE_16);
   agx_index opposite = agx_temp(expected->shader, AGX_SIZE_16);
   agx_icmp_to(expected, opposite, hx, hy, AGX_ICOND_UEQ, false);
   agx_icmp_ballot_to(expected, out, opposite, agx_zero(), AGX_ICOND_UEQ,
                      false);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* No AGX3 ballot compare takes a source modifier. A SIMD ballot of a
 * comparison against |y| or -y ballots the opposite comparison against zero
 * instead; a quad ballot keeps the comparison as its boolean. */
TEST_F(Optimizer, AGX3BallotOfModifiedComparisonKeepsTheComparison)
{
   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (bool negate : {false, true}) {
         for (bool quad : {false, true}) {
            SCOPED_TRACE(testing::Message() << encoding << negate << quad);
            agx_builder *actual = agx_test_builder(mem_ctx);
            agx_builder *expected = agx_test_builder(mem_ctx);
            struct agx_shader_key key = {};
            key.dev.encoding = encoding;
            actual->shader->key = &key;
            expected->shader->key = &key;

            agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
            agx_index rhs = agx_fmov(actual, negate ? agx_neg(wy) : agx_abs(wy));
            agx_index cmp = agx_fcmp(actual, wx, rhs, AGX_FCOND_LT, false);
            if (quad)
               agx_quad_ballot_to(actual, out, cmp);
            else
               agx_ballot_to(actual, out, cmp);
            agx_unit_test(actual, out);

            agx_index modified = negate ? agx_neg(wy) : agx_abs(wy);
            out = agx_temp(expected->shader, AGX_SIZE_32);
            agx_temp(expected->shader, AGX_SIZE_32);
            if (quad) {
               cmp = agx_temp(expected->shader, AGX_SIZE_32);
               agx_fcmp_to(expected, cmp, wx, modified, AGX_FCOND_LT, false);
               agx_quad_ballot_to(expected, out, cmp);
            } else {
               agx_temp(expected->shader, AGX_SIZE_16);
               agx_index opposite = agx_temp(expected->shader, AGX_SIZE_16);
               agx_fcmp_to(expected, opposite, wx, modified, AGX_FCOND_LT,
                           true);
               agx_icmp_ballot_to(expected, out, opposite, agx_zero(),
                                  AGX_ICOND_UEQ, false);
            }
            agx_unit_test(expected, out);

            agx_optimize_and_dce(actual->shader);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }
      }
   }
}

/* The AGX3C float ballot compares two registers only. A SIMD ballot of a
 * float comparison against a constant, in either operand, ballots the opposite
 * comparison against zero; a quad ballot keeps the comparison as its boolean.
 */
TEST_F(Optimizer, AGX3CBallotOfFloatConstantKeepsTheComparison)
{
   for (bool constant_first : {false, true}) {
      for (bool quad : {false, true}) {
         SCOPED_TRACE(testing::Message() << constant_first << quad);
         agx_builder *actual = agx_test_builder(mem_ctx);
         agx_builder *expected = agx_test_builder(mem_ctx);
         struct agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
         actual->shader->key = &key;
         expected->shader->key = &key;

         agx_index a = constant_first ? agx_zero() : wx;
         agx_index c = constant_first ? wx : agx_zero();

         agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
         agx_index cmp = agx_fcmp(actual, a, c, AGX_FCOND_GE, false);
         if (quad)
            agx_quad_ballot_to(actual, out, cmp);
         else
            agx_ballot_to(actual, out, cmp);
         agx_unit_test(actual, out);

         out = agx_temp(expected->shader, AGX_SIZE_32);
         if (quad) {
            /* agx_fcmp sizes its result like its first operand. */
            cmp = agx_temp(expected->shader, a.size);
            agx_fcmp_to(expected, cmp, a, c, AGX_FCOND_GE, false);
            agx_quad_ballot_to(expected, out, cmp);
         } else {
            agx_temp(expected->shader, AGX_SIZE_16);
            agx_index opposite = agx_temp(expected->shader, AGX_SIZE_16);
            agx_fcmp_to(expected, opposite, a, c, AGX_FCOND_GE, true);
            agx_icmp_ballot_to(expected, out, opposite, agx_zero(),
                               AGX_ICOND_UEQ, false);
         }
         agx_unit_test(expected, out);

         agx_optimize_and_dce(actual->shader);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }
}

/* The same holds for inverted and unordered conditions, a nonzero constant
 * and a half-width comparison on the M5 encoder. */
TEST_F(Optimizer, AGX3CBallotOfFloatConstantKeepsEveryComparisonShape)
{
   const struct {
      bool half;
      uint32_t constant;
      enum agx_fcond cond;
      bool invert;
   } cases[] = {
      {false, 0, AGX_FCOND_LT, true},   {false, 0, AGX_FCOND_GE, true},
      {false, 0, AGX_FCOND_LTN, false}, {false, 0, AGX_FCOND_GTN, true},
      {false, 0x38, AGX_FCOND_LT, false}, {true, 0, AGX_FCOND_GT, false},
      {true, 0x38, AGX_FCOND_EQ, true},
   };
   for (const auto &c : cases) {
      SCOPED_TRACE(testing::Message() << c.half << " " << c.constant << " "
                                      << c.cond << " " << c.invert);
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      actual->shader->key = &key;
      expected->shader->key = &key;
      agx_index x = c.half ? hx : wx;
      agx_index k = agx_immediate(c.constant);

      agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
      agx_ballot_to(actual, out, agx_fcmp(actual, x, k, c.cond, c.invert));
      agx_unit_test(actual, out);

      out = agx_temp(expected->shader, AGX_SIZE_32);
      agx_temp(expected->shader, AGX_SIZE_16);
      agx_index opposite = agx_temp(expected->shader, AGX_SIZE_16);
      agx_fcmp_to(expected, opposite, x, k, c.cond, !c.invert);
      agx_icmp_ballot_to(expected, out, opposite, agx_zero(), AGX_ICOND_UEQ,
                         false);
      agx_unit_test(expected, out);

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

/* G18G (AGX3C encoder with the agx3d re-encode) packs a float ballot of a
 * 32-bit register against zero for the ordered conditions, inverted or not,
 * in SIMD and quad form: that stays fused. Its other float-constant shapes (an
 * unordered condition, a nonzero constant) are refused like the M5's and take
 * the opposite comparison, as does a 16-bit source against zero, which the
 * G18G emitter does not take. A constant first is not fused on G18G at all. */
TEST_F(Optimizer, G18GBallotOfFloatZeroStaysFused)
{
   for (enum agx_fcond cond : {AGX_FCOND_EQ, AGX_FCOND_LT, AGX_FCOND_GT,
                               AGX_FCOND_GE, AGX_FCOND_LE}) {
      for (bool invert : {false, true}) {
         for (bool quad : {false, true}) {
            SCOPED_TRACE(testing::Message() << cond << invert << quad);
            agx_builder *actual = agx_test_builder(mem_ctx);
            agx_builder *expected = agx_test_builder(mem_ctx);
            struct agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
            ASSERT_TRUE(agx_is_g18g(&key.dev));
            actual->shader->key = &key;
            expected->shader->key = &key;

            agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
            agx_index cmp = agx_fcmp(actual, wx, agx_zero(), cond, invert);
            if (quad)
               agx_quad_ballot_to(actual, out, cmp);
            else
               agx_ballot_to(actual, out, cmp);
            agx_unit_test(actual, out);

            out = agx_temp(expected->shader, AGX_SIZE_32);
            agx_temp(expected->shader, AGX_SIZE_32);
            if (quad)
               agx_fcmp_quad_ballot_to(expected, out, wx, agx_zero(), cond,
                                       invert);
            else
               agx_fcmp_ballot_to(expected, out, wx, agx_zero(), cond, invert);
            agx_unit_test(expected, out);

            agx_optimize_and_dce(actual->shader);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }
      }
   }

   const struct {
      uint32_t constant;
      enum agx_fcond cond;
      bool half;
   } refused[] = {
      {0, AGX_FCOND_LTN, false}, {0x38, AGX_FCOND_LT, false},
      {0, AGX_FCOND_LT, true},
   };
   for (const auto &c : refused) {
      SCOPED_TRACE(testing::Message() << c.constant << " " << c.cond << " "
                                      << c.half);
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      actual->shader->key = &key;
      expected->shader->key = &key;
      agx_index k = agx_immediate(c.constant);
      agx_index a = c.half ? hx : wx, b = k;

      agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
      agx_ballot_to(actual, out, agx_fcmp(actual, a, b, c.cond, false));
      agx_unit_test(actual, out);

      out = agx_temp(expected->shader, AGX_SIZE_32);
      agx_temp(expected->shader, AGX_SIZE_16);
      agx_index opposite = agx_temp(expected->shader, AGX_SIZE_16);
      agx_fcmp_to(expected, opposite, a, b, c.cond, true);
      agx_icmp_ballot_to(expected, out, opposite, agx_zero(), AGX_ICOND_UEQ,
                         false);
      agx_unit_test(expected, out);

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

/* Two float registers keep the fused AGX3C ballot. */
TEST_F(Optimizer, AGX3CBallotOfTwoFloatRegistersFuses)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_ballot_to(actual, out, agx_fcmp(actual, wx, wy, AGX_FCOND_LT, false));
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_fcmp_ballot_to(expected, out, wx, wy, AGX_FCOND_LT, false);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* AGX2 encodes source modifiers on its fused ballot compare. */
TEST_F(Optimizer, BallotConditionKeepsModifiersOnAGX2)
{
   CASE32(agx_ballot_to(b, out, agx_fcmp(b, wx, agx_fmov(b, agx_abs(wy)),
                                         AGX_FCOND_LT, false)),
          agx_fcmp_ballot_to(b, out, wx, agx_abs(wy), AGX_FCOND_LT, false));
}

/* Astro Bot's mesh shader: ballot(x < 6), signed. AGX3B has no immediate
 * ballot form for a signed comparison against a nonzero constant. */
TEST_F(Optimizer, G17PBallotOfSignedCompareWithConstantKeepsTheComparison)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_ballot_to(actual, out,
                 agx_icmp(actual, wx, agx_immediate(6), AGX_ICOND_SLT, false));
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_temp(expected->shader, AGX_SIZE_16);
   agx_index opposite = agx_temp(expected->shader, AGX_SIZE_16);
   agx_icmp_to(expected, opposite, wx, agx_immediate(6), AGX_ICOND_SLT, true);
   agx_icmp_ballot_to(expected, out, opposite, agx_zero(), AGX_ICOND_UEQ,
                      false);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* Astro Bot's fragment preambles: ballot(x != 0) of a 16-bit x. A 16-bit
 * ballot source has only the equal-to-zero form on AGX3B. */
TEST_F(Optimizer, G17PBallotOfHalfNotZeroKeepsTheComparison)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_ballot_to(actual, out, agx_icmp(actual, hx, agx_zero(), AGX_ICOND_UEQ, true));
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_temp(expected->shader, AGX_SIZE_16);
   agx_index opposite = agx_temp(expected->shader, AGX_SIZE_16);
   agx_icmp_to(expected, opposite, hx, agx_zero(), AGX_ICOND_UEQ, false);
   agx_icmp_ballot_to(expected, out, opposite, agx_zero(), AGX_ICOND_UEQ,
                      false);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, G17PBallotOfHalfPredicateWidens)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_index active = agx_temp(actual->shader, AGX_SIZE_16);
   agx_get_sr_coverage_to(actual, active, AGX_SR_IS_ACTIVE_THREAD);
   agx_ballot_to(actual, out, active);
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_32);
   active = agx_temp(expected->shader, AGX_SIZE_16);
   agx_get_sr_coverage_to(expected, active, AGX_SR_IS_ACTIVE_THREAD);
   agx_index wide = agx_temp(expected->shader, AGX_SIZE_32);
   agx_mov_to(expected, wide, active);
   agx_ballot_to(expected, out, wide);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* Astro Bot's fragment shaders with a constant program: ballot of a 16-bit
 * value the preamble computed, so a uniform by the time the optimizer runs. */
TEST_F(Optimizer, G17PBallotOfHalfUniformWidens)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
   agx_ballot_to(actual, out, agx_uniform(6, AGX_SIZE_16));
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_32);
   agx_index wide = agx_temp(expected->shader, AGX_SIZE_32);
   agx_mov_to(expected, wide, agx_uniform(6, AGX_SIZE_16));
   agx_ballot_to(expected, out, wide);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, G17PQuadBallotOfConstantIsARegister)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   expected->shader->key = &key;

   agx_index out = agx_temp(actual->shader, AGX_SIZE_16);
   agx_quad_ballot_to(actual, out, agx_immediate(1));
   agx_unit_test(actual, out);

   out = agx_temp(expected->shader, AGX_SIZE_16);
   agx_index predicate = agx_temp(expected->shader, AGX_SIZE_16);
   agx_mov_imm_to(expected, predicate, 1);
   agx_quad_ballot_to(expected, out, predicate);
   agx_unit_test(expected, out);

   agx_optimize_and_dce(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(Optimizer, BallotMultipleUses)
{
   CASE32(
      {
         agx_index cmp = agx_fcmp(b, wx, wy, AGX_FCOND_GT, false);
         agx_index ballot = agx_quad_ballot(b, cmp);
         agx_fadd_to(b, out, cmp, ballot);
      },
      {
         agx_index cmp = agx_fcmp(b, wx, wy, AGX_FCOND_GT, false);
         agx_index ballot =
            agx_fcmp_quad_ballot(b, wx, wy, AGX_FCOND_GT, false);
         agx_fadd_to(b, out, cmp, ballot);
      });
}

/*
 * We had a bug where the ballot optimization didn't check the agx_index's type
 * so would fuse constants with overlapping values. An unrelated common code
 * change surfaced this in CTS case:
 *
 *    dEQP-VK.subgroups.vote.frag_helper.subgroupallequal_bool_fragment
 *
 * We passed Vulkan CTS without hitting it though, hence the targeted test.
 */
TEST_F(Optimizer, BallotConstant)
{
   CASE32(
      {
         agx_index cmp = agx_fcmp(b, wx, wy, AGX_FCOND_GT, false);
         agx_index ballot = agx_quad_ballot(b, agx_immediate(cmp.value));
         agx_index ballot2 = agx_quad_ballot(b, cmp);
         agx_fadd_to(b, out, ballot, agx_fadd(b, ballot2, cmp));
      },
      {
         agx_index cmp = agx_fcmp(b, wx, wy, AGX_FCOND_GT, false);
         agx_index ballot = agx_quad_ballot(b, agx_immediate(cmp.value));
         agx_index ballot2 =
            agx_fcmp_quad_ballot(b, wx, wy, AGX_FCOND_GT, false);
         agx_fadd_to(b, out, ballot, agx_fadd(b, ballot2, cmp));
      });
}

TEST_F(Optimizer, IfCondition)
{
   CASE_NO_RETURN(agx_if_icmp(b, agx_icmp(b, wx, wy, AGX_ICOND_UEQ, true),
                              agx_zero(), 1, AGX_ICOND_UEQ, true, NULL),
                  agx_if_icmp(b, wx, wy, 1, AGX_ICOND_UEQ, true, NULL));

   CASE_NO_RETURN(agx_if_icmp(b, agx_fcmp(b, wx, wy, AGX_FCOND_EQ, true),
                              agx_zero(), 1, AGX_ICOND_UEQ, true, NULL),
                  agx_if_fcmp(b, wx, wy, 1, AGX_FCOND_EQ, true, NULL));

   CASE_NO_RETURN(agx_if_icmp(b, agx_fcmp(b, hx, hy, AGX_FCOND_LT, false),
                              agx_zero(), 1, AGX_ICOND_UEQ, true, NULL),
                  agx_if_fcmp(b, hx, hy, 1, AGX_FCOND_LT, false, NULL));
}

TEST_F(Optimizer, SelectCondition)
{
   CASE32(agx_icmpsel_to(b, out, agx_icmp(b, wx, wy, AGX_ICOND_UEQ, false),
                         agx_zero(), wz, wx, AGX_ICOND_UEQ),
          agx_icmpsel_to(b, out, wx, wy, wx, wz, AGX_ICOND_UEQ));

   CASE32(agx_icmpsel_to(b, out, agx_icmp(b, wx, wy, AGX_ICOND_UEQ, true),
                         agx_zero(), wz, wx, AGX_ICOND_UEQ),
          agx_icmpsel_to(b, out, wx, wy, wz, wx, AGX_ICOND_UEQ));

   CASE32(agx_icmpsel_to(b, out, agx_fcmp(b, wx, wy, AGX_FCOND_EQ, false),
                         agx_zero(), wz, wx, AGX_ICOND_UEQ),
          agx_fcmpsel_to(b, out, wx, wy, wx, wz, AGX_FCOND_EQ));

   CASE32(agx_icmpsel_to(b, out, agx_fcmp(b, wx, wy, AGX_FCOND_LT, true),
                         agx_zero(), wz, wx, AGX_ICOND_UEQ),
          agx_fcmpsel_to(b, out, wx, wy, wz, wx, AGX_FCOND_LT));
}

TEST_F(Optimizer, IfInverted)
{
   CASE_NO_RETURN(
      agx_if_icmp(b, agx_xor(b, hx, agx_immediate(1)), agx_zero(), 1,
                  AGX_ICOND_UEQ, true, NULL),
      agx_if_icmp(b, hx, agx_zero(), 1, AGX_ICOND_UEQ, false, NULL));

   CASE_NO_RETURN(agx_if_icmp(b, agx_xor(b, hx, agx_immediate(1)), agx_zero(),
                              1, AGX_ICOND_UEQ, false, NULL),
                  agx_if_icmp(b, hx, agx_zero(), 1, AGX_ICOND_UEQ, true, NULL));
}

TEST_F(Optimizer, IfInvertedCondition)
{
   CASE_NO_RETURN(
      agx_if_icmp(
         b,
         agx_xor(b, agx_icmp(b, wx, wy, AGX_ICOND_UEQ, true), agx_immediate(1)),
         agx_zero(), 1, AGX_ICOND_UEQ, true, NULL),
      agx_if_icmp(b, wx, wy, 1, AGX_ICOND_UEQ, false, NULL));

   CASE_NO_RETURN(
      agx_if_icmp(
         b,
         agx_xor(b, agx_fcmp(b, wx, wy, AGX_FCOND_EQ, true), agx_immediate(1)),
         agx_zero(), 1, AGX_ICOND_UEQ, true, NULL),
      agx_if_fcmp(b, wx, wy, 1, AGX_FCOND_EQ, false, NULL));

   CASE_NO_RETURN(
      agx_if_icmp(
         b,
         agx_xor(b, agx_fcmp(b, hx, hy, AGX_FCOND_LT, false), agx_immediate(1)),
         agx_zero(), 1, AGX_ICOND_UEQ, true, NULL),
      agx_if_fcmp(b, hx, hy, 1, AGX_FCOND_LT, true, NULL));
}

TEST_F(Optimizer, G17PTileSampleConstantsStayInRegisters)
{
   /* The packer's existing G17PMultisampleTileSampleOperandIsARegister
    * regression accepts registers and rejects these raw mask immediates.
    * Optimizing a valid MOV+store must not recreate a refused operand.
    */
   for (unsigned mask : {0u, 1u, 3u, 15u, 32u, 64u}) {
      SCOPED_TRACE(mask);
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;
      agx_index coverage = agx_mov_imm(b, 16, mask);
      agx_instr *store = agx_st_tile(b, hx, coverage, agx_null(),
                                    AGX_FORMAT_I16, 1, 0, false, 0);
      agx_optimize_and_dce(b->shader);
      EXPECT_EQ(store->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(store->src[1].size, AGX_SIZE_16);
      EXPECT_EQ(store->src[1].value, coverage.value);
      unsigned moves = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV_IMM) {
            EXPECT_EQ(I->imm, mask);
            EXPECT_EQ(I->dest[0].value, coverage.value);
            moves++;
         }
      }
      EXPECT_EQ(moves, 1u);
   }
}

TEST_F(Optimizer, TileSampleImmediateControls)
{
   for (enum agx_isa_encoding enc : {AGX_ISA_ENCODING_AGX2,
                                      AGX_ISA_ENCODING_AGX3B,
                                      AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned mask : {0u, 255u}) {
         if (enc == AGX_ISA_ENCODING_AGX3B && mask == 0)
            continue;
         SCOPED_TRACE(unsigned(enc));
         SCOPED_TRACE(mask);
         agx_builder *b = agx_test_builder(mem_ctx);
         struct agx_shader_key key = {};
         key.dev.encoding = enc;
         b->shader->key = &key;
         agx_instr *store = agx_st_tile(
            b, hx, agx_mov_imm(b, 16, mask), agx_null(),
            AGX_FORMAT_I16, 1, 0, false, 0);
         agx_optimize_and_dce(b->shader);
         EXPECT_EQ(store->src[1].type, AGX_INDEX_IMMEDIATE);
         EXPECT_EQ(store->src[1].value, mask);
      }
   }
}

TEST_F(Optimizer, G17PAbsorbsExclusiveSelectGuards)
{
   for (auto encoding : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
         for (unsigned target = 0; target < 8; ++target) {
            for (unsigned guard = 0; guard < 8; ++guard) {
               for (bool reverse : {false, true}) {
                  agx_builder *actual = agx_test_builder(mem_ctx);
                  agx_builder *expected = agx_test_builder(mem_ctx);
                  struct agx_shader_key key = {};
                  key.dev.encoding = encoding;
                  for (agx_builder *b : {actual, expected}) {
                     b->shader->key = &key;
                     agx_index variable = agx_preload(b, agx_register(0, size));
                     agx_index predicate =
                        agx_icmp(b, variable, agx_immediate(guard),
                                 AGX_ICOND_UEQ, false);
                     agx_index inner = agx_temp(b->shader, AGX_SIZE_32);
                     agx_icmpsel_to(b, inner, variable, agx_immediate(target),
                                    wy, wz, AGX_ICOND_UEQ);
                     agx_index out = agx_temp(b->shader, AGX_SIZE_32);
                     if (b == expected && guard == target) {
                        agx_unit_test(b, wz);
                        continue;
                     }
                     if (b == expected)
                        agx_icmpsel_to(b, out, variable, agx_immediate(target),
                                       wy, wz, AGX_ICOND_UEQ);
                     else if (b == expected && !reverse)
                        agx_icmpsel_to(b, out, variable, agx_immediate(guard),
                                       wz, inner, AGX_ICOND_UEQ);
                     else
                        agx_icmpsel_to(b, out, predicate, agx_zero(),
                                       reverse ? wz : inner,
                                       reverse ? inner : wz,
                                       reverse ? AGX_ICOND_UGT : AGX_ICOND_UEQ);
                     agx_unit_test(b, out);
                  }
                  agx_optimize_and_dce(actual->shader);
                  agx_dce(expected->shader, true);
                  ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
               }
            }
         }
      }
   }
}

TEST_F(Optimizer, G17PAbsorbsCompoundSelectGuards)
{
   for (unsigned first = 0; first < 8; ++first) {
      for (unsigned second = 0; second < 8; ++second) {
         agx_builder *actual = agx_test_builder(mem_ctx);
         agx_builder *expected = agx_test_builder(mem_ctx);
         struct agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         for (agx_builder *b : {actual, expected}) {
            b->shader->key = &key;
            agx_index variable = agx_preload(b, wx);
            agx_index predicate = agx_temp(b->shader, AGX_SIZE_16);
            agx_icmp_to(b, predicate, variable, agx_immediate(first),
                        AGX_ICOND_UEQ, false);
            agx_index compound = agx_temp(b->shader, AGX_SIZE_16);
            agx_icmpsel_to(b, compound, variable, agx_immediate(second),
                           agx_immediate(1), predicate, AGX_ICOND_UEQ);
            agx_index inner = agx_temp(b->shader, AGX_SIZE_32);
            agx_icmpsel_to(b, inner, variable, agx_immediate(7), wy, wz,
                           AGX_ICOND_UEQ);
            agx_index out = agx_temp(b->shader, AGX_SIZE_32);
            if (b == expected && (first == 7 || second == 7)) {
               agx_unit_test(b, wz);
               continue;
            }
            if (b == expected)
               agx_icmpsel_to(b, out, variable, agx_immediate(7), wy, wz,
                              AGX_ICOND_UEQ);
            else
               agx_icmpsel_to(b, out, compound, agx_zero(), inner, wz,
                              AGX_ICOND_UEQ);
            agx_unit_test(b, out);
         }
         agx_optimize_and_dce(actual->shader);
         agx_dce(expected->shader, true);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }
}

TEST_F(Optimizer, G17PAbsorbsRangeSelectGuards)
{
   for (enum agx_icond cond :
        {AGX_ICOND_ULT, AGX_ICOND_UGT, AGX_ICOND_SLT, AGX_ICOND_SGT}) {
      for (unsigned target = 0; target < 8; ++target) {
         for (unsigned threshold = 0; threshold < 8; ++threshold) {
            const bool guarded =
               (cond == AGX_ICOND_ULT || cond == AGX_ICOND_SLT)
                  ? target < threshold
                  : target > threshold;
            agx_builder *actual = agx_test_builder(mem_ctx);
            agx_builder *expected = agx_test_builder(mem_ctx);
            struct agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
            for (agx_builder *b : {actual, expected}) {
               b->shader->key = &key;
               agx_index variable = agx_preload(b, wx);
               agx_index inner = agx_temp(b->shader, AGX_SIZE_32);
               agx_icmpsel_to(b, inner, agx_immediate(target), variable, wy, wz,
                              AGX_ICOND_UEQ);
               agx_index out = agx_temp(b->shader, AGX_SIZE_32);
               if (b == expected && guarded) {
                  agx_unit_test(b, wz);
                  continue;
               }
               if (b == expected)
                  agx_icmpsel_to(b, out, variable, agx_immediate(target), wy,
                                 wz, AGX_ICOND_UEQ);
               else
                  agx_icmpsel_to(b, out, variable, agx_immediate(threshold), wz,
                                 inner, cond);
               agx_unit_test(b, out);
            }
            agx_optimize_and_dce(actual->shader);
            agx_dce(expected->shader, true);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }
      }
   }
}

static uint32_t
select_test_run(agx_context *ctx, uint32_t input)
{
   std::vector<uint32_t> values(ctx->alloc);
   auto read = [&](agx_index index) {
      if (index.type == AGX_INDEX_IMMEDIATE)
         return index.value;
      if (index.type == AGX_INDEX_REGISTER)
         return index.value == 2 ? 0x12345678u : 0xabcdef01u;
      return values[index.value];
   };
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_PRELOAD) {
         values[I->dest[0].value] = input;
      } else if (I->op == AGX_OPCODE_ICMPSEL || I->op == AGX_OPCODE_ICMP) {
         uint32_t x = read(I->src[0]), y = read(I->src[1]);
         const bool half =
            I->src[0].size == AGX_SIZE_16 && I->src[1].size == AGX_SIZE_16;
         int64_t sx = half ? (int16_t)x : (int32_t)x;
         int64_t sy = half ? (int16_t)y : (int32_t)y;
         bool result = false;
         switch (I->icond) {
         case AGX_ICOND_UEQ:
         case AGX_ICOND_SEQ:
            result = x == y;
            break;
         case AGX_ICOND_ULT:
            result = x < y;
            break;
         case AGX_ICOND_UGT:
            result = x > y;
            break;
         case AGX_ICOND_SLT:
            result = sx < sy;
            break;
         case AGX_ICOND_SGT:
            result = sx > sy;
            break;
         default:
            ADD_FAILURE();
            break;
         }
         values[I->dest[0].value] = I->op == AGX_OPCODE_ICMP
                                       ? result != I->invert_cond
                                       : read(I->src[result ? 2 : 3]);
      } else if (I->op == AGX_OPCODE_UNIT_TEST) {
         return read(I->src[0]);
      } else {
         ADD_FAILURE() << I->op;
         return 0;
      }
   }
   ADD_FAILURE();
   return 0;
}

TEST_F(Optimizer, G17PRangeSelectImmediateBoundary)
{
   for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
      agx_builder *before = agx_test_builder(mem_ctx);
      agx_builder *after = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      for (agx_builder *b : {before, after}) {
         b->shader->key = &key;
         agx_index variable = agx_preload(b, agx_register(0, size));
         agx_index inner = agx_temp(b->shader, AGX_SIZE_16);
         agx_icmpsel_to(b, inner, variable, agx_immediate(255),
                        agx_immediate(0), agx_immediate(1), AGX_ICOND_UEQ);
         agx_index out = agx_temp(b->shader, AGX_SIZE_16);
         agx_icmpsel_to(b, out, variable, agx_immediate(255),
                        agx_immediate(0), inner, AGX_ICOND_ULT);
         agx_unit_test(b, out);
      }
      agx_optimize_and_dce(after->shader);
      agx_foreach_instr_global(after->shader, I) {
         agx_foreach_src(I, s) {
            if (I->src[s].type == AGX_INDEX_IMMEDIATE) {
               ASSERT_LT(I->src[s].value, 256u);
            }
         }
      }
      for (uint32_t input : {0u, 254u, 255u, 256u, 257u, 65535u})
         ASSERT_EQ(select_test_run(before->shader, input),
                   select_test_run(after->shader, input)) << input;
   }
}

TEST_F(Optimizer, G17PRangeSelectSemantics)
{
   const enum agx_icond conditions[] = {
      AGX_ICOND_UEQ, AGX_ICOND_ULT, AGX_ICOND_UGT,
      AGX_ICOND_SEQ, AGX_ICOND_SLT, AGX_ICOND_SGT,
   };
   for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (enum agx_icond guard : conditions) {
         for (enum agx_icond inner_cond : conditions) {
            for (unsigned threshold : {6u, 0x7fffu, 0x8000u, 0xffffu}) {
               agx_builder *before = agx_test_builder(mem_ctx);
               agx_builder *after = agx_test_builder(mem_ctx);
               struct agx_shader_key key = {};
               key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
               for (agx_builder *b : {before, after}) {
                  b->shader->key = &key;
                  agx_index variable = agx_preload(b, agx_register(0, size));
                  agx_index predicate = agx_temp(b->shader, AGX_SIZE_16);
                  agx_icmp_to(b, predicate, variable, agx_immediate(threshold),
                              guard, false);
                  agx_index compound = agx_temp(b->shader, AGX_SIZE_16);
                  agx_icmpsel_to(b, compound, variable,
                                 agx_immediate(threshold - 2), agx_immediate(1),
                                 predicate, guard);
                  agx_index inner = agx_temp(b->shader, AGX_SIZE_32);
                  agx_icmpsel_to(b, inner, variable, agx_immediate(7), wy, wz,
                                 inner_cond);
                  agx_index out = agx_temp(b->shader, AGX_SIZE_32);
                  agx_icmpsel_to(b, out, compound, agx_zero(), inner, wz,
                                 AGX_ICOND_UEQ);
                  agx_unit_test(b, out);
               }
               agx_optimize_and_dce(after->shader);
               if (threshold == 6 && guard == AGX_ICOND_ULT &&
                   inner_cond == AGX_ICOND_ULT) {
                  unsigned selects = 0;
                  agx_foreach_instr_global(after->shader, I)
                     selects += I->op == AGX_OPCODE_ICMPSEL;
                  ASSERT_EQ(selects, 1u);
               }
               for (uint32_t input = 0; input < 0x10000; ++input)
                  ASSERT_EQ(select_test_run(before->shader, input),
                            select_test_run(after->shader, input))
                     << input;
               if (size == AGX_SIZE_32) {
                  for (uint32_t input : {0x10000u, 0x7fffffffu, 0x80000000u,
                                         0xfffffffeu, 0xffffffffu})
                     ASSERT_EQ(select_test_run(before->shader, input),
                               select_test_run(after->shader, input))
                        << input;
               }
            }
         }
      }
   }
}

TEST_F(Optimizer, G17PFusesConstantValuedSelectPredicates)
{
   for (unsigned yes : {0u, 1u, 255u, 65535u}) {
      for (unsigned no : {0u, 1u, 255u, 65535u}) {
         agx_builder *actual = agx_test_builder(mem_ctx);
         agx_builder *expected = agx_test_builder(mem_ctx);
         struct agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         for (agx_builder *b : {actual, expected}) {
            b->shader->key = &key;
            agx_index variable = agx_preload(b, wx);
            agx_index predicate = agx_temp(b->shader, AGX_SIZE_16);
            agx_icmpsel_to(b, predicate, variable, agx_immediate(7),
                           agx_immediate(yes), agx_immediate(no),
                           AGX_ICOND_ULT);
            agx_index out = agx_temp(b->shader, AGX_SIZE_32);
            if (b == expected && (yes == 0) == (no == 0)) {
               agx_unit_test(b, yes == 0 ? wy : wz);
               continue;
            }
            if (b == expected)
               agx_icmpsel_to(b, out, variable, agx_immediate(7),
                              yes == 0 ? wy : wz, no == 0 ? wy : wz,
                              AGX_ICOND_ULT);
            else
               agx_icmpsel_to(b, out, predicate, agx_zero(), wy, wz,
                              AGX_ICOND_UEQ);
            agx_unit_test(b, out);
         }
         agx_optimize_and_dce(actual->shader);
         agx_dce(expected->shader, true);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }
}

TEST_F(Optimizer, G17POuterInputProvesCompoundSelectGuard)
{
   for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      for (agx_builder *b : {actual, expected}) {
         b->shader->key = &key;
         agx_index variable = agx_preload(b, agx_register(0, size));
         agx_index upper = agx_temp(b->shader, AGX_SIZE_16);
         agx_icmp_to(b, upper, variable, agx_immediate(6), AGX_ICOND_SLT,
                     false);
         agx_index interval = agx_temp(b->shader, AGX_SIZE_16);
         agx_icmpsel_to(b, interval, variable, agx_immediate(4), agx_zero(),
                        upper, AGX_ICOND_SLT);
         agx_index inner = agx_temp(b->shader, AGX_SIZE_32);
         agx_icmpsel_to(b, inner, interval, agx_zero(), wz, wy, AGX_ICOND_UEQ);
         agx_index out = agx_temp(b->shader, AGX_SIZE_32);
         if (b == expected)
            agx_icmpsel_to(b, out, variable, agx_immediate(5), wy, wz,
                           AGX_ICOND_UEQ);
         else
            agx_icmpsel_to(b, out, variable, agx_immediate(5), wz, inner,
                           AGX_ICOND_SLT);
         agx_unit_test(b, out);
      }
      agx_optimize_and_dce(actual->shader);
      agx_dce(expected->shader, true);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(Optimizer, G17PSelectGuardImmediateBoundary)
{
   for (auto encoding : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
         for (unsigned threshold : {254u, 255u}) {
            agx_builder *b = agx_test_builder(mem_ctx);
            struct agx_shader_key key = {};
            key.dev.encoding = encoding;
            b->shader->key = &key;
            agx_index variable = agx_preload(b, agx_register(0, size));
            agx_index predicate = agx_icmp(
               b, variable, agx_immediate(threshold), AGX_ICOND_UGT, false);
            agx_index out = agx_temp(b->shader, AGX_SIZE_16);
            agx_icmpsel_to(b, out, variable, agx_immediate(threshold),
                           predicate, agx_zero(), AGX_ICOND_UGT);
            agx_unit_test(b, out);
            agx_optimize_and_dce(b->shader);
            agx_foreach_instr_global(b->shader, I) {
               agx_foreach_src(I, s) {
                  if (I->src[s].type == AGX_INDEX_IMMEDIATE) {
                     EXPECT_LT(I->src[s].value, 0x100u);
                  }
               }
            }
            for (uint32_t input = threshold - 1; input <= threshold + 2; ++input)
               EXPECT_EQ(select_test_run(b->shader, input), input > threshold);
         }
      }
   }
}

TEST_F(Optimizer, AGX3CSelectGuardFoldsAndPacksToBinary)
{
   const struct {
      enum agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_CHIP_G17S, false},
      {AGX_CHIP_G18G, true},
   };

   for (const auto &t : targets) {
      for (unsigned guard : {3u, 5u}) {
         agx_builder *b = agx_test_builder(mem_ctx);
         struct agx_shader_key key = {};
         struct agx_shader_info info = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
         key.dev.chip = t.chip;
         key.dev.emit_agx3d = t.emit_agx3d;
         b->shader->key = &key;
         b->shader->out = &info;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->nir = rzalloc(mem_ctx, nir_shader);
         b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

         agx_index variable = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index tval = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index fval = agx_preload(b, agx_register(4, AGX_SIZE_32));
         agx_index predicate =
            agx_icmp(b, variable, agx_immediate(guard), AGX_ICOND_UEQ, false);
         agx_index inner = agx_temp(b->shader, AGX_SIZE_32);
         agx_icmpsel_to(b, inner, variable, agx_immediate(3), tval, fval,
                        AGX_ICOND_UEQ);
         agx_index out = agx_temp(b->shader, AGX_SIZE_32);
         agx_icmpsel_to(b, out, predicate, agx_zero(), inner, fval,
                        AGX_ICOND_UEQ);
         agx_device_store(b, out, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                          AGX_FORMAT_I32, 1, 0, false);
         agx_stop(b);

         agx_optimize_and_dce(b->shader);

         unsigned icmpsel_count = 0;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_ICMPSEL)
               icmpsel_count++;
         }
         EXPECT_EQ(icmpsel_count, guard == 3u ? 0u : 1u);

         agx_ra(b->shader);
         ASSERT_FALSE(b->shader->ra_failed);
         agx_lower_pseudo(b->shader);

         struct util_dynarray binary;
         util_dynarray_init(&binary, mem_ctx);
         EXPECT_TRUE(agx3_pack_binary(b->shader, &binary));
         EXPECT_GT(binary.size, 0u);
      }
   }
}

/* A compare or select of two immediates folds to a constant on every AGX3
 * encoding. When that constant feeds an iadd that already has an immediate
 * operand, it has to stay in its register, because no AGX3 packer encodes an
 * iadd of two immediates. The sign extension `iadd d32, h16, #0` of a folded
 * compare is the shape robustness2's null-descriptor vertex fetches reached
 * on M5 Max. */
TEST_F(Optimizer, AGX3FoldedCompareFeedingIaddPacksToBinary)
{
   const struct {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };

   for (const auto &t : targets) {
      for (bool via_select : {false, true}) {
         for (unsigned lhs : {1u, 5u}) {
            agx_builder *b = agx_test_builder(mem_ctx);
            struct agx_shader_key key = {};
            struct agx_shader_info info = {};
            key.dev.encoding = t.encoding;
            key.dev.chip = t.chip;
            key.dev.emit_agx3d = t.emit_agx3d;
            b->shader->key = &key;
            b->shader->out = &info;
            b->shader->stage = MESA_SHADER_COMPUTE;
            b->shader->nir = rzalloc(mem_ctx, nir_shader);
            b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

            agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
            if (via_select) {
               agx_index chosen = agx_temp(b->shader, AGX_SIZE_32);
               agx_icmpsel_to(b, chosen, agx_immediate(lhs), agx_immediate(3),
                              agx_immediate(7), agx_immediate(9),
                              AGX_ICOND_UGT);
               agx_iadd_to(b, sum, chosen, agx_immediate(4), 0);
            } else {
               agx_index cmp = agx_temp(b->shader, AGX_SIZE_16);
               agx_icmp_to(b, cmp, agx_immediate(lhs), agx_immediate(3),
                           AGX_ICOND_UGT, false);
               agx_iadd_to(b, sum, cmp, agx_immediate(0), 0);
            }
            agx_device_store(b, sum, agx_uniform(0, AGX_SIZE_64),
                             agx_immediate(0), AGX_FORMAT_I32, 1, 0, false);
            agx_stop(b);

            agx_optimize_and_dce(b->shader);

            unsigned compares = 0, iadds = 0;
            agx_foreach_instr_global(b->shader, I) {
               if (I->op == AGX_OPCODE_ICMP || I->op == AGX_OPCODE_ICMPSEL)
                  compares++;
               if (I->op == AGX_OPCODE_IADD) {
                  iadds++;
                  EXPECT_FALSE(I->src[0].type == AGX_INDEX_IMMEDIATE &&
                               I->src[1].type == AGX_INDEX_IMMEDIATE)
                     << "chip " << t.chip << " select " << via_select;
               }
            }
            EXPECT_EQ(compares, 0u);
            EXPECT_EQ(iadds, 1u);

            agx_ra(b->shader);
            ASSERT_FALSE(b->shader->ra_failed);
            agx_lower_pseudo(b->shader);

            struct util_dynarray binary;
            util_dynarray_init(&binary, mem_ctx);
            EXPECT_TRUE(agx3_pack_binary(b->shader, &binary))
               << "chip " << t.chip << " select " << via_select << " lhs "
               << lhs;
            EXPECT_GT(binary.size, 0u);
         }
      }
   }
}

TEST_F(Optimizer, G17PCompoundInnerGuardSemantics)
{
   const enum agx_icond conditions[] = {
      AGX_ICOND_UEQ, AGX_ICOND_ULT, AGX_ICOND_UGT,
      AGX_ICOND_SEQ, AGX_ICOND_SLT, AGX_ICOND_SGT,
   };
   for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (enum agx_icond guard : conditions) {
         for (enum agx_icond inner_cond : conditions) {
            for (unsigned threshold : {6u, 0x7fffu, 0x8000u, 0xffffu}) {
               agx_builder *before = agx_test_builder(mem_ctx);
               agx_builder *after = agx_test_builder(mem_ctx);
               struct agx_shader_key key = {};
               key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
               for (agx_builder *b : {before, after}) {
                  b->shader->key = &key;
                  agx_index variable = agx_preload(b, agx_register(0, size));
                  agx_index predicate = agx_temp(b->shader, AGX_SIZE_16);
                  agx_icmp_to(b, predicate, variable, agx_immediate(threshold),
                              inner_cond, false);
                  agx_index compound = agx_temp(b->shader, AGX_SIZE_16);
                  agx_icmpsel_to(b, compound, variable,
                                 agx_immediate(threshold - 2), agx_zero(),
                                 predicate, inner_cond);
                  agx_index inner = agx_temp(b->shader, AGX_SIZE_32);
                  agx_icmpsel_to(b, inner, compound, agx_zero(), wz, wy,
                                 AGX_ICOND_UEQ);
                  agx_index out = agx_temp(b->shader, AGX_SIZE_32);
                  agx_icmpsel_to(b, out, variable, agx_immediate(7), wz, inner,
                                 guard);
                  agx_unit_test(b, out);
               }
               agx_optimize_and_dce(after->shader);
               for (uint32_t input = 0; input < 0x10000; ++input)
                  ASSERT_EQ(select_test_run(before->shader, input),
                            select_test_run(after->shader, input))
                     << input;
               if (size == AGX_SIZE_32) {
                  for (uint32_t input : {0x10000u, 0x7fffffffu, 0x80000000u,
                                         0xfffffffeu, 0xffffffffu})
                     ASSERT_EQ(select_test_run(before->shader, input),
                               select_test_run(after->shader, input))
                        << input;
               }
            }
         }
      }
   }
}

TEST_F(Optimizer, Agx3bFoldsUnmodifiedHalfGprIntoFfma)
{
   struct Case {
      const char *name;
      enum agx_isa_encoding enc;
      bool emit_agx3d;
      enum agx_opcode op;
      bool saturate;
      bool src_neg;
      bool has_imm;
      bool has_uniform;
      bool expect_folded;
   };
   const Case cases[] = {
      {"agx3b_ffma_plain", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FFMA,
       false, false, false, false, true},
      {"agx3b_fadd_plain", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FADD,
       false, false, false, false, true},
      {"agx3b_fmul_half", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FMUL,
       false, false, false, false, true},
      {"agx3b_ffma_saturate_blocked", AGX_ISA_ENCODING_AGX3B, false,
       AGX_OPCODE_FFMA, true, false, false, false, false},
      {"agx3b_ffma_neg_blocked", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FFMA,
       false, true, false, false, false},
      {"agx3b_ffma_imm_blocked", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FFMA,
       false, false, true, false, false},
      {"agx3b_ffma_uniform_half", AGX_ISA_ENCODING_AGX3B, false,
       AGX_OPCODE_FFMA, false, false, false, true, true},
      {"g18g_ffma_blocked", AGX_ISA_ENCODING_AGX3C, true, AGX_OPCODE_FFMA,
       false, false, false, false, false},
   };

   for (const Case &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.enc;
      key.dev.emit_agx3d = c.emit_agx3d;
      b->shader->key = &key;

      agx_index half = agx_preload(b, hx);
      agx_index widened = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, widened, half);

      agx_index s0 = widened;
      if (c.src_neg)
         s0 = agx_neg(s0);
      agx_index s1 = c.has_imm       ? agx_immediate_f(1.0f)
                     : c.has_uniform ? agx_uniform(0, AGX_SIZE_32)
                                     : agx_preload(b, wy);
      agx_index s2 = agx_preload(b, wz);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);

      agx_instr *I;
      if (c.op == AGX_OPCODE_FADD)
         I = agx_fadd_to(b, out, s0, s1);
      else if (c.op == AGX_OPCODE_FMUL)
         I = agx_fmul_to(b, out, s0, s1);
      else
         I = agx_ffma_to(b, out, s0, s1, s2);
      I->saturate = c.saturate;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_EQ(I->src[0].size, c.expect_folded ? AGX_SIZE_16 : AGX_SIZE_32)
         << c.name;
   }
}

/* A constant index folds into a device load only while the index at its
 * scale plus the load's byte displacement is still a signed 16-bit offset.
 */
static enum agx_index_type
device_load_index_type(void *mem_ctx, uint32_t index, int16_t displacement)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   b->shader->key = &key;

   agx_index idx = agx_mov_imm(b, 32, index);
   agx_index out = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *load = agx_device_load_to(b, out, agx_register(0, AGX_SIZE_64),
                                        idx, AGX_FORMAT_I32, 1, 0, false);
   load->memory_byte_offset = displacement;
   agx_unit_test(b, out);

   agx_optimizer_forward(b->shader);
   return load->src[1].type;
}

TEST_F(Optimizer, DeviceLoadImmediateIndexKeepsItsDisplacementEncodable)
{
   /* 32764 + (8 << 2) = 32796 does not fit, so the index stays a register. */
   EXPECT_EQ(device_load_index_type(mem_ctx, 8, 32764), AGX_INDEX_NORMAL);
   EXPECT_EQ(device_load_index_type(mem_ctx, 8, -32768), AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(device_load_index_type(mem_ctx, 0, 32764), AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(device_load_index_type(mem_ctx, 8, 0), AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(device_load_index_type(mem_ctx, 8, 32735), AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(device_load_index_type(mem_ctx, 8, 32736), AGX_INDEX_NORMAL);
}

TEST_F(Optimizer, Agx3bFoldsUnmodifiedHalfGprIntoFadd)
{
   struct Case {
      const char *name;
      enum agx_isa_encoding enc;
      bool emit_agx3d;
      enum agx_opcode op;
      bool half_second;
      bool both_half;
      bool saturate;
      bool src_neg;
      bool has_imm;
      bool has_uniform;
      bool expect_folded;
   };
   const Case cases[] = {
      {"agx3b_fadd_half_first", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FADD,
       false, false, false, false, false, false, true},
      {"agx3b_fadd_half_second", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FADD,
       true, false, false, false, false, false, true},
      {"agx3b_fadd_both_half_keeps_one_wide", AGX_ISA_ENCODING_AGX3B, false,
       AGX_OPCODE_FADD, false, true, false, false, false, false, true},
      {"agx3b_fadd_saturate_blocked", AGX_ISA_ENCODING_AGX3B, false,
       AGX_OPCODE_FADD, false, false, true, false, false, false, false},
      {"agx3b_fadd_neg_blocked", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FADD,
       false, false, false, true, false, false, false},
      {"agx3b_fadd_imm_blocked", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FADD,
       false, false, false, false, true, false, false},
      {"agx3b_fadd_uniform_blocked", AGX_ISA_ENCODING_AGX3B, false,
       AGX_OPCODE_FADD, false, false, false, false, false, true, false},
      {"agx3b_fmul_half", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FMUL,
       false, false, false, false, false, false, true},
      {"g18g_fadd_blocked", AGX_ISA_ENCODING_AGX3C, true, AGX_OPCODE_FADD,
       false, false, false, false, false, false, false},
   };

   for (const Case &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.enc;
      key.dev.emit_agx3d = c.emit_agx3d;
      b->shader->key = &key;

      agx_index half0 = agx_preload(b, hx);
      agx_index w0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, w0, half0);
      if (c.src_neg)
         w0 = agx_neg(w0);

      agx_index other;
      if (c.both_half) {
         agx_index half1 = agx_preload(b, hy);
         other = agx_temp(b->shader, AGX_SIZE_32);
         agx_fmov_to(b, other, half1);
      } else if (c.has_imm) {
         other = agx_immediate_f(1.0f);
      } else if (c.has_uniform) {
         other = agx_uniform(0, AGX_SIZE_32);
      } else {
         other = agx_preload(b, wy);
      }

      agx_index s0 = c.half_second ? other : w0;
      agx_index s1 = c.half_second ? w0 : other;
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = c.op == AGX_OPCODE_FADD ? agx_fadd_to(b, out, s0, s1)
                                             : agx_fmul_to(b, out, s0, s1);
      I->saturate = c.saturate;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      const unsigned idx = c.half_second ? 1 : 0;
      EXPECT_EQ(I->src[idx].size, c.expect_folded ? AGX_SIZE_16 : AGX_SIZE_32)
         << c.name;
      if (c.both_half)
         EXPECT_EQ(I->src[1 - idx].size, AGX_SIZE_32) << c.name;
   }
}

/* Folding a half into an AGX3B f32 add leaves the other operand as the add's
 * one word source. Compacting constants afterwards must not narrow it, or the
 * add reads two halves, which no AGX3B form encodes: `float(h) + 5.15625`,
 * whose constant is exact in f16, failed dEQP-GLES3 random shaders. */
TEST_F(Optimizer, Agx3bHalfFaddKeepsOneWordSourceThroughCompaction)
{
   for (bool constant_first : {false, true}) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;

      agx_index half = agx_preload(b, hx);
      agx_index wide = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, wide, half);
      agx_index c = agx_mov_imm(b, 32, fui(5.15625));
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = constant_first ? agx_fadd_to(b, out, c, wide)
                                    : agx_fadd_to(b, out, wide, c);
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);
      agx_opt_compact_constants(b->shader);

      unsigned halves = 0;
      for (unsigned s = 0; s < 2; ++s)
         halves += I->src[s].size == AGX_SIZE_16;
      EXPECT_EQ(I->src[constant_first ? 1 : 0].size, AGX_SIZE_16)
         << constant_first;
      EXPECT_EQ(halves, 1u) << constant_first;
   }
}


TEST_F(Optimizer, Agx3bFoldsZeroExtendedHalfIntoIadd)
{
   struct Case {
      const char *name;
      enum agx_isa_encoding enc;
      bool emit_agx3d;
      bool both_half;
      bool neg0;
      bool neg1;
      bool saturate;
      unsigned shift;
      bool expect_fold0;
      bool expect_fold1;
   };
   const Case cases[] = {
      {"u16_plus_u16", AGX_ISA_ENCODING_AGX3B, false, true, false, false,
       false, 0, true, true},
      {"u16_minus_u16", AGX_ISA_ENCODING_AGX3B, false, true, false, true,
       false, 0, true, true},
      {"u16_plus_u32", AGX_ISA_ENCODING_AGX3B, false, false, false, false,
       false, 0, true, false},
      {"u16_minus_u32", AGX_ISA_ENCODING_AGX3B, false, false, false, true,
       false, 0, true, false},
      {"u32_minus_u16", AGX_ISA_ENCODING_AGX3B, false, false, true, false,
       false, 0, true, false},
      {"both_neg_blocked", AGX_ISA_ENCODING_AGX3B, false, true, true, true,
       false, 0, false, false},
      {"saturate_blocked", AGX_ISA_ENCODING_AGX3B, false, true, false, false,
       true, 0, false, false},
      {"shifted_blocked", AGX_ISA_ENCODING_AGX3B, false, true, false, false,
       false, 2, false, false},
      {"g18g_blocked", AGX_ISA_ENCODING_AGX3C, true, true, false, false,
       false, 0, false, false},
   };

   for (const Case &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.enc;
      key.dev.emit_agx3d = c.emit_agx3d;
      b->shader->key = &key;

      agx_index h0 = agx_preload(b, hx);
      agx_index w0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, w0, h0);
      agx_index s0 = c.neg0 ? agx_neg(w0) : w0;

      agx_index s1;
      if (c.both_half) {
         agx_index h1 = agx_preload(b, hy);
         agx_index w1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_mov_to(b, w1, h1);
         s1 = c.neg1 ? agx_neg(w1) : w1;
      } else {
         agx_index w1 = agx_preload(b, wy);
         s1 = c.neg1 ? agx_neg(w1) : w1;
      }

      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_iadd_to(b, out, s0, s1, c.shift);
      I->saturate = c.saturate;
      agx_unit_test(b, out);

      agx_optimize_and_dce(b->shader);

      EXPECT_EQ(I->src[0].size, c.expect_fold0 ? AGX_SIZE_16 : AGX_SIZE_32)
         << c.name;
      EXPECT_EQ(I->src[0].abs, c.expect_fold0) << c.name;
      EXPECT_EQ(I->src[0].neg, c.neg0) << c.name;
      EXPECT_EQ(I->src[1].size, c.expect_fold1 ? AGX_SIZE_16 : AGX_SIZE_32)
         << c.name;
      EXPECT_EQ(I->src[1].abs, c.expect_fold1) << c.name;
      EXPECT_EQ(I->src[1].neg, c.neg1) << c.name;
   }
}

TEST_F(Optimizer, AGX3BFoldsAlignedUniformDeviceLoadBase)
{
   struct load_case {
      const char *name;
      mesa_shader_stage stage;
      enum agx_format fmt;
      enum agx_size dst_size;
      unsigned channels;
      unsigned mask;
      bool packed;
      bool coherent;
      bool internal;
      bool secondary;
      bool preamble;
      unsigned base_u;
      bool expect_fold;
   };

   const load_case cases[] = {
      /* Compute I8 scalar (16/32) & packed (partial/full), aligned low uniform -> fold */
      {"compute-i8-scalar", MESA_SHADER_COMPUTE, AGX_FORMAT_I8, AGX_SIZE_32, 1,
       0x1, false, false, false, false, false, 4u, true},
      {"compute-i8-scalar16", MESA_SHADER_COMPUTE, AGX_FORMAT_I8, AGX_SIZE_16, 1,
       0x1, false, false, false, false, false, 252u, true},
      {"compute-i8-packed", MESA_SHADER_COMPUTE, AGX_FORMAT_I8, AGX_SIZE_32, 1,
       0xf, true, false, false, false, false, 8u, true},
      {"compute-i8-packed-partial", MESA_SHADER_COMPUTE, AGX_FORMAT_I8, AGX_SIZE_32, 1,
       0x3, true, false, false, false, false, 252u, true},
      /* Compute I16/F16/I32 scalar & vector masks -> fold */
      {"compute-i16-scalar", MESA_SHADER_COMPUTE, AGX_FORMAT_I16, AGX_SIZE_16,
       1, 0x1, false, false, false, false, false, 4u, true},
      {"compute-i16-vec4", MESA_SHADER_COMPUTE, AGX_FORMAT_I16, AGX_SIZE_16, 4,
       0xf, false, false, false, false, false, 8u, true},
      {"compute-f16-scalar", MESA_SHADER_COMPUTE, AGX_FORMAT_F16, AGX_SIZE_16,
       1, 0x1, false, false, false, false, false, 4u, true},
      {"compute-f16-vec4", MESA_SHADER_COMPUTE, AGX_FORMAT_F16, AGX_SIZE_16, 4,
       0xf, false, false, false, false, false, 252u, true},
      {"compute-f16-vec4-32", MESA_SHADER_COMPUTE, AGX_FORMAT_F16, AGX_SIZE_32, 4,
       0xf, false, false, false, false, false, 16u, true},
      {"compute-i32-scalar", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32,
       1, 0x1, false, false, false, false, false, 4u, true},
      {"compute-i32-vec4", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 4,
       0xf, false, false, false, false, false, 8u, true},
      /* High uniform file 256..508 -> fold; >=512 or unaligned -> refuse */
      {"unaligned-u2", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 1,
       0x1, false, false, false, false, false, 2u, false},
      {"unaligned-f16-u2", MESA_SHADER_COMPUTE, AGX_FORMAT_F16, AGX_SIZE_16, 1,
       0x1, false, false, false, false, false, 2u, false},
      {"high-file-u256", MESA_SHADER_COMPUTE, AGX_FORMAT_I16, AGX_SIZE_16, 4,
       0xf, false, false, false, false, false, 256u, true},
      {"high-file-u508", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 1,
       0x1, false, false, false, false, false, 508u, true},
      /* Graphics stages also fold aligned uniform device load bases */
      {"vertex-i32", MESA_SHADER_VERTEX, AGX_FORMAT_I32, AGX_SIZE_32, 1, 0x1,
       false, false, false, false, false, 4u, true},
      {"fragment-i32", MESA_SHADER_FRAGMENT, AGX_FORMAT_I32, AGX_SIZE_32, 1,
       0x1, false, false, false, false, false, 4u, true},
      /* Coherent, internal, secondary, preamble, invalid shape -> refuse */
      {"coherent-i32", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 1,
       0x1, false, true, false, false, false, 4u, false},
      {"internal-i32", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 1,
       0x1, false, false, true, false, false, 4u, false},
      {"secondary-i32", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 1,
       0x1, false, false, false, true, false, 4u, false},
      {"preamble-i32", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 1,
       0x1, false, false, false, false, true, 4u, false},
      {"dest-64bit", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_64, 1, 0x1,
       false, false, false, false, false, 4u, false},
      {"packed-i32", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_32, 1, 0xf,
       true, false, false, false, false, 4u, false},
      {"i32-dst16", MESA_SHADER_COMPUTE, AGX_FORMAT_I32, AGX_SIZE_16, 1, 0x1,
       false, false, false, false, false, 4u, false},
      {"mask-exceeds-ch", MESA_SHADER_COMPUTE, AGX_FORMAT_F16, AGX_SIZE_16, 1,
       0xf, false, false, false, false, false, 4u, false},
   };

   for (const load_case &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.secondary = c.secondary;
      b->shader->key = &key;
      b->shader->stage = c.stage;
      b->shader->is_preamble = c.preamble;
      b->shader->nir = rzalloc(mem_ctx, nir_shader);
      b->shader->nir->info.stage = c.stage;
      b->shader->nir->info.internal = c.internal;

      agx_index base = agx_temp(b->shader, AGX_SIZE_64);
      agx_instr *col = agx_collect_to(b, base, 2);
      col->src[0] = agx_uniform(c.base_u, AGX_SIZE_32);
      col->src[1] = agx_uniform(c.base_u + 2, AGX_SIZE_32);

      agx_index dst = agx_vec_temp(b->shader, c.dst_size, c.channels);
      agx_instr *ld =
         agx_device_load_to(b, dst, base, wx, c.fmt, c.mask, 0, false);
      ld->memory_is_packed = c.packed;
      ld->coherent = c.coherent;
      agx_unit_test(b, dst);

      agx_optimize_and_dce(b->shader);

      if (c.expect_fold) {
         EXPECT_EQ(ld->src[0].type, AGX_INDEX_UNIFORM) << c.name;
         EXPECT_EQ(ld->src[0].value, c.base_u) << c.name;
         EXPECT_EQ(ld->src[0].size, AGX_SIZE_64) << c.name;
      } else {
         EXPECT_EQ(ld->src[0].type, AGX_INDEX_NORMAL) << c.name;
      }
   }
}

TEST_F(Optimizer, FoldXorBoolInvertIntoCompare)
{
   CASE16(
      {
         agx_index cmp = agx_temp(b->shader, AGX_SIZE_16);
         agx_fcmp_to(b, cmp, wx, wy, AGX_FCOND_GE, false);
         agx_xor_to(b, out, cmp, agx_immediate(1));
      },
      agx_fcmp_to(b, out, wx, wy, AGX_FCOND_GE, true));

   CASE16(
      {
         agx_index cmp = agx_temp(b->shader, AGX_SIZE_16);
         agx_fcmp_to(b, cmp, wx, wy, AGX_FCOND_LT, true);
         agx_xor_to(b, out, cmp, agx_immediate(1));
      },
      agx_fcmp_to(b, out, wx, wy, AGX_FCOND_LT, false));

   CASE16(
      {
         agx_index cmp = agx_temp(b->shader, AGX_SIZE_16);
         agx_icmp_to(b, cmp, wx, wy, AGX_ICOND_UEQ, false);
         agx_xor_to(b, out, cmp, agx_immediate(1));
      },
      agx_icmp_to(b, out, wx, wy, AGX_ICOND_UEQ, true));

   CASE16(
      {
         agx_index cmp = agx_temp(b->shader, AGX_SIZE_16);
         agx_icmp_to(b, cmp, wx, wy, AGX_ICOND_ULT, true);
         agx_xor_to(b, out, agx_immediate(1), cmp);
      },
      agx_icmp_to(b, out, wx, wy, AGX_ICOND_ULT, false));

   /* Multi-use compare must stay untouched so the other user keeps its sense. */
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_index cmp = agx_temp(b->shader, AGX_SIZE_16);
   agx_fcmp_to(b, cmp, wx, wy, AGX_FCOND_GE, false);
   agx_index inv = agx_temp(b->shader, AGX_SIZE_16);
   agx_xor_to(b, inv, cmp, agx_immediate(1));
   agx_unit_test(b, cmp);
   agx_unit_test(b, inv);
   agx_optimize_and_dce(b->shader);

   unsigned fcmps = 0, xors = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FCMP) {
         fcmps++;
         EXPECT_FALSE(I->invert_cond);
      } else if (I->op == AGX_OPCODE_BITOP &&
                 I->truth_table == UTIL_LUT2(a ^ b)) {
         xors++;
      }
   }
   EXPECT_EQ(fcmps, 1u);
   EXPECT_EQ(xors, 1u);
}

TEST_F(Optimizer, PackFourWayBoolOrBranch)
{
   for (bool invert : {false, true}) {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_block *entry = agx_start_block(b->shader);
      agx_block *target = agx_test_block(b->shader);
      agx_block_add_successor(entry, target);

      agx_index c0 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index c1 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index c2 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index c3 = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmp_to(b, c0, wx, wy, AGX_ICOND_UEQ, false);
      agx_icmp_to(b, c1, wx, wz, AGX_ICOND_UEQ, false);
      agx_icmp_to(b, c2, wy, wz, AGX_ICOND_UEQ, false);
      agx_fcmp_to(b, c3, wx, wy, AGX_FCOND_GE, true);

      agx_index or01 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index or012 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index any = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmpsel_to(b, or01, c0, agx_zero(), c1, agx_immediate(1),
                     AGX_ICOND_UEQ);
      agx_icmpsel_to(b, or012, or01, agx_zero(), c2, agx_immediate(1),
                     AGX_ICOND_UEQ);
      agx_icmpsel_to(b, any, c3, agx_zero(), or012, agx_immediate(1),
                     AGX_ICOND_UEQ);
      agx_instr *br =
         agx_if_icmp(b, any, agx_zero(), 1, AGX_ICOND_UEQ, invert, target);

      agx_opt_pack_bool_or_branch(b->shader);

      unsigned icmpsels = 0, collects = 0, ors32 = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_ICMPSEL)
            icmpsels++;
         else if (I->op == AGX_OPCODE_COLLECT)
            collects++;
         else if (I->op == AGX_OPCODE_BITOP &&
                  I->truth_table == UTIL_LUT2(a | b) &&
                  I->dest[0].size == AGX_SIZE_32)
            ors32++;
      }
      EXPECT_EQ(icmpsels, 0u);
      EXPECT_EQ(collects, 2u);
      EXPECT_EQ(ors32, 1u);
      EXPECT_EQ(br->src[0].size, AGX_SIZE_32);
      EXPECT_EQ(br->invert_cond, invert);
   }

   /* When leaves stay live into nested branches, rewrite the serial icmpsel
    * chain into a balanced 16-bit bitwise OR tree without collects. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_block *entry = agx_start_block(b->shader);
      agx_block *target = agx_test_block(b->shader);
      agx_block_add_successor(entry, target);

      agx_index c0 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index c1 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index c2 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index c3 = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmp_to(b, c0, wx, wy, AGX_ICOND_UEQ, false);
      agx_icmp_to(b, c1, wx, wz, AGX_ICOND_UEQ, false);
      agx_icmp_to(b, c2, wy, wz, AGX_ICOND_UEQ, false);
      agx_fcmp_to(b, c3, wx, wy, AGX_FCOND_GE, true);

      agx_index or01 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index or012 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index any = agx_temp(b->shader, AGX_SIZE_16);
      agx_icmpsel_to(b, or01, c0, agx_zero(), c1, agx_immediate(1),
                     AGX_ICOND_UEQ);
      agx_icmpsel_to(b, or012, or01, agx_zero(), c2, agx_immediate(1),
                     AGX_ICOND_UEQ);
      agx_icmpsel_to(b, any, c3, agx_zero(), or012, agx_immediate(1),
                     AGX_ICOND_UEQ);
      agx_unit_test(b, c0);
      agx_instr *br =
         agx_if_icmp(b, any, agx_zero(), 1, AGX_ICOND_UEQ, true, target);

      agx_opt_pack_bool_or_branch(b->shader);

      unsigned icmpsels = 0, collects = 0, ors16 = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_ICMPSEL)
            icmpsels++;
         else if (I->op == AGX_OPCODE_COLLECT)
            collects++;
         else if (I->op == AGX_OPCODE_BITOP &&
                  I->truth_table == UTIL_LUT2(a | b) &&
                  I->dest[0].size == AGX_SIZE_16)
            ors16++;
      }
      EXPECT_EQ(icmpsels, 0u);
      EXPECT_EQ(collects, 0u);
      EXPECT_EQ(ors16, 3u);
      EXPECT_EQ(br->src[0].size, AGX_SIZE_16);
   }

   /* An intermediate OR node with an extra user must not be folded away. */
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_block *entry = agx_start_block(b->shader);
   agx_block *target = agx_test_block(b->shader);
   agx_block_add_successor(entry, target);

   agx_index c0 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index c1 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index c2 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index c3 = agx_temp(b->shader, AGX_SIZE_16);
   agx_icmp_to(b, c0, wx, wy, AGX_ICOND_UEQ, false);
   agx_icmp_to(b, c1, wx, wz, AGX_ICOND_UEQ, false);
   agx_icmp_to(b, c2, wy, wz, AGX_ICOND_UEQ, false);
   agx_fcmp_to(b, c3, wx, wy, AGX_FCOND_GE, true);
   agx_index or01 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index or012 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index any = agx_temp(b->shader, AGX_SIZE_16);
   agx_icmpsel_to(b, or01, c0, agx_zero(), c1, agx_immediate(1),
                  AGX_ICOND_UEQ);
   agx_icmpsel_to(b, or012, or01, agx_zero(), c2, agx_immediate(1),
                  AGX_ICOND_UEQ);
   agx_icmpsel_to(b, any, c3, agx_zero(), or012, agx_immediate(1),
                  AGX_ICOND_UEQ);
   agx_unit_test(b, or01);
   agx_instr *br =
      agx_if_icmp(b, any, agx_zero(), 1, AGX_ICOND_UEQ, true, target);

   agx_opt_pack_bool_or_branch(b->shader);

   EXPECT_EQ(br->src[0].size, AGX_SIZE_16);
}

static unsigned
count_ops_in_block(const agx_block *blk, enum agx_opcode op)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == op)
         n++;
   }
   return n;
}

TEST_F(Optimizer, SinkColdCompareIntoSinglePredSucc)
{
   /* Positive: FCMP in entry used only inside then (and a nested block under
    * then) sinks to the head of then; another FCMP used in entry or in merge
    * stays in entry. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_blk = agx_test_block(b->shader);
      agx_block *nested = agx_test_block(b->shader);
      agx_block *merge = agx_test_block(b->shader);

      agx_block_add_successor(entry, then_blk);
      agx_block_add_successor(entry, merge);
      agx_block_add_successor(then_blk, nested);
      agx_block_add_successor(then_blk, merge);
      agx_block_add_successor(nested, merge);

      b->cursor = agx_after_block(entry);
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index y = agx_temp(b->shader, AGX_SIZE_32);
      agx_index z = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, x, wx);
      agx_mov_to(b, y, wy);
      agx_mov_to(b, z, wz);
      agx_index cold_direct = agx_fcmp(b, x, y, AGX_FCOND_GE, false);
      agx_index cold_nested = agx_icmp(b, x, z, AGX_ICOND_UEQ, true);
      agx_index hot_use = agx_fcmp(b, y, z, AGX_FCOND_LT, false);
      agx_index merge_use = agx_fcmp(b, x, z, AGX_FCOND_GT, false);
      agx_unit_test(b, hot_use);
      agx_if_icmp(b, wx, agx_zero(), 1, AGX_ICOND_UEQ, true, merge);

      b->cursor = agx_after_block(then_blk);
      agx_unit_test(b, cold_direct);
      agx_if_icmp(b, wy, agx_zero(), 1, AGX_ICOND_UEQ, true, merge);

      b->cursor = agx_after_block(nested);
      agx_unit_test(b, cold_nested);

      b->cursor = agx_after_block(merge);
      agx_unit_test(b, merge_use);

      agx_opt_sink_cold_cmp(b->shader);

      EXPECT_EQ(count_ops_in_block(entry, AGX_OPCODE_FCMP), 2u);
      EXPECT_EQ(count_ops_in_block(entry, AGX_OPCODE_ICMP), 0u);
      EXPECT_EQ(count_ops_in_block(then_blk, AGX_OPCODE_FCMP), 1u);
      EXPECT_EQ(count_ops_in_block(then_blk, AGX_OPCODE_ICMP), 1u);
   }

   /* Negative: must not sink into a loop header or a multi-predecessor block. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_block *entry = agx_start_block(b->shader);
      agx_block *loop_hdr = agx_test_block(b->shader);
      agx_block *exit_blk = agx_test_block(b->shader);
      loop_hdr->loop_header = true;

      agx_block_add_successor(entry, loop_hdr);
      agx_block_add_successor(entry, exit_blk);
      agx_block_add_successor(loop_hdr, exit_blk);

      b->cursor = agx_after_block(entry);
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index y = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, x, wx);
      agx_mov_to(b, y, wy);
      agx_index cmp = agx_fcmp(b, x, y, AGX_FCOND_GE, false);
      agx_if_icmp(b, wx, agx_zero(), 1, AGX_ICOND_UEQ, true, exit_blk);

      b->cursor = agx_after_block(loop_hdr);
      agx_unit_test(b, cmp);

      agx_opt_sink_cold_cmp(b->shader);

      EXPECT_EQ(count_ops_in_block(entry, AGX_OPCODE_FCMP), 1u);
      EXPECT_EQ(count_ops_in_block(loop_hdr, AGX_OPCODE_FCMP), 0u);
   }

   /* Negative: a compare reading a pre-coloured register must not sink, since
    * the register could be overwritten before the successor runs. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_blk = agx_test_block(b->shader);
      agx_block *merge = agx_test_block(b->shader);

      agx_block_add_successor(entry, then_blk);
      agx_block_add_successor(entry, merge);
      agx_block_add_successor(then_blk, merge);

      b->cursor = agx_after_block(entry);
      agx_index cmp = agx_fcmp(b, wx, wy, AGX_FCOND_GE, false);
      agx_if_icmp(b, wz, agx_zero(), 1, AGX_ICOND_UEQ, true, merge);

      b->cursor = agx_after_block(then_blk);
      agx_unit_test(b, cmp);

      agx_opt_sink_cold_cmp(b->shader);

      EXPECT_EQ(count_ops_in_block(entry, AGX_OPCODE_FCMP), 1u);
      EXPECT_EQ(count_ops_in_block(then_blk, AGX_OPCODE_FCMP), 0u);
   }
}

TEST_F(Optimizer, SinkColdCompareIntoElseBlockAfterElse)
{
   /* An else block has one predecessor and no phis but starts with
    * else_fcmp/else_icmp. Compares used only in the else arm must sink after
    * that instruction so they run under the else execution mask and the block
    * keeps the form agx_validate_block_form() requires. */
   for (bool else_icmp : {false, true}) {
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_blk = agx_test_block(b->shader);
      agx_block *else_blk = agx_test_block(b->shader);
      agx_block *merge = agx_test_block(b->shader);

      agx_block_add_successor(entry, then_blk);
      agx_block_add_successor(entry, else_blk);
      agx_block_add_successor(then_blk, merge);
      agx_block_add_successor(else_blk, merge);

      b->cursor = agx_after_block(entry);
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index y = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_16);
      agx_mov_to(b, x, wx);
      agx_mov_to(b, y, wy);
      agx_mov_to(b, f, hz);
      agx_index cold_f = agx_fcmp(b, x, y, AGX_FCOND_GE, false);
      agx_index cold_i = agx_icmp(b, x, y, AGX_ICOND_UEQ, true);
      agx_if_icmp(b, f, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

      b->cursor = agx_after_block(then_blk);
      agx_unit_test(b, f);

      b->cursor = agx_after_block(else_blk);
      agx_instr *else_ =
         else_icmp
            ? agx_else_icmp(b, agx_zero(), agx_zero(), 1, AGX_ICOND_UEQ, false,
                            else_blk)
            : agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false,
                            else_blk);
      agx_unit_test(b, cold_f);
      agx_unit_test(b, cold_i);

      b->cursor = agx_after_block(merge);
      agx_pop_exec(b, 1);

      agx_opt_sink_cold_cmp(b->shader);

      EXPECT_EQ(count_ops_in_block(entry, AGX_OPCODE_FCMP), 0u);
      EXPECT_EQ(count_ops_in_block(entry, AGX_OPCODE_ICMP), 0u);
      EXPECT_EQ(count_ops_in_block(else_blk, AGX_OPCODE_FCMP), 1u);
      EXPECT_EQ(count_ops_in_block(else_blk, AGX_OPCODE_ICMP), 1u);

      /* else_* stays first, both compares follow it before their uses. */
      agx_instr *first = agx_first_instr(else_blk);
      ASSERT_EQ(first, else_);
      agx_instr *second = list_entry(first->link.next, agx_instr, link);
      agx_instr *third = list_entry(second->link.next, agx_instr, link);
      EXPECT_TRUE(second->op == AGX_OPCODE_FCMP ||
                  second->op == AGX_OPCODE_ICMP);
      EXPECT_TRUE(third->op == AGX_OPCODE_FCMP || third->op == AGX_OPCODE_ICMP);
      EXPECT_NE(second->op, third->op);

      /* Assert builds check the whole block form, including the else head. */
      agx_validate(b->shader, "agx_opt_sink_cold_cmp else block");
   }
}

/* AGX3B: a byte that u2u8 already masked to 0xff, masked again by the
 * packed 8-bit store, is the masked byte itself. The fold needs every bit of
 * the inner mask to survive the outer one. */
TEST_F(Optimizer, AGX3BRedundantByteMask)
{
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;

   /* Same-width halves, and a word narrowed into a half by the inner mask. */
   for (agx_index src : {hx, wx}) {
      for (unsigned inner_mask : {0xffu, 0x0fu}) {
         agx_builder *actual = agx_test_builder(mem_ctx);
         agx_builder *expected = agx_test_builder(mem_ctx);
         actual->shader->key = &key;
         expected->shader->key = &key;

         agx_index byte = agx_temp(actual->shader, AGX_SIZE_16);
         agx_and_to(actual, byte, src, agx_immediate(inner_mask));
         agx_index again = agx_temp(actual->shader, AGX_SIZE_16);
         agx_and_to(actual, again, byte, agx_immediate(0xff));
         agx_unit_test(actual, again);

         byte = agx_temp(expected->shader, AGX_SIZE_16);
         agx_and_to(expected, byte, src, agx_immediate(inner_mask));
         agx_temp(expected->shader, AGX_SIZE_16); /* the folded mask */
         agx_unit_test(expected, byte);

         agx_optimize_and_dce(actual->shader);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }
}

/* The outer mask clears a bit the inner one keeps (0x1ff & 0xff), the
 * operation is not an AND, or the target is not AGX3B: nothing folds. */
TEST_F(Optimizer, AGX3BRedundantByteMaskNegative)
{
   struct {
      enum agx_isa_encoding encoding;
      unsigned inner_mask;
      unsigned outer_table;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, 0x1ff, UTIL_LUT2(a & b)},
      {AGX_ISA_ENCODING_AGX3B, 0xff, UTIL_LUT2(a | b)},
      {AGX_ISA_ENCODING_AGX3C, 0xff, UTIL_LUT2(a & b)},
      {AGX_ISA_ENCODING_AGX2, 0xff, UTIL_LUT2(a & b)},
   };
   for (auto c : cases) {
      struct agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      for (agx_builder *b : {actual, expected}) {
         b->shader->key = &key;
         agx_index byte = agx_temp(b->shader, AGX_SIZE_16);
         agx_and_to(b, byte, hx, agx_immediate(c.inner_mask));
         agx_index again = agx_temp(b->shader, AGX_SIZE_16);
         agx_bitop_to(b, again, byte, agx_immediate(0xff), c.outer_table);
         agx_unit_test(b, again);
      }
      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(Optimizer, Agx2ConvertByteMask)
{
   const struct {
      const char *name;
      enum agx_isa_encoding encoding;
      unsigned mode;
      uint16_t mask;
      bool expect_fold;
   } cases[] = {
      {"agx2-u8-to-f-0xff", AGX_ISA_ENCODING_AGX2, AGX_CONVERT_U8_TO_F, 0xff,
       true},
      {"agx2-s8-to-f-0xff", AGX_ISA_ENCODING_AGX2, AGX_CONVERT_S8_TO_F, 0xff,
       true},
      {"agx2-u8-to-f-0x1ff", AGX_ISA_ENCODING_AGX2, AGX_CONVERT_U8_TO_F, 0x1ff,
       true},
      {"agx2-u8-to-f-0x7f", AGX_ISA_ENCODING_AGX2, AGX_CONVERT_U8_TO_F, 0x7f,
       false},
      {"agx2-u16-to-f-0xff", AGX_ISA_ENCODING_AGX2, AGX_CONVERT_U16_TO_F, 0xff,
       false},
      {"agx3-s8-to-f-0xff", AGX_ISA_ENCODING_AGX3B, AGX_CONVERT_S8_TO_F, 0xff,
       true},
   };

   for (const auto &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      b->shader->key = &key;

      agx_index raw = agx_temp(b->shader, AGX_SIZE_16);
      agx_iadd_to(b, raw, hx, hy, 0);
      agx_index masked = agx_temp(b->shader, AGX_SIZE_16);
      agx_and_to(b, masked, raw, agx_immediate(c.mask));
      agx_index flt = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *cvt = agx_convert_to(b, flt, agx_immediate(c.mode), masked,
                                      AGX_ROUND_RTE);
      agx_unit_test(b, flt);

      agx_optimize_and_dce(b->shader);

      EXPECT_EQ(cvt->src[1].value, c.expect_fold ? raw.value : masked.value)
         << c.name;
   }
}

TEST_F(Optimizer, Agx3AsrImmediateRange)
{
   const struct {
      const char *name;
      enum agx_isa_encoding encoding;
      enum agx_size val_size;
      uint32_t shift;
      bool expect_imm;
   } cases[] = {
      {"agx3c-32-zero", AGX_ISA_ENCODING_AGX3C, AGX_SIZE_32, 0, false},
      {"agx3c-32-one", AGX_ISA_ENCODING_AGX3C, AGX_SIZE_32, 1, true},
      {"agx3c-32-max", AGX_ISA_ENCODING_AGX3C, AGX_SIZE_32, 31, true},
      {"agx3c-32-over", AGX_ISA_ENCODING_AGX3C, AGX_SIZE_32, 32, false},
      {"agx3c-16-zero", AGX_ISA_ENCODING_AGX3C, AGX_SIZE_16, 0, false},
      {"agx3c-16-max", AGX_ISA_ENCODING_AGX3C, AGX_SIZE_16, 15, true},
      {"agx3c-16-over", AGX_ISA_ENCODING_AGX3C, AGX_SIZE_16, 16, false},
      {"agx3b-32-zero", AGX_ISA_ENCODING_AGX3B, AGX_SIZE_32, 0, false},
      {"agx3b-32-one", AGX_ISA_ENCODING_AGX3B, AGX_SIZE_32, 1, true},
      {"agx2-32-zero", AGX_ISA_ENCODING_AGX2, AGX_SIZE_32, 0, true},
   };

   for (const auto &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      b->shader->key = &key;

      agx_index val = c.val_size == AGX_SIZE_16 ? hx : wx;
      agx_index amt = agx_mov_imm(b, 32, c.shift);
      agx_index dst = agx_temp(b->shader, c.val_size);
      agx_instr *asr = agx_asr_to(b, dst, val, amt);
      agx_unit_test(b, dst);

      agx_optimize_and_dce(b->shader);

      EXPECT_EQ(asr->src[1].type == AGX_INDEX_IMMEDIATE, c.expect_imm) << c.name;
   }
}

TEST_F(Optimizer, NestedBitAnd32)
{
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;

   /* Redundant outer mask: (wx & 15) & 31 -> wx & 15. */
   {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      actual->shader->key = &key;
      expected->shader->key = &key;

      agx_index inner = agx_temp(actual->shader, AGX_SIZE_32);
      agx_and_to(actual, inner, wx, agx_immediate(15));
      agx_index outer = agx_temp(actual->shader, AGX_SIZE_32);
      agx_and_to(actual, outer, inner, agx_immediate(31));
      agx_unit_test(actual, outer);

      inner = agx_temp(expected->shader, AGX_SIZE_32);
      agx_and_to(expected, inner, wx, agx_immediate(15));
      agx_temp(expected->shader, AGX_SIZE_32);
      agx_unit_test(expected, inner);

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }

   /* Intersected masks: (wx & 0x3f) & 0x0f -> wx & 0x0f. */
   {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      actual->shader->key = &key;
      expected->shader->key = &key;

      agx_index inner = agx_temp(actual->shader, AGX_SIZE_32);
      agx_and_to(actual, inner, wx, agx_immediate(0x3f));
      agx_index outer = agx_temp(actual->shader, AGX_SIZE_32);
      agx_and_to(actual, outer, inner, agx_immediate(0x0f));
      agx_unit_test(actual, outer);

      agx_temp(expected->shader, AGX_SIZE_32);
      outer = agx_temp(expected->shader, AGX_SIZE_32);
      agx_and_to(expected, outer, wx, agx_immediate(0x0f));
      agx_unit_test(expected, outer);

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }

   /* Strictly AGX3B: AGX2 and AGX3C leave nested 32-bit bit-ANDs unchanged. */
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3C}) {
      struct agx_shader_key neg_key = {};
      neg_key.dev.encoding = enc;
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      actual->shader->key = &neg_key;
      expected->shader->key = &neg_key;

      agx_index inner = agx_temp(actual->shader, AGX_SIZE_32);
      agx_and_to(actual, inner, wx, agx_immediate(0x3f));
      agx_index outer = agx_temp(actual->shader, AGX_SIZE_32);
      agx_and_to(actual, outer, inner, agx_immediate(0x0f));
      agx_unit_test(actual, outer);

      agx_index einner = agx_temp(expected->shader, AGX_SIZE_32);
      agx_and_to(expected, einner, wx, agx_immediate(0x3f));
      agx_index eouter = agx_temp(expected->shader, AGX_SIZE_32);
      agx_and_to(expected, eouter, einner, agx_immediate(0x0f));
      agx_unit_test(expected, eouter);

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(Optimizer, Agx3bFoldHalfGprIntoFmulAndFfma)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_FRAGMENT,
      MESA_SHADER_COMPUTE,
   };

   for (enum agx_chip chip : chips) {
      for (mesa_shader_stage stage : stages) {
         SCOPED_TRACE(chip);
         SCOPED_TRACE(stage);

         struct agx_shader_key key = {};
         key.dev.chip = chip;
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;

         /* FMUL with explicit f16->f32 widening move and f32 GPR folds widening. */
         [&]() {
            agx_builder *actual = agx_test_builder(mem_ctx);
            agx_builder *expected = agx_test_builder(mem_ctx);
            actual->shader->key = &key;
            expected->shader->key = &key;
            actual->shader->stage = stage;
            expected->shader->stage = stage;

            agx_index wide = agx_temp(actual->shader, AGX_SIZE_32);
            agx_fmov_to(actual, wide, hx);
            agx_index res = agx_temp(actual->shader, AGX_SIZE_32);
            agx_fmul_to(actual, res, wide, wy);
            agx_unit_test(actual, res);

            agx_temp(expected->shader, AGX_SIZE_32);
            res = agx_temp(expected->shader, AGX_SIZE_32);
            agx_fmul_to(expected, res, hx, wy);
            agx_unit_test(expected, res);

            agx_optimize_and_dce(actual->shader);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }();

         /* FFMA with explicit f16->f32 widening move and two aligned 32-bit
          * uniforms folds widening. */
         [&]() {
            agx_builder *actual = agx_test_builder(mem_ctx);
            agx_builder *expected = agx_test_builder(mem_ctx);
            actual->shader->key = &key;
            expected->shader->key = &key;
            actual->shader->stage = stage;
            expected->shader->stage = stage;

            agx_index u1 = agx_uniform(12, AGX_SIZE_32);
            agx_index u2 = agx_uniform(14, AGX_SIZE_32);
            agx_index wide = agx_temp(actual->shader, AGX_SIZE_32);
            agx_fmov_to(actual, wide, hx);
            agx_index res = agx_temp(actual->shader, AGX_SIZE_32);
            agx_ffma_to(actual, res, wide, u1, u2);
            agx_unit_test(actual, res);

            agx_temp(expected->shader, AGX_SIZE_32);
            res = agx_temp(expected->shader, AGX_SIZE_32);
            agx_ffma_to(expected, res, hx, u1, u2);
            agx_unit_test(expected, res);

            agx_optimize_and_dce(actual->shader);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }();

         /* FFMA with explicit f16->f32 widening move and two minifloat
          * immediates folds widening. */
         [&]() {
            agx_builder *actual = agx_test_builder(mem_ctx);
            agx_builder *expected = agx_test_builder(mem_ctx);
            actual->shader->key = &key;
            expected->shader->key = &key;
            actual->shader->stage = stage;
            expected->shader->stage = stage;

            agx_index wide = agx_temp(actual->shader, AGX_SIZE_32);
            agx_fmov_to(actual, wide, hx);
            agx_index res = agx_temp(actual->shader, AGX_SIZE_32);
            agx_ffma_to(actual, res, wide, agx_immediate(0x40),
                        agx_immediate(0x30));
            agx_unit_test(actual, res);

            agx_temp(expected->shader, AGX_SIZE_32);
            res = agx_temp(expected->shader, AGX_SIZE_32);
            agx_ffma_to(expected, res, hx, agx_immediate(0x40),
                        agx_immediate(0x30));
            agx_unit_test(expected, res);

            agx_optimize_and_dce(actual->shader);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }();
      }
   }

   /* Negative control: AGX3B preamble blocks uniform-FFMA half widening, and
    * G18G (AGX3D) keeps explicit f16->f32 widening on all three shapes. */
   {
      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G16G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->is_preamble = true;

      agx_index u1 = agx_uniform(12, AGX_SIZE_32);
      agx_index u2 = agx_uniform(14, AGX_SIZE_32);
      agx_index wide = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmov_to(b, wide, hx);
      agx_index res = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *fma = agx_ffma_to(b, res, wide, u1, u2);
      agx_unit_test(b, res);

      agx_optimize_and_dce(b->shader);
      EXPECT_EQ(fma->src[0].size, AGX_SIZE_32);
   }

   {
      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G18G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.emit_agx3d = true;

      for (unsigned shape = 0; shape < 3; ++shape) {
         agx_builder *b = agx_test_builder(mem_ctx);
         b->shader->key = &key;

         agx_index wide = agx_temp(b->shader, AGX_SIZE_32);
         agx_fmov_to(b, wide, hx);
         agx_index res = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *I = NULL;
         if (shape == 0)
            I = agx_fmul_to(b, res, wide, wy);
         else if (shape == 1)
            I = agx_ffma_to(b, res, wide, agx_uniform(12, AGX_SIZE_32),
                            agx_uniform(14, AGX_SIZE_32));
         else
            I = agx_ffma_to(b, res, wide, agx_immediate(0x40),
                            agx_immediate(0x30));
         agx_unit_test(b, res);

         agx_optimize_and_dce(b->shader);
         EXPECT_EQ(I->src[0].size, AGX_SIZE_32) << "g18g shape " << shape;
      }
   }
}

TEST_F(Optimizer, ConvertU8MaskFoldAGX3C)
{
   struct {
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
      enum agx_convert mode;
      enum agx_convert expected_mode;
      enum agx_size dst_size;
      uint16_t mask;
      bool saturate;
      enum agx_round round;
      bool expect_fold;
   } cases[] = {
      /* Positive cases: AGX3C (non-AGX3D) U8_TO_F f32, S8_TO_F f16/f32, and
       * U16_TO_F f32 with exact 0xff mask; AGX3B preserves exact-0xff #657
       * U8_TO_F/U16_TO_F f32 folds */
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0xff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_S8_TO_F, AGX_CONVERT_S8_TO_F,
       AGX_SIZE_32, 0xff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_S8_TO_F, AGX_CONVERT_S8_TO_F,
       AGX_SIZE_16, 0xff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U16_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0xff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3B, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0xff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3B, false, AGX_CONVERT_U16_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0xff, false, AGX_ROUND_RTE, true},
      /* Wider mask still preserves low 8 bits for native byte converts on AGX3B/AGX3C */
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0x3ff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3B, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0x3ff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3B, false, AGX_CONVERT_S8_TO_F, AGX_CONVERT_S8_TO_F,
       AGX_SIZE_32, 0xff, false, AGX_ROUND_RTE, true},
      {AGX_ISA_ENCODING_AGX3B, false, AGX_CONVERT_S8_TO_F, AGX_CONVERT_S8_TO_F,
       AGX_SIZE_16, 0xff, false, AGX_ROUND_RTE, true},
      /* Negative cases: U8_TO_F f16, U16_TO_F with >8-bit mask, AGX3D,
       * narrow mask, sat/round */
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_16, 0xff, false, AGX_ROUND_RTE, false},
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U16_TO_F, AGX_CONVERT_U16_TO_F,
       AGX_SIZE_32, 0x3ff, false, AGX_ROUND_RTE, false},
      {AGX_ISA_ENCODING_AGX3C, true, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0xff, false, AGX_ROUND_RTE, false},
      {AGX_ISA_ENCODING_AGX3B, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_16, 0xff, false, AGX_ROUND_RTE, false},
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0x7f, false, AGX_ROUND_RTE, false},
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0x3ff, true, AGX_ROUND_RTE, false},
      {AGX_ISA_ENCODING_AGX3C, false, AGX_CONVERT_U8_TO_F, AGX_CONVERT_U8_TO_F,
       AGX_SIZE_32, 0x3ff, false, AGX_ROUND_RTZ, false},
   };

   for (const auto &c : cases) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      key.dev.emit_agx3d = c.emit_agx3d;

      for (agx_builder *b : {actual, expected}) {
         b->shader->key = &key;
         agx_index v = agx_preload(b, hx);
         agx_index src = v;
         if (b == actual || !c.expect_fold)
            src = agx_bitop(b, v, agx_immediate(c.mask), UTIL_LUT2(a & b));
         else
            (void)agx_temp(b->shader, AGX_SIZE_16);
         agx_index out = agx_temp(b->shader, c.dst_size);
         enum agx_convert mode = b == actual ? c.mode : c.expected_mode;
         agx_instr *I =
            agx_convert_to(b, out, agx_immediate(mode), src, c.round);
         I->saturate = c.saturate;
         agx_unit_test(b, out);
      }

      agx_optimize_and_dce(actual->shader);
      agx_dce(expected->shader, true);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(Optimizer, ConvertU8MaskFoldAGX3BSharedMaskParity)
{
   for (enum agx_convert mode : {AGX_CONVERT_U8_TO_F, AGX_CONVERT_U16_TO_F}) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;

      for (agx_builder *b : {actual, expected}) {
         b->shader->key = &key;
         agx_index v = agx_preload(b, hx);
         agx_index masked =
            agx_bitop(b, v, agx_immediate(0xff), UTIL_LUT2(a & b));
         agx_unit_test(b, masked);
         agx_index out = agx_temp(b->shader, AGX_SIZE_32);
         agx_convert_to(b, out,
                        agx_immediate(b == actual ? mode : AGX_CONVERT_U8_TO_F),
                        b == actual ? masked : v, AGX_ROUND_RTE);
         agx_unit_test(b, out);
      }

      agx_optimize_and_dce(actual->shader);
      agx_dce(expected->shader, true);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(Optimizer, SaturatingIaddDoesNotNegateImmediate)
{
   /* Folding a high unsigned constant like 0xfffffff0 into agx_neg(imm(16))
    * on a saturating unsigned add would turn uadd_sat(x, 0xfffffff0) into
    * usub_sat(x, 16). Keep the constant in its register. */
   NEGCASE32({
      agx_index imm = agx_mov_imm(b, 32, 0xfffffff0u);
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_iadd_to(b, out, agx_abs(wx), agx_abs(imm), 0);
      I->saturate = true;
      agx_unit_test(b, out);
   });
}

TEST_F(Optimizer, Mov64DoesNotInlineImmediate)
{
   /* 64-bit moves are lowered post-RA by agx_lower_64bit_postra(), which
    * requires register or uniform sources on AGX_OPCODE_MOV and immediate
    * values on AGX_OPCODE_MOV_IMM. Regression test for #1603. */
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3B,
         AGX_ISA_ENCODING_AGX3C}) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = enc;

      struct agx_shader_info out_info = {};
      for (agx_builder *b : {actual, expected}) {
         b->shader->key = &key;
         b->shader->out = &out_info;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->nir = rzalloc(mem_ctx, nir_shader);
         b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
         agx_index imm = agx_mov_imm(b, 64, 16);
         agx_index copy = agx_temp(b->shader, AGX_SIZE_64);
         agx_mov_to(b, copy, imm);
         agx_uniform_store(b, copy, agx_immediate(40), 1);
      }

      agx_optimize_and_dce(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);

      agx_ra(actual->shader);
      ASSERT_FALSE(actual->shader->ra_failed);
      agx_lower_64bit_postra(actual->shader);
   }
}

TEST_F(Optimizer, Agx3FusedBf16Narrow)
{
   const struct {
      const char *name;
      enum agx_isa_encoding enc;
      bool emit_agx3d;
      enum agx_opcode src_op;
      enum agx_opcode expect_op;
      bool saturate;
      bool src_neg;
      bool multi_use;
      bool no_contraction;
   } cases[] = {
      {"agx3b_fadd", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FADD,
       AGX_OPCODE_FADD_BF16_AGX3, false, false, false, false},
      {"agx3b_fmul", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FMUL,
       AGX_OPCODE_FMUL_BF16_AGX3, false, false, false, false},
      {"agx3b_ffma", AGX_ISA_ENCODING_AGX3B, false, AGX_OPCODE_FFMA,
       AGX_OPCODE_FFMA_BF16_AGX3, false, false, false, false},
      {"agx3c_fadd", AGX_ISA_ENCODING_AGX3C, false, AGX_OPCODE_FADD,
       AGX_OPCODE_FADD_BF16_AGX3, false, false, false, false},
      {"agx3c_fmul", AGX_ISA_ENCODING_AGX3C, false, AGX_OPCODE_FMUL,
       AGX_OPCODE_FMUL_BF16_AGX3, false, false, false, false},
      {"agx3c_ffma", AGX_ISA_ENCODING_AGX3C, false, AGX_OPCODE_FFMA,
       AGX_OPCODE_FFMA_BF16_AGX3, false, false, false, false},
      {"g18g_no_fuse", AGX_ISA_ENCODING_AGX3C, true, AGX_OPCODE_FFMA,
       AGX_OPCODE_F2BF_AGX3, false, false, false, false},
      {"saturate_no_fuse", AGX_ISA_ENCODING_AGX3C, false, AGX_OPCODE_FFMA,
       AGX_OPCODE_F2BF_AGX3, true, false, false, false},
      {"neg_no_fuse", AGX_ISA_ENCODING_AGX3C, false, AGX_OPCODE_FMUL,
       AGX_OPCODE_F2BF_AGX3, false, true, false, false},
      {"multi_use_no_fuse", AGX_ISA_ENCODING_AGX3C, false, AGX_OPCODE_FADD,
       AGX_OPCODE_F2BF_AGX3, false, false, true, false},
      {"no_contraction_no_fuse", AGX_ISA_ENCODING_AGX3C, false, AGX_OPCODE_FADD,
       AGX_OPCODE_F2BF_AGX3, false, false, false, true},
   };

   for (const auto &c : cases) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = c.enc;
      key.dev.emit_agx3d = c.emit_agx3d;
      b->shader->key = &key;

      agx_index a = agx_preload(b, wx);
      agx_index y = agx_preload(b, wy);
      agx_index z = agx_preload(b, wz);
      if (c.src_neg)
         a = agx_neg(a);

      agx_index prod = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *P = c.src_op == AGX_OPCODE_FADD ? agx_fadd_to(b, prod, a, y)
                     : c.src_op == AGX_OPCODE_FMUL ? agx_fmul_to(b, prod, a, y)
                                                   : agx_ffma_to(b, prod, a, y, z);
      P->saturate = c.saturate;
      P->no_contraction = c.no_contraction;

      agx_index bf = agx_temp(b->shader, AGX_SIZE_16);
      agx_f2bf_agx3_to(b, bf, prod);
      agx_unit_test(b, bf);
      if (c.multi_use)
         agx_unit_test(b, prod);

      agx_optimize_and_dce(b->shader);

      bool found_expect = false;
      bool found_f2bf = false;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == c.expect_op)
            found_expect = true;
         if (I->op == AGX_OPCODE_F2BF_AGX3)
            found_f2bf = true;
      }
      EXPECT_TRUE(found_expect) << c.name;
      if (c.expect_op != AGX_OPCODE_F2BF_AGX3)
         EXPECT_FALSE(found_f2bf) << c.name;
   }
}

TEST_F(Optimizer, Agx3Bf16DoesNotInlineRawImmediate)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      agx_builder *b = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = enc;
      b->shader->key = &key;

      agx_index x = agx_preload(b, wx);
      agx_index c = agx_mov_imm(b, 32, 0x81u);
      agx_index prod = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, prod, x, c);
      agx_index bf = agx_temp(b->shader, AGX_SIZE_16);
      agx_f2bf_agx3_to(b, bf, prod);
      agx_unit_test(b, bf);

      agx_optimize_and_dce(b->shader);

      bool found_mul = false;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FMUL_BF16_AGX3) {
            found_mul = true;
            EXPECT_EQ(I->src[0].type, AGX_INDEX_NORMAL) << enc;
            EXPECT_EQ(I->src[1].type, AGX_INDEX_NORMAL) << enc;
         }
      }
      EXPECT_TRUE(found_mul) << enc;
   }
}

TEST_F(Optimizer, Agx3F2bfStrictConsumerDoesNotFuse)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   b->shader->key = &key;

   agx_index a = agx_preload(b, wx);
   agx_index y = agx_preload(b, wy);
   agx_index prod = agx_temp(b->shader, AGX_SIZE_32);
   agx_fadd_to(b, prod, a, y);

   agx_index bf = agx_temp(b->shader, AGX_SIZE_16);
   agx_f2bf_agx3_to(b, bf, prod)->no_contraction = true;
   agx_unit_test(b, bf);

   agx_optimize_and_dce(b->shader);

   bool found_fadd = false;
   bool found_f2bf = false;
   bool found_fused = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FADD)
         found_fadd = true;
      if (I->op == AGX_OPCODE_F2BF_AGX3)
         found_f2bf = true;
      if (I->op == AGX_OPCODE_FADD_BF16_AGX3)
         found_fused = true;
   }
   EXPECT_TRUE(found_fadd);
   EXPECT_TRUE(found_f2bf);
   EXPECT_FALSE(found_fused);
}

TEST_F(Optimizer, TrivialCmpselIdenticalArmsFolds)
{
   /* Identical register select arms fold away for both icmpsel and fcmpsel. */
   {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      actual->shader->key = &key;
      expected->shader->key = &key;

      agx_index c = agx_preload(actual, wx);
      agx_index v = agx_preload(actual, wy);
      agx_index s1 = agx_temp(actual->shader, AGX_SIZE_32);
      agx_icmpsel_to(actual, s1, c, agx_zero(), v, v, AGX_ICOND_UEQ);
      agx_index s2 = agx_temp(actual->shader, AGX_SIZE_32);
      agx_fcmpsel_to(actual, s2, agx_zero(), c, s1, s1, AGX_FCOND_LT);
      agx_unit_test(actual, s2);

      agx_index ev = agx_preload(expected, wy);
      agx_unit_test(expected, ev);

      agx_optimize_and_dce(actual->shader);
      agx_reindex_ssa(actual->shader);
      agx_dce(expected->shader, true);
      agx_reindex_ssa(expected->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }

   /* Identical immediate arms fold to mov_imm and cascade into downstream
    * icmpsel consumers, including 16-bit non-inlinable predicates (0xffff). */
   {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      actual->shader->key = &key;
      expected->shader->key = &key;

      agx_index c = agx_preload(actual, wx);
      agx_index a = agx_preload(actual, wy);
      agx_index d = agx_preload(actual, wz);
      agx_index mask = agx_mov_imm(actual, 16, 0xffff);
      agx_index flag = agx_temp(actual->shader, AGX_SIZE_16);
      agx_icmpsel_to(actual, flag, c, agx_zero(), mask, mask, AGX_ICOND_UEQ);
      agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
      agx_icmpsel_to(actual, out, flag, agx_zero(), a, d, AGX_ICOND_UEQ);
      agx_unit_test(actual, out);

      agx_index ed = agx_preload(expected, wz);
      agx_unit_test(expected, ed);

      agx_optimize_and_dce(actual->shader);
      agx_reindex_ssa(actual->shader);
      agx_dce(expected->shader, true);
      agx_reindex_ssa(expected->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }

   /* On AGX3B, folding an identical-arm icmpsel feeding FCMPSEL must not leave
    * FCMPSEL with two immediate comparands. */
   {
      agx_builder *actual = agx_test_builder(mem_ctx);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      actual->shader->key = &key;

      agx_index c = agx_preload(actual, wx);
      agx_index a = agx_preload(actual, wy);
      agx_index b = agx_preload(actual, wz);
      agx_index k = agx_mov_imm(actual, 32, 0x3f800000);
      agx_index t = agx_temp(actual->shader, AGX_SIZE_32);
      agx_icmpsel_to(actual, t, c, agx_zero(), k, k, AGX_ICOND_UEQ);
      agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
      agx_fcmpsel_to(actual, out, t, agx_immediate_f(0.0f), a, b,
                     AGX_FCOND_LT);
      agx_unit_test(actual, out);

      agx_optimize_and_dce(actual->shader);
      agx_foreach_instr_global(actual->shader, I) {
         if (I->op == AGX_OPCODE_FCMPSEL) {
            EXPECT_FALSE(I->src[0].type == AGX_INDEX_IMMEDIATE &&
                         I->src[1].type == AGX_INDEX_IMMEDIATE);
         }
      }
   }
}
