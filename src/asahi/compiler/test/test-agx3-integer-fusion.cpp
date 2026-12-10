/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
}

/* Expected truth tables from the four Boolean input combinations, independent
 * of util_lut2_invert_source used by the optimizer. Columns complement neither,
 * source zero, source one, or both sources. */
static const unsigned tables[3][4] = {
   {0x8, 0x4, 0x2, 0x1},
   {0xe, 0xd, 0xb, 0x7},
   {0x6, 0x9, 0x9, 0x6},
};

TEST(AGX3IntegerFusion, FuseWordUniformSourceComplements)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (unsigned op = 0; op < 3; ++op) {
      for (unsigned mask = 1; mask < 4; ++mask) {
         agx_builder *actual = agx_test_builder(mem);
         agx_builder *expected = agx_test_builder(mem);
         actual->shader->key = expected->shader->key = &key;
         const agx_index x = agx_register(0, AGX_SIZE_32);
         const agx_index y = agx_uniform(12, AGX_SIZE_32);
         agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
         agx_index wanted = agx_temp(expected->shader, AGX_SIZE_32);
         agx_index a = (mask & 1) ? agx_not(actual, x) : x;
         agx_index b = (mask & 2) ? agx_not(actual, y) : y;
         agx_bitop_to(actual, out, a, b, tables[op][0]);
         agx_unit_test(actual, out);
         agx_bitop_to(expected, wanted, x, y, tables[op][mask]);
         agx_unit_test(expected, wanted);
         agx_optimizer_backward(actual->shader);
         agx_optimizer_forward(actual->shader);
         agx_dce(actual->shader, true);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }
   ralloc_free(mem);
}

TEST(AGX3IntegerFusion, PreserveRegisterSourceComplements)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned op = 0; op < 3; ++op) {
         for (unsigned mask = 1; mask < 4; ++mask) {
            agx_builder *actual = agx_test_builder(mem);
            agx_builder *expected = agx_test_builder(mem);
            for (agx_builder *builder : {actual, expected}) {
               builder->shader->key = &key;
               agx_index x = agx_register(0, size);
               agx_index y = agx_register(2, size);
               if (mask & 1)
                  x = agx_not(builder, x);
               if (mask & 2)
                  y = agx_not(builder, y);
               agx_unit_test(builder, agx_bitop(builder, x, y, tables[op][0]));
            }
            agx_optimizer_backward(actual->shader);
            agx_optimizer_forward(actual->shader);
            agx_dce(actual->shader, true);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }
      }
   }
   ralloc_free(mem);
}

TEST(AGX3IntegerFusion, HighContiguousBitmaskToUbfeAndUshr)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "bitmask to ubfe");

   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *dst = agx_test_load_preamble(&b, 1, 64, 0);

   /* Multi-use shifted mask zero-test -> ubfe(x, 13, 1) */
   nir_def *m_hi = nir_iand_imm(&b, x, 0x2000u);
   nir_def *c0 = nir_ieq_imm(&b, m_hi, 0u);
   nir_def *c1 = nir_ine_imm(&b, m_hi, 0u);

   /* Top-bit contiguous mask zero-test -> ushr(x, 16) */
   nir_def *m_top = nir_iand_imm(&b, x, 0xffff0000u);
   nir_def *c2 = nir_ine_imm(&b, m_top, 0u);

   /* Low contiguous mask > 255 with single-use constant -> ubfe(x, 0, 12) */
   nir_def *m_lo = nir_iand_imm(&b, x, 0xfffu);

   /* Shared low mask across multiple ANDs stays as iand to avoid IC pipe
    * contention and ILP live-range stretching. */
   nir_def *shared_mask = nir_imm_int(&b, 0xffffffu);
   nir_def *keep_shared0 = nir_iand(&b, x, shared_mask);
   nir_def *keep_shared1 = nir_iand(&b, nir_iadd_imm(&b, x, 1), shared_mask);

   /* Negative cases: non-zero-test shifted mask, non-contiguous mask, <= 255 */
   nir_def *keep_val = nir_iand_imm(&b, x, 0x2000u);
   nir_def *keep_noncontig = nir_ine_imm(&b, nir_iand_imm(&b, x, 0x2100u), 0u);
   nir_def *keep_small = nir_ine_imm(&b, nir_iand_imm(&b, x, 0xffu), 0u);

   nir_def *res = nir_iadd(
      &b, nir_iadd(&b, m_lo, nir_iadd(&b, keep_shared0, keep_shared1)),
      nir_iadd(&b, keep_val,
               nir_b2i32(&b, nir_ior(&b, nir_ior(&b, c0, c1),
                                     nir_ior(&b, c2,
                                             nir_ior(&b, keep_noncontig,
                                                     keep_small))))));
   nir_store_global(&b, res, dst);

   ASSERT_TRUE(agx_nir_opt_bitmask_to_ubfe(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after bitmask to ubfe");

   unsigned ubfe_13_1 = 0, ubfe_0_12 = 0, ushr_16 = 0, iands = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ubfe) {
            unsigned off = (unsigned)nir_src_as_uint(alu->src[1].src);
            unsigned w = (unsigned)nir_src_as_uint(alu->src[2].src);
            if (off == 13 && w == 1)
               ubfe_13_1++;
            else if (off == 0 && w == 12)
               ubfe_0_12++;
         } else if (alu->op == nir_op_ushr &&
                    nir_src_as_uint(alu->src[1].src) == 16) {
            ushr_16++;
         } else if (alu->op == nir_op_iand) {
            iands++;
         }
      }
   }

   EXPECT_EQ(ubfe_13_1, 1u);
   EXPECT_EQ(ubfe_0_12, 1u);
   EXPECT_EQ(ushr_16, 1u);
   EXPECT_EQ(iands, 5u);

   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}
