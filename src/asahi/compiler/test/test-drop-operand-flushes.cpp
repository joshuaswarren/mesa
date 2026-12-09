/* Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
}

namespace {

/* |a| < 2^-126 ? a & sign : a */
nir_def *
flush(nir_builder *b, nir_def *a)
{
   nir_def *tiny = nir_ult_imm(b, nir_iand_imm(b, a, 0x7fffffff), 0x800000);
   return nir_bcsel(b, tiny, nir_iand_imm(b, a, 0x80000000), a);
}

enum reader { READ_RCP, READ_SELECT_MUL, READ_STORE, READ_FMIN };

bool
dropped(reader r)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "operand flush");
   nir_def *a = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *f = flush(&b, a);
   nir_def *out;
   switch (r) {
   case READ_RCP:
      out = nir_frcp(&b, f);
      break;
   case READ_SELECT_MUL: {
      nir_def *c = nir_ieq_imm(&b, nir_load_sample_id(&b), 0);
      out = nir_fmul(&b, nir_bcsel(&b, c, f, nir_imm_float(&b, 2.0)), a);
      break;
   }
   case READ_STORE:
      out = f;
      break;
   default:
      out = nir_fmin_agx(&b, f, nir_imm_float(&b, 1.0));
      break;
   }
   agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);
   bool progress = agx_nir_drop_operand_flushes(b.shader);
   nir_validate_shader(b.shader, "operand flush");
   ralloc_free(b.shader);
   return progress;
}

} // namespace

TEST(DropOperandFlushes, FlushingReaders)
{
   EXPECT_TRUE(dropped(READ_RCP));
   EXPECT_TRUE(dropped(READ_SELECT_MUL));
}

/* A store keeps the denormal bits; cmpsel min/max does not flush. */
TEST(DropOperandFlushes, KeptForOtherReaders)
{
   EXPECT_FALSE(dropped(READ_STORE));
   EXPECT_FALSE(dropped(READ_FMIN));
}
