/* SPDX-License-Identifier: MIT */

#include <tuple>
#include <gtest/gtest.h>
#include "agx_test.h"

class InternalScratch
    : public testing::TestWithParam<std::tuple<agx_chip, unsigned>> {
 protected:
   void SetUp() override
   {
      glsl_type_singleton_init_or_ref();
   }
   void TearDown() override
   {
      glsl_type_singleton_decref();
   }
};

/* Specialize the optimized shader to one invocation. With constant indices,
 * scratch accesses in the large-array case can also be folded to a value. */
static void
check_result(nir_shader *optimized, unsigned x, unsigned y, unsigned expected)
{
   nir_shader *nir = nir_shader_clone(optimized, optimized);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_intrinsic_instr *store = nullptr;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_ivec3(&b, x, y, 0));
         } else if (intr->intrinsic == nir_intrinsic_store_agx) {
            store = intr;
         }
      }
   }

   ASSERT_NE(store, nullptr);
   bool progress;
   do {
      progress = nir_opt_constant_folding(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_remove_phis(nir);
      progress |= nir_lower_scratch_to_var(nir);
   } while (progress);

   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   EXPECT_EQ(nir_src_as_uint(store->src[0]), expected);
   ralloc_free(nir);
}

TEST_P(InternalScratch, IndexedPrivateArray)
{
   const auto [chip, bytes] = GetParam();
   const unsigned words = bytes / 4;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "internal scratch");
   b.shader->info.workgroup_size[0] = 32;
   ASSERT_TRUE(b.shader->info.internal);

   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, id, 0);
   nir_def *y = nir_channel(&b, id, 1);
   nir_def *i = nir_iand_imm(&b, x, words - 1);
   nir_def *j = nir_iand_imm(&b, y, words - 1);
   nir_def *off_i = nir_ishl_imm(&b, i, 2);
   nir_def *off_j = nir_ishl_imm(&b, j, 2);

   /* The result is y when the indices alias, x otherwise. */
   b.shader->scratch_size = bytes;
   nir_store_scratch(&b, x, off_i, .align_mul = 4);
   nir_store_scratch(&b, y, off_j, .align_mul = 4);
   nir_def *result = nir_load_scratch(&b, 1, 32, off_i, .align_mul = 4);
   nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                            nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
   nir_store_global(&b, result, addr, .align_mul = 4);
   nir_validate_shader(b.shader, "before compiling internal scratch");

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.has_scratch = true;
   key.no_preamble = true;
   key.reserved_preamble = 4;
   agx_preprocess_nir_for_encoding(b.shader, key.dev.encoding);
   agx_shader_part part = {};
   nir_shader *optimized = nullptr;
   ASSERT_TRUE(agx_compile_shader_nir_capture_ex(b.shader, &key, &part, nullptr,
                                                 &optimized));
   ASSERT_NE(optimized, nullptr);
   nir_validate_shader(optimized, "after optimizing internal scratch");
   nir_foreach_block(block, nir_shader_get_entrypoint(optimized)) {
      nir_foreach_instr(instr, block)
         EXPECT_NE(instr->type, nir_instr_type_deref);
   }
   EXPECT_EQ(optimized->scratch_size, bytes <= 256 ? 0u : bytes);
   EXPECT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.main_size, 0u);
   const unsigned last = words - 1;
   check_result(optimized, last, last + words, last + words);
   check_result(optimized, last, 0, last);
   free(part.binary);
   ralloc_free(optimized);
   ralloc_free(b.shader);
}

INSTANTIATE_TEST_SUITE_P(
   AGX, InternalScratch,
   testing::Combine(testing::Values(AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S,
                                    AGX_CHIP_G18G),
                    testing::Values(16u, 64u, 256u, 512u)));
