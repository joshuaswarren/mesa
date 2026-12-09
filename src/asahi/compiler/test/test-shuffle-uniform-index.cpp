/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
}

/* Counts read_invocation in the block that holds the shader's final store. */
static unsigned
read_invocations_in_store_block(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_block *store_block = NULL;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_global)
            store_block = block;
      }
   }
   EXPECT_NE(store_block, nullptr);
   if (!store_block)
      return 0;

   unsigned count = 0;
   nir_foreach_instr(instr, store_block) {
      count += instr->type == nir_instr_type_intrinsic &&
               nir_instr_as_intrinsic(instr)->intrinsic ==
                  nir_intrinsic_read_invocation;
   }
   return count;
}

/* nir_lower_subgroups lowers subgroup_partition_nv to a waterfall loop: each
 * subset of equal values takes a ballot inside the loop and leaves it with
 * that ballot. After the loop the ballot differs between subsets, so a shuffle
 * indexed by it must stay a per-invocation shuffle. A ballot taken in the
 * shuffle's own block is still subgroup-uniform there.
 */
TEST(ShuffleUniformIndex, BallotLeavingWaterfallLoopIsNotUniform)
{
   for (unsigned target = 0; target < 3; ++target) {
      SCOPED_TRACE(target);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "partition ballot shuffle");
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *key = nir_umod_imm(&b, lane, 3);
      nir_def *data = nir_iadd_imm(&b, nir_imul_imm(&b, lane, 7), 1);

      nir_def *partition = NULL;
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *first = nir_read_first_invocation(&b, key);
         nir_push_if(&b, nir_ieq(&b, key, first));
         {
            partition = nir_ballot(&b, 1, 32, nir_imm_true(&b));
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, loop);

      nir_def *active = nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_def *top = nir_ufind_msb(&b, nir_iand(&b, active, partition));
      nir_def *per_subset = nir_shuffle(&b, data, top);
      nir_def *last_active = nir_shuffle(&b, data, nir_ufind_msb(&b, active));
      nir_store_global(&b, nir_iadd(&b, per_subset, last_active),
                       nir_imm_int64(&b, 0x1000));

      switch (target) {
      case 0:
         agx_nir_lower_subgroups(b.shader);
         break;
      case 1:
         agx_nir_lower_subgroups_g17p(b.shader);
         break;
      default:
         agx_nir_lower_subgroups_m5(b.shader, true, true);
         break;
      }
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "partition ballot shuffle");

      unsigned shuffles = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            shuffles += instr->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(instr)->intrinsic ==
                           nir_intrinsic_shuffle;
         }
      }
      EXPECT_EQ(shuffles, 0u);

      /* The per-subset shuffle reads each lane of its quad (4), the uniform
       * one reads the last active lane once (1). Folding the per-subset
       * shuffle into a single read_invocation would leave 2.
       */
      EXPECT_EQ(read_invocations_in_store_block(b.shader), 5u);
      ralloc_free(b.shader);
   }
}
