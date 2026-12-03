/*
 * Copyright 2024 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * AGX shuffle instructions read indices to shuffle with from the entire quad
 * and accumulate them. That means that an inactive thread anywhere in the quad
 * can make the whole shuffle undefined! To workaround, we reserve a scratch
 * register which we keep zero throughout the program... except for when
 * actually shuffling, when we copy the shuffle index into it for the
 * operation. This ensures that inactive threads read 0 for their index and
 * hence do not contribute to the accumulated index. AGX2 uses r0h, while
 * AGX3's full-width register-lane form uses the separately reserved r1.
 *
 * Zero it again right after the last shuffle of the block rather than at the
 * end of the block. Nothing else reads the scratch register, so this is the
 * same for every later shuffle, but it keeps the zeroing out of a vertex
 * shader's terminal output bundle: the outputs are moved to the end of the
 * last block ahead of STOP, and AGX3 encodes them only when nothing but STOP
 * follows them.
 */
void
agx_lower_divergent_shuffle(agx_context *ctx)
{
   agx_builder b = agx_init_builder(ctx, agx_before_function(ctx));
   /* Keep AGX3 off r0: its low half is the control-flow nesting counter. */
   const bool agx3 = ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2;
   agx_index scratch =
      agx_register(agx3 ? 2 : 1, agx3 ? AGX_SIZE_32 : AGX_SIZE_16);

   assert(ctx->any_quad_divergent_shuffle);
   agx_mov_imm_to(&b, scratch, 0);

   agx_foreach_block(ctx, block) {
      agx_instr *last_shuffle = NULL;

      agx_foreach_instr_in_block_safe(block, I) {
         if (agx_is_shuffle(I) && I->src[1].type == AGX_INDEX_REGISTER) {
            assert(I->dest[0].value != scratch.value);
            assert(I->src[0].value != scratch.value);
            assert(I->src[1].value != scratch.value);

            /* Use scratch register for our input, then zero it at the end of
             * the block so all inactive threads read zero.
             */
            b.cursor = agx_before_instr(I);
            agx_mov_to(&b, scratch, I->src[1]);
            last_shuffle = I;

            I->src[1] = scratch;
         }
      }

      if (last_shuffle) {
         b.cursor = agx_after_instr(last_shuffle);
         agx_mov_imm_to(&b, scratch, 0);
      }
   }
}
