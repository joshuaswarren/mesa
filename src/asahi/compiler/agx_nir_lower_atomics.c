/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "agx_nir.h"

static bool
needs_cas_loop(const nir_intrinsic_instr *intr, bool native_fadd)
{
   if (intr->intrinsic != nir_intrinsic_global_atomic &&
       intr->intrinsic != nir_intrinsic_shared_atomic)
      return false;

   if (intr->def.bit_size == 16)
      return true;

   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_fadd:
      return intr->def.bit_size != 32 || !native_fadd ||
             intr->intrinsic == nir_intrinsic_shared_atomic;
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      return true;
   default:
      return false;
   }
}

static nir_def *
load_current(nir_builder *b, bool is_shared, nir_def *addr, unsigned base,
             unsigned bit_size, enum gl_access_qualifier access)
{
   if (is_shared) {
      /* On AGX3 after agx_nir_lower_shared_element_index(), ordinary
       * load_shared offsets count scalar elements while shared atomics stay
       * byte-addressed; scale the initial load offset to match. */
      nir_def *load_addr =
         b->shader->info.shared_element_index_agx
            ? nir_ushr_imm(b, addr, util_logbase2(bit_size / 8))
            : addr;
      return nir_load_shared(b, 1, bit_size, load_addr,
                             .base = base,
                             .align_mul = bit_size / 8,
                             .access = access | ACCESS_ATOMIC);
   }

   return nir_load_global(b, 1, bit_size, addr,
                          .align_mul = bit_size / 8,
                          .access = access | ACCESS_ATOMIC | ACCESS_COHERENT);
}

static nir_def *
compare_swap(nir_builder *b, bool is_shared, nir_def *addr, unsigned base,
             unsigned bit_size, enum gl_access_qualifier access,
             nir_def *compare, nir_def *replacement)
{
   if (is_shared) {
      return nir_shared_atomic_swap(b, bit_size, addr, compare, replacement,
                                    .base = base,
                                    .atomic_op = nir_atomic_op_cmpxchg,
                                    .access = access);
   }

   return nir_global_atomic_swap(b, bit_size, addr, compare, replacement,
                                 .atomic_op = nir_atomic_op_cmpxchg,
                                 .access = access);
}

static bool
lower_16bit_atomic(nir_builder *b, nir_intrinsic_instr *intr)
{
   const bool is_shared = intr->intrinsic == nir_intrinsic_shared_atomic;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_def *operand = intr->src[1].ssa;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *full_addr =
      is_shared ? nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr))
                : intr->src[0].ssa;
   nir_def *aligned = nir_iand_imm(b, full_addr, ~(uint64_t)3);
   nir_def *shift =
      nir_u2u32(b, nir_ishl_imm(b, nir_iand_imm(b, full_addr, 2), 3));
   if (is_shared) {
      b->shader->info.shared_size =
         ALIGN_POT(b->shader->info.shared_size, 4);
   }

   nir_def *mask = nir_ishl(b, nir_imm_int(b, 0xffff), shift);
   nir_def *inv_mask = nir_inot(b, mask);
   nir_def *initial = load_current(b, is_shared, aligned, 0, 32, access);

   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_loop *loop = nir_push_loop(b);
   nir_phi_instr_add_src(phi, nir_def_block(initial), initial);
   nir_def *old_word = &phi->def;
   nir_def *old16 = nir_u2u16(b, nir_ushr(b, old_word, shift));
   nir_def *new16 =
      op == nir_atomic_op_xchg
         ? operand
         : nir_build_alu2(b, nir_atomic_op_to_alu(op), old16, operand);
   nir_def *new_word =
      nir_ior(b, nir_iand(b, old_word, inv_mask),
              nir_ishl(b, nir_u2u32(b, new16), shift));
   nir_def *seen_word =
      compare_swap(b, is_shared, aligned, 0, 32, access, old_word, new_word);
   nir_break_if(b, nir_ieq(b, seen_word, old_word));
   nir_phi_instr_add_src(phi, nir_loop_last_block(loop), seen_word);
   nir_pop_loop(b, loop);

   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &phi->instr);

   b->cursor = nir_after_cf_node(&loop->cf_node);
   nir_def *result16 = nir_u2u16(b, nir_ushr(b, seen_word, shift));
   nir_def_replace(&intr->def, result16);
   return true;
}

static bool
lower(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!needs_cas_loop(intr, *(bool *)data))
      return false;

   if (intr->def.bit_size == 16)
      return lower_16bit_atomic(b, intr);

   const bool is_shared = intr->intrinsic == nir_intrinsic_shared_atomic;
   const unsigned base = is_shared ? nir_intrinsic_base(intr) : 0;
   const unsigned bit_size = intr->def.bit_size;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);

   b->cursor = nir_before_instr(&intr->instr);

   const nir_op alu_op = nir_atomic_op_to_alu(nir_intrinsic_atomic_op(intr));
   nir_def *operand = intr->src[1].ssa;
   nir_def *initial =
      load_current(b, is_shared, intr->src[0].ssa, base, bit_size, access);

   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, bit_size);

   nir_loop *loop = nir_push_loop(b);
   nir_phi_instr_add_src(phi, nir_def_block(initial), initial);
   nir_def *old = &phi->def;
   nir_def *updated = nir_build_alu2(b, alu_op, old, operand);
   nir_def *seen =
      compare_swap(b, is_shared, intr->src[0].ssa, base, bit_size, access, old,
                   updated);
   nir_break_if(b, nir_ieq(b, seen, old));
   nir_phi_instr_add_src(phi, nir_loop_last_block(loop), seen);
   nir_pop_loop(b, loop);

   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &phi->instr);

   nir_def_replace(&intr->def, seen);
   return true;
}

bool
agx_nir_lower_atomics(nir_shader *s, bool native_fadd)
{
   return nir_shader_intrinsics_pass(s, lower, nir_metadata_none,
                                     &native_fadd);
}
