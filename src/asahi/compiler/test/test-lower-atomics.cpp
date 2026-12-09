/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static unsigned
count_intrinsics(nir_shader *s, nir_intrinsic_op op, unsigned bit_size)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            if (bit_size && intr->def.bit_size != bit_size)
               continue;
            count++;
         }
      }
   }
   return count;
}

static bool
all_32bit_shifts_have_32bit_count(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op == nir_op_ishl || alu->op == nir_op_ushr) &&
                alu->def.bit_size == 32 &&
                nir_src_bit_size(alu->src[1].src) != 32)
               return false;
         }
      }
   }
   return true;
}

TEST(LowerAtomics, GlobalFloat16Ops)
{
   const nir_atomic_op ops[] = {
      nir_atomic_op_fadd,
      nir_atomic_op_fmin,
      nir_atomic_op_fmax,
      nir_atomic_op_xchg,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "global-f16-atomic");
      nir_def *addr =
         nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 8);
      nir_def *val = nir_imm_float16(&b, 1.5f);
      nir_def *res = nir_global_atomic(&b, 16, addr, val, .atomic_op = op);
      nir_store_global(&b, res, addr, .align_mul = 2);

      EXPECT_TRUE(agx_nir_lower_atomics(b.shader, true));
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic, 0), 0u);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global, 32), 1u);
      EXPECT_TRUE(all_32bit_shifts_have_32bit_count(b.shader));
      nir_validate_shader(b.shader, "global-f16-atomic");
      ralloc_free(b.shader);
   }
}

TEST(LowerAtomics, SharedFloat16AlignsBaseSizeAndShift)
{
   const unsigned addr_bits_list[] = {16, 32};
   const nir_atomic_op ops[] = {
      nir_atomic_op_fadd,
      nir_atomic_op_fmin,
      nir_atomic_op_fmax,
      nir_atomic_op_xchg,
   };

   for (unsigned addr_bits : addr_bits_list) {
      for (nir_atomic_op op : ops) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "shared-f16-atomic");
         b.shader->info.shared_size = 6;
         b.shader->info.shared_element_index_agx = true;

         nir_def *addr = nir_load_push_constant(
            &b, 1, addr_bits, nir_imm_int(&b, 0), .range = 4);
         nir_def *val = nir_imm_float16(&b, 2.0f);
         nir_def *res = nir_shared_atomic(&b, 16, addr, val, .base = 2,
                                          .atomic_op = op);
         nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 2);

         EXPECT_TRUE(agx_nir_lower_atomics(b.shader, true));
         EXPECT_EQ(b.shader->info.shared_size, 8u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic, 0), 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_shared_atomic_swap, 32), 1u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_shared, 32), 1u);
         EXPECT_TRUE(all_32bit_shifts_have_32bit_count(b.shader));

         /* With shared_element_index_agx set, the initial 32-bit load_shared
          * must scale its byte offset by >> 2 while shared_atomic_swap stays
          * byte-addressed with base == 0. */
         bool saw_scaled_load = false;
         bool saw_byte_swap = false;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_shared) {
                     EXPECT_EQ(nir_intrinsic_base(intr), 0u);
                     nir_scalar off = nir_scalar_resolved(intr->src[0].ssa, 0);
                     if (nir_scalar_is_alu(off) &&
                         nir_scalar_alu_op(off) == nir_op_ushr) {
                        nir_scalar amt = nir_scalar_chase_alu_src(off, 1);
                        if (nir_scalar_is_const(amt) &&
                            nir_scalar_as_uint(amt) == 2)
                           saw_scaled_load = true;
                     }
                  } else if (intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
                     EXPECT_EQ(nir_intrinsic_base(intr), 0u);
                     saw_byte_swap = true;
                  }
               }
            }
         }
         EXPECT_TRUE(saw_scaled_load);
         EXPECT_TRUE(saw_byte_swap);
         nir_validate_shader(b.shader, "shared-f16-atomic");
         ralloc_free(b.shader);
      }
   }
}

TEST(LowerAtomics, GlobalFloat32NativeFaddPreserved)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "global-f32-fadd");
   nir_def *addr =
      nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 8);
   nir_def *res = nir_global_atomic(&b, 32, addr, nir_imm_float(&b, 1.0f),
                                    .atomic_op = nir_atomic_op_fadd);
   nir_store_global(&b, res, addr, .align_mul = 4);

   EXPECT_FALSE(agx_nir_lower_atomics(b.shader, true));
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic, 32), 1u);
   EXPECT_TRUE(agx_nir_lower_atomics(b.shader, false));
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
   nir_validate_shader(b.shader, "global-f32-fadd");
   ralloc_free(b.shader);
}
