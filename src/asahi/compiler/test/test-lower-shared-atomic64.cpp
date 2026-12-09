/* SPDX-License-Identifier: MIT */
/*
 * Tests for agx_nir_lower_shared_atomic64(): 64-bit threadgroup atomics and
 * atomic loads/stores lowered to workgroup-private 32-bit spinlocks.
 */
#include <cstdlib>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_debug.h"
#include "agx_nir.h"
#include "agx_nir_m5_mesh.h"
}

namespace {

nir_builder
make_cs(unsigned shared_size, unsigned wg_x = 64, bool var_wg = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared_atomic64");
   b.shader->info.shared_size = shared_size;
   b.shader->info.workgroup_size[0] = wg_x;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = var_wg;
   b.shader->info.io_lowered = true;
   return b;
}

unsigned
count_intr(const nir_shader *s, nir_intrinsic_op op, unsigned bit_size = 0)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            if (bit_size) {
               const unsigned bs = (op == nir_intrinsic_store_shared ||
                                    op == nir_intrinsic_store_task_payload)
                                      ? nir_src_bit_size(intr->src[0])
                                      : intr->def.bit_size;
               if (bs != bit_size)
                  continue;
            }
            ++n;
         }
      }
   }
   return n;
}

TEST(SharedAtomic64, NoOpWithoutAtomic64)
{
   nir_builder b = make_cs(64);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, idx, 3);
   /* Ordinary (non-atomic) 64-bit shared load/store and 32-bit shared atomic. */
   nir_def *v = nir_load_shared(&b, 1, 64, off, .base = 0, .align_mul = 8);
   nir_store_shared(&b, v, off, .base = 0, .write_mask = 1, .align_mul = 8);
   nir_def *a32 = nir_shared_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                    .base = 0, .atomic_op = nir_atomic_op_iadd);
   nir_store_shared(&b, a32, nir_imm_int(&b, 0), .base = 0, .write_mask = 1,
                    .align_mul = 4);

   EXPECT_FALSE(agx_nir_lower_shared_atomic64(b.shader));
   EXPECT_EQ(b.shader->info.shared_size, 64u);
   nir_validate_shader(b.shader, "noop");
   ralloc_free(b.shader);
}

TEST(SharedAtomic64, LockSizingClampsToWorkgroupAndHeadroom)
{
   /* 1. Large workgroup, plenty of headroom -> 64 locks (256 B). */
   {
      nir_builder b = make_cs(64, 128);
      nir_def *r = nir_shared_atomic(
         &b, 64, nir_imm_int(&b, 0), nir_imm_int64(&b, 1), .base = 0,
         .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 8);
      EXPECT_TRUE(agx_nir_lower_shared_atomic64(b.shader));
      EXPECT_EQ(b.shader->info.shared_size, 64u + 256u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic, 64), 0u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic_swap, 32), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic, 32), 1u);
      nir_validate_shader(b.shader, "64locks");
      /* Idempotent on second call. */
      EXPECT_FALSE(agx_nir_lower_shared_atomic64(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Small workgroup (8 threads) -> 8 locks (32 B). */
   {
      nir_builder b = make_cs(16, 8);
      nir_def *r = nir_shared_atomic(
         &b, 64, nir_imm_int(&b, 0), nir_imm_int64(&b, 1), .base = 0,
         .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 8);
      EXPECT_TRUE(agx_nir_lower_shared_atomic64(b.shader));
      EXPECT_EQ(b.shader->info.shared_size, 16u + 32u);
      nir_validate_shader(b.shader, "8locks");
      ralloc_free(b.shader);
   }

   /* 3. Tight headroom: 32752 B used -> 16 B left -> 4 locks (32768 B total). */
   {
      nir_builder b = make_cs(32752, 64);
      nir_def *r = nir_shared_atomic(
         &b, 64, nir_imm_int(&b, 0), nir_imm_int64(&b, 1), .base = 0,
         .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 8);
      EXPECT_TRUE(agx_nir_lower_shared_atomic64(b.shader));
      EXPECT_EQ(b.shader->info.shared_size, 32768u);
      nir_validate_shader(b.shader, "tight4");
      ralloc_free(b.shader);
   }

   /* 4. Tightest headroom: 32764 B used -> 4 B left -> 1 lock (32768 B total). */
   {
      nir_builder b = make_cs(32764, 64);
      nir_def *r = nir_shared_atomic(
         &b, 64, nir_imm_int(&b, 0), nir_imm_int64(&b, 1), .base = 0,
         .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 8);
      EXPECT_TRUE(agx_nir_lower_shared_atomic64(b.shader));
      EXPECT_EQ(b.shader->info.shared_size, 32768u);
      nir_validate_shader(b.shader, "tight1");
      ralloc_free(b.shader);
   }

   /* 5. Variable workgroup size emits strided init loop using load_workgroup_size. */
   {
      nir_builder b = make_cs(64, 0, true);
      nir_def *r = nir_shared_atomic(
         &b, 64, nir_imm_int(&b, 0), nir_imm_int64(&b, 1), .base = 0,
         .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 8);
      EXPECT_TRUE(agx_nir_lower_shared_atomic64(b.shader));
      EXPECT_EQ(b.shader->info.shared_size, 64u + 256u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_workgroup_size), 1u);
      nir_validate_shader(b.shader, "varwg");
      ralloc_free(b.shader);
   }
}

TEST(SharedAtomic64, CompilesEndToEndOnAgx3bAndAgx3c)
{
   static const struct {
      const char *name;
      enum agx_chip chip;
      enum agx_isa_encoding enc;
   } targets[] = {
      {"G15S_AGX3B", AGX_CHIP_G15S, AGX_ISA_ENCODING_AGX3B},
      {"G16G_AGX3B", AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B},
      {"G17P_AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {"G17S_AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };

   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_umin,
      nir_atomic_op_imax, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_xchg,
   };

   for (const auto &t : targets) {
      for (nir_atomic_op op : ops) {
         nir_builder b = make_cs(256, 64);
         nir_def *idx = nir_load_local_invocation_index(&b);
         nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 31), 3);
         nir_def *val = nir_u2u64(&b, idx);
         nir_def *old = nir_shared_atomic(&b, 64, off, val, .base = 0,
                                          .atomic_op = op);
         nir_store_global(&b, old, nir_imm_int64(&b, 0x10000), .write_mask = 1,
                          .align_mul = 8);

         struct agx_shader_key key = {};
         key.dev.chip = t.chip;
         key.dev.encoding = t.enc;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " op=" << op;
         ASSERT_NE(part.binary, nullptr) << t.name << " op=" << op;
         EXPECT_EQ(part.info.local_size, 256u + 256u) << t.name;
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* Also test cmpxchg, atomic load, and atomic store in one shader. */
      nir_builder b = make_cs(128, 32);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 15), 3);
      nir_def *v64 = nir_u2u64(&b, idx);
      nir_store_shared(&b, v64, off, .base = 0, .access = ACCESS_ATOMIC, .write_mask = 1,
                       .align_mul = 8);
      nir_def *ld = nir_load_shared(&b, 1, 64, off, .base = 0, .access = ACCESS_ATOMIC,
                                    .align_mul = 8);
      nir_def *sw = nir_shared_atomic_swap(
         &b, 64, off, ld, nir_iadd_imm(&b, ld, 1), .base = 0,
         .atomic_op = nir_atomic_op_cmpxchg);
      nir_store_global(&b, sw, nir_imm_int64(&b, 0x20000), .write_mask = 1,
                       .align_mul = 8);

      struct agx_shader_key key = {};
      key.dev.chip = t.chip;
      key.dev.encoding = t.enc;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << t.name;
      ASSERT_NE(part.binary, nullptr) << t.name;
      EXPECT_EQ(part.info.local_size, 128u + 128u) << t.name;
      free(part.binary);
      ralloc_free(b.shader);
   }
}


TEST(SharedAtomic64, TaskAndMeshPreprocessAndCompile)
{
   static const struct {
      const char *name;
      enum agx_chip chip;
      enum agx_isa_encoding enc;
      mesa_shader_stage stage;
   } cases[] = {
      {"G17P_TASK", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, MESA_SHADER_TASK},
      {"G17S_TASK", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, MESA_SHADER_TASK},
      {"G17P_MESH", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, MESA_SHADER_MESH},
      {"G17S_MESH", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, MESA_SHADER_MESH},
   };

   for (const auto &c : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         c.stage, &agx_nir_options, "%s", c.name);
      b.shader->info.shared_size = 128;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 15), 3);
      nir_def *old = nir_shared_atomic(
         &b, 64, off, nir_u2u64(&b, idx), .base = 0,
         .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, old, nir_imm_int64(&b, 0x30000), .write_mask = 1,
                       .align_mul = 8);

      if (c.enc == AGX_ISA_ENCODING_AGX3C)
         agx_preprocess_nir_m5_chip(b.shader, c.chip);
      else
         agx_preprocess_nir_native(b.shader, c.chip);

      /* Preprocess must have lowered 64-bit shared atomics before element-index
       * conversion and expanded shared_size by 32 locks (128 B). */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic, 64), 0u)
         << c.name;
      EXPECT_EQ(b.shader->info.shared_size, 128u + 128u) << c.name;
      nir_validate_shader(b.shader, c.name);
      ralloc_free(b.shader);
   }
}


TEST(SharedAtomic64, SkipsFloat64SharedAtomics)
{
   nir_builder b = make_cs(64);
   nir_def *off = nir_imm_int(&b, 0);
   nir_def *v = nir_imm_double(&b, 1.0);
   nir_def *a = nir_shared_atomic(&b, 64, off, v, .base = 0,
                                  .atomic_op = nir_atomic_op_fadd);
   nir_def *c = nir_shared_atomic_swap(&b, 64, off, a, v, .base = 0,
                                       .atomic_op = nir_atomic_op_fcmpxchg);
   nir_store_global(&b, c, nir_imm_int64(&b, 0x1000), .write_mask = 1,
                    .align_mul = 8);

   EXPECT_FALSE(agx_nir_lower_shared_atomic64(b.shader));
   EXPECT_EQ(b.shader->info.shared_size, 64u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic, 64), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic_swap, 64), 1u);
   nir_validate_shader(b.shader, "skip_fp64");
   ralloc_free(b.shader);
}

TEST(SharedAtomic64, OverflowUsesDeviceLockAtFull32KiB)
{
   static const struct {
      const char *name;
      enum agx_chip chip;
      enum agx_isa_encoding enc;
   } targets[] = {
      {"G15S_AGX3B", AGX_CHIP_G15S, AGX_ISA_ENCODING_AGX3B},
      {"G16G_AGX3B", AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B},
      {"G17P_AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {"G17S_AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };

   for (unsigned user_B : {32765u, 32768u}) {
      for (const auto &t : targets) {
         nir_builder b = make_cs(user_B, 64);
         nir_def *idx = nir_load_local_invocation_index(&b);
         nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 31), 3);
         nir_def *old = nir_shared_atomic(&b, 64, off, nir_u2u64(&b, idx),
                                          .base = 0,
                                          .atomic_op = nir_atomic_op_iadd);
         nir_store_global(&b, old, nir_imm_int64(&b, 0x40000), .write_mask = 1,
                          .align_mul = 8);

         EXPECT_TRUE(agx_nir_lower_shared_atomic64_ex(b.shader, 0x400u))
            << t.name << " user_B=" << user_B;
         EXPECT_EQ(b.shader->info.shared_size, user_B) << t.name;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic, 64), 0u);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_root_agx), 1u);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 32), 1u);
         nir_validate_shader(b.shader, "overflow_32k");

         /* Simulate lower_uniforms replacing load_root_agx with a uniform load
          * so agx_compile_shader_nir() compiles end-to-end. */
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_root_agx) {
                     nir_builder rb = nir_builder_at(nir_before_instr(instr));
                     nir_def_replace(&intr->def,
                                     nir_load_preamble(&rb, 1, 64, .base = 0));
                  }
               }
            }
         }

         struct agx_shader_key key = {};
         key.dev.chip = t.chip;
         key.dev.encoding = t.enc;
         key.reserved_preamble = 4;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " user_B=" << user_B;
         ASSERT_NE(part.binary, nullptr) << t.name;
         EXPECT_EQ(part.info.local_size, user_B) << t.name;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

nir_builder
make_task(unsigned payload_B, unsigned shared_size = 0, unsigned wg_x = 32)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "task_payload_atomic64");
   b.shader->info.shared_size = shared_size;
   b.shader->info.task_payload_size = payload_B;
   b.shader->info.workgroup_size[0] = wg_x;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.io_lowered = true;
   return b;
}

/* Task payload memory is workgroup-private like shared memory: its 64-bit
 * atomics and atomic loads/stores take the same workgroup locks, and the
 * protected accesses stay 32-bit task payload accesses. 32-bit payload
 * atomics and plain 64-bit payload accesses are left alone. */
TEST(SharedAtomic64, TaskPayloadAtomic64TakesWorkgroupLocks)
{
   nir_builder b = make_task(256);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 15), 3);
   nir_def *add = nir_task_payload_atomic(&b, 64, off, nir_u2u64(&b, idx),
                                          .base = 128,
                                          .atomic_op = nir_atomic_op_iadd);
   nir_def *swap = nir_task_payload_atomic_swap(
      &b, 64, off, add, nir_iadd_imm(&b, add, 1), .base = 128,
      .atomic_op = nir_atomic_op_cmpxchg);
   nir_def *ld = nir_load_task_payload(&b, 1, 64, off, .base = 128,
                                       .access = ACCESS_ATOMIC, .align_mul = 8);
   nir_store_task_payload(&b, nir_iadd(&b, swap, ld), off, .base = 128,
                          .access = ACCESS_ATOMIC, .write_mask = 1,
                          .align_mul = 8);
   nir_def *a32 = nir_task_payload_atomic(&b, 32, nir_imm_int(&b, 0),
                                          nir_imm_int(&b, 1),
                                          .atomic_op = nir_atomic_op_iadd);
   nir_def *plain = nir_load_task_payload(&b, 1, 64, nir_imm_int(&b, 8),
                                          .align_mul = 8);
   nir_store_task_payload(&b, nir_iadd(&b, plain, nir_u2u64(&b, a32)),
                          nir_imm_int(&b, 16), .write_mask = 1,
                          .align_mul = 8);
   nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 1, 1, 1));

   EXPECT_TRUE(agx_nir_lower_shared_atomic64_ex(b.shader, 0x400u));
   nir_validate_shader(b.shader, "task payload atomic64");

   /* 32 threads -> 32 workgroup locks (128 B) in shared memory. */
   EXPECT_EQ(b.shader->info.shared_size, 128u);
   EXPECT_EQ(b.shader->info.task_payload_size, 256u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_task_payload_atomic, 64), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_task_payload_atomic_swap, 64),
             0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_task_payload_atomic, 32), 1u);
   /* One lock acquire and one release per lowered access. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic_swap, 32), 4u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic, 32), 4u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_root_agx), 0u);
   /* Two words read by the add, the swap and the atomic load; two written by
    * the add, the swap and the atomic store. The plain accesses stay. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_task_payload, 32), 6u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_task_payload, 32), 6u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_task_payload, 64), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_task_payload, 64), 1u);

   EXPECT_FALSE(agx_nir_lower_shared_atomic64_ex(b.shader, 0x400u));
   ralloc_free(b.shader);
}

/* M5 native task shaders keep the payload in device memory
 * (agx_nir_lower_m5_task()), where a 64-bit payload atomic would become a
 * 64-bit device atomic that AGX3C cannot encode. Lowered to the workgroup
 * locks first, every 64-bit integer payload atomic compiles. */
TEST(SharedAtomic64, M5TaskPayloadAtomic64Compiles)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_umin,
      nir_atomic_op_imax, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_xchg,
      nir_atomic_op_cmpxchg,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = make_task(256);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 15), 3);
      nir_def *val = nir_u2u64(&b, idx);
      nir_def *old =
         op == nir_atomic_op_cmpxchg
            ? nir_task_payload_atomic_swap(&b, 64, off, val,
                                           nir_iadd_imm(&b, val, 1),
                                           .atomic_op = op)
            : nir_task_payload_atomic(&b, 64, off, val, .atomic_op = op);
      nir_store_global(&b, old,
                       nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                                nir_u2u64(&b, nir_ishl_imm(&b, idx, 3))),
                       .write_mask = 1, .align_mul = 8);
      nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 1, 1, 1));

      ASSERT_TRUE(agx_nir_lower_shared_atomic64_ex(b.shader, 0)) << op;
      ASSERT_TRUE(agx_nir_lower_m5_task(b.shader, 16384, false)) << op;
      nir_validate_shader(b.shader, "m5 task payload atomic64");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 0u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 64),
                0u);
      agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G17S);

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G17S;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.reserved_preamble = 16;
      key.no_preamble = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << "op=" << op << ": " << agx_last_compile_refusal();
      ASSERT_NE(part.binary, nullptr);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

} // namespace
