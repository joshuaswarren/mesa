/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_nir_shared_zero_init.h"
#include "nir_builder.h"

static unsigned tests, failures;

#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL %s line%d\n", name, __LINE__);                           \
      } else {                                                                 \
         printf("PASS %s\n", name);                                            \
      }                                                                        \
   } while (0)

static nir_builder
new_cs(uint16_t wx, uint16_t wy, uint16_t wz, uint32_t shared_size)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "shared-zero-init-test");
   b.shader->info.workgroup_size[0] = wx;
   b.shader->info.workgroup_size[1] = wy;
   b.shader->info.workgroup_size[2] = wz;
   b.shader->info.shared_size = shared_size;
   b.shader->info.zero_initialize_shared_memory = true;
   return b;
}

static void
emit_wg_shared_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

/* Conv2D horizontal pattern: wg=(16,16,1), shared=2048B,
 * for (k = lid.x; k < 32; k += 16) shared[(lid.y * 32 + k) * 4] = val; */
static void
test_conv2d_horizontal(void)
{
   nir_builder b = new_cs(16, 16, 1, 2048);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lx = nir_channel(&b, lid, 0);
   nir_def *ly = nir_channel(&b, lid, 1);

   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_store_var(&b, k_var, lx, 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_break_if(&b, nir_ige_imm(&b, k, 32));
      nir_def *off =
         nir_ishl_imm(&b, nir_iadd(&b, nir_imul_imm(&b, ly, 32), k), 2);
      nir_store_shared(&b, nir_imm_int(&b, 42), off, .write_mask = 0x1,
                       .align_mul = 4);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 16), 0x1);
   }
   nir_pop_loop(&b, loop);
   emit_wg_shared_barrier(&b);

   nir_lower_vars_to_ssa(b.shader);
   T("conv2d horizontal loop covers full 2048B",
     hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

/* Conv2D vertical pattern: wg=(16,16,1), shared=2048B,
 * for (k = lid.y; k < 32; k += 16) shared[((k << 4) | lid.x) << 2] = val; */
static void
test_conv2d_vertical_ior(void)
{
   nir_builder b = new_cs(16, 16, 1, 2048);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lx = nir_channel(&b, lid, 0);
   nir_def *ly = nir_channel(&b, lid, 1);

   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_store_var(&b, k_var, ly, 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_break_if(&b, nir_uge_imm(&b, k, 32));
      nir_def *off =
         nir_ishl_imm(&b, nir_ior(&b, nir_ishl_imm(&b, k, 4), lx), 2);
      nir_store_shared(&b, nir_imm_int(&b, 7), off, .write_mask = 0x1,
                       .align_mul = 4);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 16), 0x1);
   }
   nir_pop_loop(&b, loop);
   emit_wg_shared_barrier(&b);

   nir_lower_vars_to_ssa(b.shader);
   T("conv2d vertical loop with ior covers full 2048B",
     hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

/* The vertical fill as DXVK emits it: the shared byte offset is
 * amul((lid.y << 5) + k, 4), with k counting from lid.x by 16 below 32. */
static void
test_conv2d_dxvk_amul(void)
{
   nir_builder b = new_cs(16, 16, 1, 2048);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lx = nir_channel(&b, lid, 0);
   nir_def *ly = nir_channel(&b, lid, 1);

   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_store_var(&b, k_var, lx, 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_break_if(&b, nir_ige_imm(&b, k, 32));
      nir_def *row = nir_iadd(&b, nir_ishl_imm(&b, ly, 5), k);
      nir_def *off = nir_iadd(&b, nir_imm_int(&b, 0),
                              nir_amul(&b, row, nir_imm_int(&b, 4)));
      nir_store_shared(&b, nir_imm_int(&b, 3), off, .write_mask = 0x1,
                       .align_mul = 4);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 16), 0x1);
   }
   nir_pop_loop(&b, loop);
   emit_wg_shared_barrier(&b);

   nir_lower_vars_to_ssa(b.shader);
   T("DXVK amul-scaled fill covers full 2048B",
     hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);

   /* Same shape with a 3-byte stride leaves gaps: keep the zero-fill. */
   b = new_cs(16, 16, 1, 2048);
   lid = nir_load_local_invocation_id(&b);
   lx = nir_channel(&b, lid, 0);
   ly = nir_channel(&b, lid, 1);
   k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_store_var(&b, k_var, lx, 0x1);
   loop = nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_break_if(&b, nir_ige_imm(&b, k, 32));
      nir_def *row = nir_iadd(&b, nir_ishl_imm(&b, ly, 5), k);
      nir_def *off = nir_amul(&b, row, nir_imm_int(&b, 2));
      nir_store_shared(&b, nir_imm_int(&b, 3), off, .write_mask = 0x1,
                       .align_mul = 4);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 16), 0x1);
   }
   nir_pop_loop(&b, loop);
   emit_wg_shared_barrier(&b);
   nir_lower_vars_to_ssa(b.shader);
   T("amul fill with a short stride keeps zero-init",
     !hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

/* Straight-line vec4 init by local_invocation_index. */
static void
test_direct_vec4_init(void)
{
   nir_builder b = new_cs(64, 1, 1, 1024);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, idx, 4);
   nir_store_shared(&b, nir_imm_ivec4(&b, 1, 2, 3, 4), off, .write_mask = 0xf,
                    .align_mul = 16);
   emit_wg_shared_barrier(&b);

   T("direct vec4 local_invocation_index init covers 1024B",
     hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

/* Negative tests: partial coverage, pre-barrier read, atomic, conditional
 * store, missing barrier, non-shared barrier. */
static void
test_negative_cases(void)
{
   /* 1. Missing 4 bytes (shared=2052B, loop only covers 2048B). */
   {
      nir_builder b = new_cs(16, 16, 1, 2052);
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *lx = nir_channel(&b, lid, 0);
      nir_def *ly = nir_channel(&b, lid, 1);
      nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
      nir_store_var(&b, k_var, lx, 0x1);
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, k_var);
         nir_break_if(&b, nir_ige_imm(&b, k, 32));
         nir_def *off =
            nir_ishl_imm(&b, nir_iadd(&b, nir_imul_imm(&b, ly, 32), k), 2);
         nir_store_shared(&b, nir_imm_int(&b, 1), off, .write_mask = 0x1,
                          .align_mul = 4);
         nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 16), 0x1);
      }
      nir_pop_loop(&b, loop);
      emit_wg_shared_barrier(&b);
      nir_lower_vars_to_ssa(b.shader);
      T("partial coverage keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Read before barrier. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_def *old = nir_load_shared(&b, 1, 32, off, .align_mul = 4);
      nir_store_shared(&b, nir_iadd_imm(&b, old, 1), off, .write_mask = 0x1,
                       .align_mul = 4);
      emit_wg_shared_barrier(&b);
      T("load_shared before barrier keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Atomic before barrier. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_shared_atomic(&b, 32, off, nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                       .align_mul = 4);
      emit_wg_shared_barrier(&b);
      T("shared_atomic before barrier keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Conditional store. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_push_if(&b, nir_ult_imm(&b, idx, 64));
      nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_wg_shared_barrier(&b);
      T("conditional store keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. Non-shared barrier only. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                       .align_mul = 4);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_ssbo);
      T("non-shared barrier keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }
}

/* Store idx-strided dwords at ishl(idx, 2) + extra over a 256 B tile, so the
 * tile is covered exactly when the evaluator reads extra as 0. */
static bool
dword_fill_with_offset(nir_def *(*extra)(nir_builder *b, nir_def *base))
{
   nir_builder b = new_cs(64, 1, 1, 256);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = extra(&b, nir_ishl_imm(&b, idx, 2));
   nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                    .align_mul = 4);
   emit_wg_shared_barrier(&b);
   bool full = hk_nir_shared_memory_fully_initialized(b.shader);
   ralloc_free(b.shader);
   return full;
}

/* base + 4 + i2i32(-4 as i16): sign-extended this is base. */
static nir_def *
add_i2i32_minus4(nir_builder *b, nir_def *base)
{
   nir_def *m4 = nir_i2i32(b, nir_imm_intN_t(b, 0xfffc, 16));
   return nir_iadd(b, nir_iadd_imm(b, base, 4), m4);
}

/* base + i2i32(0xffff as i16) + 0xffff0001: sign-extended this is
 * base + 0xffff0000, out of range. Zero-extended it would wrap to base. */
static nir_def *
add_i2i32_minus1_wrap(nir_builder *b, nir_def *base)
{
   nir_def *m1 = nir_i2i32(b, nir_imm_intN_t(b, 0xffff, 16));
   return nir_iadd(b, base, nir_iadd_imm(b, m1, 0xffff0001u));
}

/* u2u32(iadd16(u2u16(base), 0xff80)) - 0xff80: 16-bit wrap-around makes this
 * base - 0x10000 for base >= 0x80. Evaluated at 32 bits it would be base. */
static nir_def *
add_16bit_iadd_wrap(nir_builder *b, nir_def *base)
{
   nir_def *sum16 = nir_iadd(b, nir_u2u16(b, base),
                             nir_imm_intN_t(b, 0xff80, 16));
   return nir_isub(b, nir_u2u32(b, sum16), nir_imm_int(b, 0xff80));
}

/* base + u2u32(0x100000000 as u64): 64-bit constants are not evaluated. */
static nir_def *
add_u2u32_64bit_const(nir_builder *b, nir_def *base)
{
   return nir_iadd(b, base, nir_u2u32(b, nir_imm_int64(b, 0x100000000ll)));
}

static void
test_eval_widths(void)
{
   T("i2i32 of a negative i16 sign-extends",
     dword_fill_with_offset(add_i2i32_minus4));
   T("i2i32 of 0xffff_i16 is -1, not 65535",
     !dword_fill_with_offset(add_i2i32_minus1_wrap));
   T("16-bit iadd is not evaluated as 32-bit",
     !dword_fill_with_offset(add_16bit_iadd_wrap));
   T("64-bit constant is rejected",
     !dword_fill_with_offset(add_u2u32_64bit_const));
}

/* Loop bound uge(k, i2i32(0xffff_i16)) is 0xffffffff, not 65535. Read as
 * 65535, k = 0xffdf + lx, k += 16 would be two iterations covering 2048 B. */
static void
test_loop_bound_through_i2i32(void)
{
   nir_builder b = new_cs(16, 16, 1, 2048);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lx = nir_channel(&b, lid, 0);
   nir_def *ly = nir_channel(&b, lid, 1);

   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_store_var(&b, k_var, nir_iadd_imm(&b, lx, 0xffdf), 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_def *lim = nir_i2i32(&b, nir_imm_intN_t(&b, 0xffff, 16));
      nir_break_if(&b, nir_uge(&b, k, lim));
      nir_def *col = nir_iadd_imm(&b, k, -0xffdf);
      nir_def *off =
         nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, ly, 5), col), 2);
      nir_store_shared(&b, nir_imm_int(&b, 5), off, .write_mask = 0x1,
                       .align_mul = 4);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 16), 0x1);
   }
   nir_pop_loop(&b, loop);
   emit_wg_shared_barrier(&b);

   nir_lower_vars_to_ssa(b.shader);
   T("loop bound behind i2i32 keeps zero-init",
     !hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

enum loop_swizzle {
   SWIZZLE_LIMIT,
   SWIZZLE_STEP,
   SWIZZLE_NOT,
};

static nir_def *
use_y(nir_def *def, unsigned src, nir_def *vec)
{
   nir_alu_instr *alu = nir_def_as_alu(def);
   nir_src_rewrite(&alu->src[src].src, vec);
   alu->src[src].swizzle[0] = 1;
   return def;
}

/* Each of 16 threads must fill two dwords, at k = lid and k = lid + 16.
 * Give the selected and unselected lanes opposite coverage. */
static bool
loop_fill_with_swizzle(enum loop_swizzle swizzle, bool full)
{
   nir_builder b = new_cs(16, 1, 1, 128);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *limit = nir_imm_ivec2(&b, full ? 16 : 32, full ? 32 : 16);
   nir_def *step = nir_imm_ivec2(&b, full ? 32 : 16, full ? 16 : 32);
   nir_variable *var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_store_var(&b, var, lid, 0x1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, var);
      nir_def *cond;
      if (swizzle == SWIZZLE_NOT) {
         nir_def *cmp = nir_ilt(&b, k, limit);
         cond = use_y(nir_inot(&b, nir_imm_false(&b)), 0, cmp);
      } else {
         cond = nir_ige_imm(&b, k, 32);
         if (swizzle == SWIZZLE_LIMIT)
            use_y(cond, 1, limit);
      }
      nir_break_if(&b, cond);
      nir_store_shared(&b, nir_imm_int(&b, 42), nir_ishl_imm(&b, k, 2),
                       .write_mask = 0x1, .align_mul = 4);

      nir_def *next = nir_iadd_imm(&b, k, 16);
      if (swizzle == SWIZZLE_STEP)
         use_y(next, 1, step);
      nir_store_var(&b, var, next, 0x1);
   }
   nir_pop_loop(&b, loop);
   emit_wg_shared_barrier(&b);
   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "loop swizzle test");

   bool covered = hk_nir_shared_memory_fully_initialized(b.shader);
   ralloc_free(b.shader);
   return covered;
}

static void
test_loop_swizzles(void)
{
   T("loop bound .y covers all shared memory",
     loop_fill_with_swizzle(SWIZZLE_LIMIT, true));
   T("loop bound .y with partial coverage keeps zero-init",
     !loop_fill_with_swizzle(SWIZZLE_LIMIT, false));
   T("loop step .y covers all shared memory",
     loop_fill_with_swizzle(SWIZZLE_STEP, true));
   T("loop step .y with partial coverage keeps zero-init",
     !loop_fill_with_swizzle(SWIZZLE_STEP, false));
   T("inot of comparison .y covers all shared memory",
     loop_fill_with_swizzle(SWIZZLE_NOT, true));
   T("inot of comparison .y with partial coverage keeps zero-init",
     !loop_fill_with_swizzle(SWIZZLE_NOT, false));
}

static void
test_null_nir(void)
{
   T("NULL nir_shader is rejected",
     !hk_nir_shared_memory_fully_initialized(NULL));
}

static void
test_empty_entrypoint(void)
{
   static const nir_shader_compiler_options opts = {0};

   /* Declaration-only entrypoint (fn->impl == NULL). */
   {
      nir_shader *s = nir_shader_create(NULL, MESA_SHADER_COMPUTE, &opts);
      s->info.workgroup_size[0] = 64;
      s->info.workgroup_size[1] = 1;
      s->info.workgroup_size[2] = 1;
      s->info.shared_size = 256;
      s->info.zero_initialize_shared_memory = true;
      nir_function *fn = nir_function_create(s, "main");
      fn->is_entrypoint = true;
      T("declaration-only entrypoint is rejected without aborting",
        !hk_nir_shared_memory_fully_initialized(s));
      ralloc_free(s);
   }

   /* Shader with no functions at all. */
   {
      nir_shader *s = nir_shader_create(NULL, MESA_SHADER_COMPUTE, &opts);
      s->info.workgroup_size[0] = 64;
      s->info.workgroup_size[1] = 1;
      s->info.workgroup_size[2] = 1;
      s->info.shared_size = 256;
      s->info.zero_initialize_shared_memory = true;
      T("shader with no entrypoint is rejected without aborting",
        !hk_nir_shared_memory_fully_initialized(s));
      ralloc_free(s);
   }
}

static void
test_workgroup_size_overflow(void)
{
   /* 257 * 256 * 65281 == 4294967552 == 2^32 + 256, which wraps to 256 in
    * 32-bit arithmetic and would bypass HK_SHARED_ZERO_INIT_MAX_THREADS. */
   nir_builder b = new_cs(257, 256, 65281, 256);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, idx, 2);
   nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                    .align_mul = 4);
   emit_wg_shared_barrier(&b);
   T("32-bit overflowing workgroup_size product is rejected promptly",
     !hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

static void
test_shared_deref_reads_block_elision(void)
{
   /* 1. load_deref on shared variable before full store_shared + barrier. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 64, 0),
         "sh");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_deref_instr *elem =
         nir_build_deref_array(&b, nir_build_deref_var(&b, var), idx);
      nir_def *old = nir_load_deref(&b, elem);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_store_shared(&b, old, off, .write_mask = 0x1, .align_mul = 4);
      emit_wg_shared_barrier(&b);
      T("shared load_deref before barrier keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. deref_atomic on shared variable before full store_shared + barrier. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 64, 0),
         "sh");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_deref_instr *elem =
         nir_build_deref_array(&b, nir_build_deref_var(&b, var), idx);
      nir_deref_atomic(&b, 32, &elem->def, nir_imm_int(&b, 1),
                       .atomic_op = nir_atomic_op_iadd);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                       .align_mul = 4);
      emit_wg_shared_barrier(&b);
      T("shared deref_atomic before barrier keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. copy_deref reading from shared variable before barrier. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_variable *sh = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 64, 0),
         "sh");
      nir_variable *tmp = nir_local_variable_create(b.impl, glsl_uint_type(),
                                                    "tmp");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_deref_instr *src =
         nir_build_deref_array(&b, nir_build_deref_var(&b, sh), idx);
      nir_copy_deref(&b, nir_build_deref_var(&b, tmp), src);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                       .align_mul = 4);
      emit_wg_shared_barrier(&b);
      T("copy_deref from shared variable before barrier keeps zero-init",
        !hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Non-shared UBO load_deref before full store_shared still allows elision. */
   {
      nir_builder b = new_cs(64, 1, 1, 256);
      nir_variable *ubo = nir_variable_create(
         b.shader, nir_var_mem_ubo, glsl_array_type(glsl_uint_type(), 64, 0),
         "ubo");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_deref_instr *elem =
         nir_build_deref_array(&b, nir_build_deref_var(&b, ubo), idx);
      nir_def *val = nir_load_deref(&b, elem);
      nir_def *off = nir_ishl_imm(&b, idx, 2);
      nir_store_shared(&b, val, off, .write_mask = 0x1, .align_mul = 4);
      emit_wg_shared_barrier(&b);
      T("non-shared UBO load_deref before barrier still allows elision",
        hk_nir_shared_memory_fully_initialized(b.shader));
      ralloc_free(b.shader);
   }
}

static void
test_cmat_load_blocks_elision(void)
{
   nir_builder b = new_cs(64, 1, 1, 256);
   nir_variable *sh = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 64, 0),
      "sh");
   const struct glsl_cmat_description desc = {
      .rows = 8,
      .cols = 8,
      .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_A,
   };
   nir_variable *mat =
      nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "mat");
   nir_cmat_load(&b, &nir_build_deref_var(&b, mat)->def,
                 &nir_build_deref_var(&b, sh)->def, nir_imm_int(&b, 8),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, idx, 2);
   nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                    .align_mul = 4);
   emit_wg_shared_barrier(&b);
   T("cmat_load from shared memory before barrier keeps zero-init",
     !hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

static void
test_shared_base_ptr_blocks_elision(void)
{
   nir_builder b = new_cs(64, 1, 1, 256);
   nir_def *base = nir_load_shared_base_ptr(&b, 1, 64);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, idx, 2);
   nir_def *val = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off)));
   nir_store_shared(&b, val, off, .write_mask = 0x1, .align_mul = 4);
   emit_wg_shared_barrier(&b);
   T("load_shared_base_ptr before barrier keeps zero-init",
     !hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

static void
test_eval_dag_budget(void)
{
   /* 13-level imad DAG: total depth 16 == HK_SHARED_ZERO_INIT_MAX_DEPTH, so
    * every thread evaluates 2 * 3^13 = 3.19M tree nodes (204M+ across 64
    * threads) without an evaluation step budget. */
   nir_builder b = new_cs(64, 1, 1, 256);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *v = idx;
   for (unsigned i = 0; i < 13; ++i)
      v = nir_imad(&b, v, v, v);
   nir_def *off = nir_ishl_imm(&b, nir_iadd(&b, idx, nir_isub(&b, v, v)), 2);
   nir_store_shared(&b, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                    .align_mul = 4);
   emit_wg_shared_barrier(&b);
   T("exponential imad DAG hits evaluation budget promptly",
     !hk_nir_shared_memory_fully_initialized(b.shader));
   ralloc_free(b.shader);
}

int
main(int argc, char **argv)
{
   const char *check = argc > 1 ? argv[1] : NULL;
   glsl_type_singleton_init_or_ref();
   if (check) {
      if (strcmp(check, "--check-null-nir") == 0)
         test_null_nir();
      else if (strcmp(check, "--check-empty-entrypoint") == 0)
         test_empty_entrypoint();
      else if (strcmp(check, "--check-wg-overflow") == 0)
         test_workgroup_size_overflow();
      else if (strcmp(check, "--check-shared-deref-read") == 0)
         test_shared_deref_reads_block_elision();
      else if (strcmp(check, "--check-cmat-load") == 0)
         test_cmat_load_blocks_elision();
      else if (strcmp(check, "--check-shared-base-ptr") == 0)
         test_shared_base_ptr_blocks_elision();
      else if (strcmp(check, "--check-dag-budget") == 0)
         test_eval_dag_budget();
      else {
         fprintf(stderr, "unknown check: %s\n", check);
         glsl_type_singleton_decref();
         return EXIT_FAILURE;
      }
   } else {
      test_conv2d_horizontal();
      test_conv2d_vertical_ior();
      test_conv2d_dxvk_amul();
      test_direct_vec4_init();
      test_negative_cases();
      test_eval_widths();
      test_loop_bound_through_i2i32();
      test_loop_swizzles();
      test_null_nir();
      test_empty_entrypoint();
      test_workgroup_size_overflow();
      test_shared_deref_reads_block_elision();
      test_cmat_load_blocks_elision();
      test_shared_base_ptr_blocks_elision();
      test_eval_dag_budget();
   }
   glsl_type_singleton_decref();
   printf("%u tests, %u failures\n", tests, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
