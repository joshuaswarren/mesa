/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"
#include "hk_shader.h"
#include "compiler/glsl_types.h"
#include "nir_builder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);          \
         exit(1);                                                            \
      }                                                                      \
   } while (0)

static struct hk_device dev;

static void
set_device(enum agx_chip chip, unsigned clusters)
{
   memset(&dev, 0, sizeof(dev));
   dev.dev.chip = chip;
   dev.dev.params.num_clusters_total = clusters;
}

static bool
run_pass(nir_shader *nir)
{
   return hk_nir_opt_dead_tex_fences(nir, &dev);
}

static unsigned
count_fences(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
   }
   return count;
}

static void
emit_tex_read(nir_builder *b)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(b, 0, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_store_global(b, &tex->def, nir_imm_int64(b, 0x8000), .align_mul = 16,
                    .write_mask = 0xf);
}

static void
test_dead_tail_fences(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "dead-tail-fences");
   /* A texture read BEFORE the fences does not keep trailing fences alive. */
   emit_tex_read(&b);
   nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_fence_mem_to_tex_agx(&b);
   nir_bindless_image_store(&b, nir_imm_int64(&b, 0),
                            nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
                            nir_imm_ivec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32G32B32A32_UINT,
                            .src_type = nir_type_uint32);
   nir_fence_pbe_to_tex_agx(&b);

   nir_validate_shader(b.shader, "before dead-tail");
   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after dead-tail");
   /* mem-to-tex is kept because bindless_image_store follows it; trailing
    * pbe-to-tex has no consumer and is dropped. */
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
   CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
   ralloc_free(b.shader);

   /* Pure trailing mem-to-tex after global atomic with no later image/tex op
    * is dropped. */
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                      "dead-tail-mem");
   emit_tex_read(&b);
   nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_fence_mem_to_tex_agx(&b);
   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after dead-tail-mem");
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 0);
   ralloc_free(b.shader);
}

static void
test_pbe_before_global_atomic_kept(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "pbe-before-atomic");
   nir_bindless_image_store(&b, nir_imm_int64(&b, 0),
                            nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
                            nir_imm_ivec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32G32B32A32_UINT,
                            .src_type = nir_type_uint32);
   nir_fence_pbe_to_tex_agx(&b);
   nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_fence_mem_to_tex_agx(&b);

   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after pbe-before-atomic");
   /* pbe-to-tex must stay before global_atomic; trailing mem-to-tex drops. */
   CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 0);
   ralloc_free(b.shader);
}

static void
test_live_consumers_and_barrier(void)
{
   static const nir_shader_compiler_options options = {0};

   /* Barrier keeps both fences alive. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "barrier-keeps");
   nir_fence_mem_to_tex_agx(&b);
   nir_fence_pbe_to_tex_agx(&b);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_image);
   CHECK(!run_pass(b.shader));
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
   CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
   ralloc_free(b.shader);

   /* Loop back-edge from fence to tex read at loop header keeps fence alive. */
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                      "loop-backedge");
   nir_def *cond = nir_ine_imm(
      &b,
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                             .range = 4),
      0);
   nir_loop *loop = nir_push_loop(&b);
   emit_tex_read(&b);
   nir_fence_mem_to_tex_agx(&b);
   nir_break_if(&b, cond);
   nir_pop_loop(&b, loop);
   nir_fence_mem_to_tex_agx(&b);

   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after loop-backedge");
   /* Inside-loop fence reaches header tex via back-edge; post-loop tail drops. */
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
   ralloc_free(b.shader);

   /* Branch fence with post-merge tex read stays; without one, drops. */
   for (unsigned with_tex = 0; with_tex < 2; with_tex++) {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                         "if-merge");
      nir_def *c = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_push_if(&b, c);
      nir_fence_mem_to_tex_agx(&b);
      nir_pop_if(&b, NULL);
      if (with_tex)
         emit_tex_read(&b);

      bool changed = run_pass(b.shader);
      nir_validate_shader(b.shader, "after if-merge");
      CHECK(changed == !with_tex);
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) ==
            with_tex);
      ralloc_free(b.shader);
   }
}

static void
test_interlock_callee_and_global_consumers(void)
{
   static const nir_shader_compiler_options options = {0};

   /* Fragment shader interlock releases the pixel class at shader exit, so
    * tail fences inside an interlock shader must remain. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &options, "fs-interlock");
      b.shader->info.fs.sample_interlock_ordered = true;
      nir_begin_invocation_interlock(&b);
      nir_fence_pbe_to_tex_agx(&b);
      nir_fence_mem_to_tex_agx(&b);
      nir_end_invocation_interlock(&b);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(!run_pass(b.shader));
      nir_validate_shader(b.shader, "after fs-interlock");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Non-entrypoint callees must keep tail fences because the caller may read
    * a texture after return. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options, "callee-tail");
      nir_function *callee = nir_function_create(b.shader, "helper");
      nir_function_impl *callee_impl = nir_function_impl_create(callee);
      nir_builder cb = nir_builder_at(nir_before_impl(callee_impl));
      nir_fence_mem_to_tex_agx(&cb);
      nir_fence_pbe_to_tex_agx(&cb);

      nir_call_instr *call = nir_call_instr_create(b.shader, callee);
      nir_builder_instr_insert(&b, &call->instr);
      emit_tex_read(&b);

      CHECK(!run_pass(b.shader));
      nir_validate_shader(b.shader, "after callee-tail");
      unsigned callee_fences = 0;
      nir_foreach_block(block, callee_impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_fence_mem_to_tex_agx ||
                   op == nir_intrinsic_fence_pbe_to_tex_agx)
                  callee_fences++;
            }
         }
      }
      CHECK(callee_fences == 2);
      ralloc_free(b.shader);
   }

   /* Bounded global loads and SSBO loads keep fence_pbe_to_tex_agx alive. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options, "bounded-load");
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_bounded(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                              nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                              .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                    .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after bounded-load");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      ralloc_free(b.shader);
   }

   /* Consecutive PBE stores must keep the intervening fence_pbe_to_tex_agx
    * alive (separate completion slots on AGX3B/AGX3C) while dropping the
    * trailing fence after the final store. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options, "consecutive-pbe");
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *val1 = nir_imm_ivec4(&b, 1, 2, 3, 4);
      nir_def *val2 = nir_imm_ivec4(&b, 5, 6, 7, 8);
      nir_bindless_image_store(&b, nir_imm_int(&b, 0), coord, nir_imm_int(&b, 0),
                               val1, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = PIPE_FORMAT_R32G32B32A32_UINT,
                               .src_type = nir_type_uint32);
      nir_fence_pbe_to_tex_agx(&b);
      nir_bindless_image_store(&b, nir_imm_int(&b, 0), coord, nir_imm_int(&b, 0),
                               val2, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = PIPE_FORMAT_R32G32B32A32_UINT,
                               .src_type = nir_type_uint32);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after consecutive-pbe");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }
}

/* A shader's last fences go only where the command stream orders image writes
 * before the next dispatch or render pass. Elsewhere all of them stay: the
 * next dispatch reads the image through the texture cache with nothing but
 * this fence between the two. */
static void
test_tail_fences_follow_stream_flush(void)
{
   static const nir_shader_compiler_options options = {0};
   static const struct {
      enum agx_chip chip;
      unsigned clusters;
      bool stream_orders;
   } cases[] = {
      {AGX_CHIP_G13G, 1, true},
      {AGX_CHIP_G14G, 1, true},
      {AGX_CHIP_G15G, 1, true},
      {AGX_CHIP_G15S, 2, true},
      {AGX_CHIP_G15C, 4, true},
      {AGX_CHIP_G16G, 1, true},
      {AGX_CHIP_G17P, 1, true},
      {AGX_CHIP_G17P, 2, true},
      {AGX_CHIP_G17G, 1, true},
      {AGX_CHIP_G17S, 2, true},
      {AGX_CHIP_G17C, 4, true},
      {AGX_CHIP_G17D, 8, true},
      /* Multi-cluster AGX2: not shown to order PBE stores. */
      {AGX_CHIP_G13X, 2, false},
      {AGX_CHIP_G13X, 4, false},
      {AGX_CHIP_G13X, 8, false},
      {AGX_CHIP_G14X, 2, false},
      {AGX_CHIP_G14X, 4, false},
      {AGX_CHIP_G14X, 8, false},
      /* No flush is recorded. */
      {AGX_CHIP_G18G, 1, false},
      {AGX_CHIP_G18G, 2, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const bool drops = cases[i].stream_orders;
      set_device(cases[i].chip, cases[i].clusters);
      CHECK(hk_cdm_flush_orders_image_writes(&dev) == drops);

      /* Read-write image: sampled, then written by an atomic or a PBE store.
       * The first fence has a later consumer, the last ones have none. */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "stream-flush-compute");
      emit_tex_read(&b);
      nir_bindless_image_store(
         &b, nir_imm_int64(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_ivec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D,
         .format = PIPE_FORMAT_R32G32B32A32_UINT, .src_type = nir_type_uint32);
      nir_fence_pbe_to_tex_agx(&b);
      nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_fence_mem_to_tex_agx(&b);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader) == drops);
      nir_validate_shader(b.shader, "after stream-flush-compute");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) ==
            (drops ? 1 : 2));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) ==
            (drops ? 0 : 1));
      ralloc_free(b.shader);

      /* A fence on one path only, in a stage that feeds a later draw. */
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options,
                                         "stream-flush-fragment");
      nir_def *cond =
         nir_ine_imm(&b,
                     nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                            .base = 0, .range = 4),
                     0);
      nir_push_if(&b, cond);
      nir_fence_mem_to_tex_agx(&b);
      nir_pop_if(&b, NULL);

      CHECK(run_pass(b.shader) == drops);
      nir_validate_shader(b.shader, "after stream-flush-fragment");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) ==
            (drops ? 0 : 1));
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_tail_fences_follow_stream_flush();

   /* The liveness rules, where the command stream orders image writes. */
   set_device(AGX_CHIP_G17P, 1);
   test_dead_tail_fences();
   test_pbe_before_global_atomic_kept();
   test_live_consumers_and_barrier();
   test_interlock_callee_and_global_consumers();
   glsl_type_singleton_decref();
   printf("brl_dead_tex_fences: OK\n");
   return 0;
}
