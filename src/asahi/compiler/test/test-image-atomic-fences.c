/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 *
 * Image atomics are fenced once before each image load or store, or the
 * shader's end, that can follow them, not after every atomic.
 */
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/glsl_types.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static nir_def *coord, *zero;

static void
atomic(nir_builder *b)
{
   nir_image_atomic(b, 32, nir_imm_int(b, 0), coord, zero, nir_imm_int(b, 1),
                    .image_dim = GLSL_SAMPLER_DIM_2D,
                    .atomic_op = nir_atomic_op_umax);
}

static void
store(nir_builder *b)
{
   nir_image_store(b, nir_imm_int(b, 1), coord, zero, nir_imm_vec4(b, 0, 0, 0, 0),
                   zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                   .src_type = nir_type_float32);
}

static nir_builder
begin(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "%s", name);
   coord = nir_pad_vector_imm_int(&b, nir_trim_vector(&b, nir_load_global_invocation_id(&b, 32), 2), 0, 4);
   zero = nir_imm_int(&b, 0);
   return b;
}

/* Fences in program order; each entry is 1 if the next image op after the
 * fence is a store. */
static unsigned
fences(nir_shader *s, unsigned *before_store)
{
   unsigned n = 0;
   bool pending = false;
   *before_store = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_fence_mem_to_tex_agx) {
               n++;
               pending = true;
            } else if (intr->intrinsic == nir_intrinsic_image_store) {
               *before_store += pending;
               pending = false;
            } else if (intr->intrinsic == nir_intrinsic_global_atomic) {
               pending = false;
            }
         }
      }
   }
   return n;
}

static void
test_atomics_then_store(void)
{
   nir_builder b = begin("atomics then store");
   store(&b);
   for (unsigned i = 0; i < 4; ++i)
      atomic(&b);
   store(&b);
   agx_nir_lower_bound_image_atomics(b.shader);
   nir_validate_shader(b.shader, "after");
   unsigned before_store;
   CHECK(fences(b.shader, &before_store) == 1);
   CHECK(before_store == 1);
   ralloc_free(b.shader);
}

static void
test_atomics_only(void)
{
   /* One fence at the end, for whatever reads the image next. */
   nir_builder b = begin("atomics only");
   for (unsigned i = 0; i < 4; ++i)
      atomic(&b);
   agx_nir_lower_bound_image_atomics(b.shader);
   unsigned before_store;
   CHECK(fences(b.shader, &before_store) == 1);
   CHECK(before_store == 0);
   ralloc_free(b.shader);
}

static void
test_loop(void)
{
   /* The store precedes the atomic in the body but follows it on the next
    * iteration; the loop's exit reaches the end. */
   nir_builder b = begin("loop");
   nir_loop *loop = nir_push_loop(&b);
   store(&b);
   atomic(&b);
   nir_break_if(&b, nir_ieq_imm(&b, nir_channel(&b, coord, 0), 0));
   nir_pop_loop(&b, loop);
   agx_nir_lower_bound_image_atomics(b.shader);
   nir_validate_shader(b.shader, "after");
   unsigned before_store;
   CHECK(fences(b.shader, &before_store) == 2);
   CHECK(before_store == 1);
   ralloc_free(b.shader);
}

static void
test_conditional_stores(void)
{
   /* Two conditional stores after an atomic: one fence, ahead of the first
    * if, not one per store. */
   nir_builder b = begin("conditional stores");
   atomic(&b);
   for (unsigned i = 0; i < 2; ++i) {
      nir_push_if(&b, nir_ieq_imm(&b, nir_channel(&b, coord, i), 0));
      store(&b);
      nir_pop_if(&b, NULL);
   }
   agx_nir_lower_bound_image_atomics(b.shader);
   nir_validate_shader(b.shader, "after");
   unsigned before_store;
   CHECK(fences(b.shader, &before_store) == 1);
   CHECK(before_store == 1);
   ralloc_free(b.shader);
}

static void
test_barrier(void)
{
   /* A barrier passes the atomic to other invocations: fence ahead of it. */
   nir_builder b = begin("barrier");
   atomic(&b);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_image);
   agx_nir_lower_bound_image_atomics(b.shader);
   nir_validate_shader(b.shader, "after");
   nir_instr *last = nir_block_last_instr(nir_impl_last_block(
      nir_shader_get_entrypoint(b.shader)));
   nir_instr *prev = nir_instr_prev(last);
   CHECK(nir_instr_as_intrinsic(last)->intrinsic == nir_intrinsic_barrier);
   CHECK(prev && prev->type == nir_instr_type_intrinsic &&
         nir_instr_as_intrinsic(prev)->intrinsic ==
            nir_intrinsic_fence_mem_to_tex_agx);
   unsigned before_store;
   CHECK(fences(b.shader, &before_store) == 1);
   ralloc_free(b.shader);
}

/* The instruction right before the last one in the shader. */
static nir_intrinsic_op
op_before_last(nir_shader *s)
{
   nir_instr *last = nir_block_last_instr(
      nir_impl_last_block(nir_shader_get_entrypoint(s)));
   nir_instr *prev = last ? nir_instr_prev(last) : NULL;
   return prev && prev->type == nir_instr_type_intrinsic
             ? nir_instr_as_intrinsic(prev)->intrinsic
             : nir_num_intrinsics;
}

static void
test_texture_read(void)
{
   /* A texture read of the same image follows the atomic: fence ahead of it. */
   nir_builder b = begin("texture read");
   atomic(&b);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_trim_vector(&b, coord, 2));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   agx_nir_lower_bound_image_atomics(b.shader);
   CHECK(op_before_last(b.shader) == nir_intrinsic_fence_mem_to_tex_agx);
   unsigned before_store;
   CHECK(fences(b.shader, &before_store) == 1);
   ralloc_free(b.shader);
}

static void
test_terminate(void)
{
   /* A terminated invocation never reaches the end-of-shader fence. */
   nir_builder b = begin("terminate");
   b.shader->info.stage = MESA_SHADER_FRAGMENT;
   atomic(&b);
   nir_terminate(&b);
   agx_nir_lower_bound_image_atomics(b.shader);
   unsigned before_store;
   CHECK(fences(b.shader, &before_store) == 1);
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_atomics_then_store();
   test_atomics_only();
   test_loop();
   test_conditional_stores();
   test_barrier();
   test_texture_read();
   test_terminate();
   glsl_type_singleton_decref();
   if (failures) {
      fprintf(stderr, "%u check(s) failed\n", failures);
      return EXIT_FAILURE;
   }
   printf("image atomic fences: all checks passed\n");
   return EXIT_SUCCESS;
}
