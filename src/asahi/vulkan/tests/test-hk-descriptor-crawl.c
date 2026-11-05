/* Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 *
 * hk_speculate_descriptor_crawls() may only mark reads of a texture's own
 * descriptor, and only when the handle stays inside its binding: a constant
 * offset, or a dynamic one that robustness clamps.
 */
#include "../hk_shader.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static bool
speculates(nir_intrinsic_instr *load)
{
   return nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE;
}

/* A size query's crawl: a word of the descriptor, and a load through an
 * address read from the descriptor (a buffer texture's data). */
static void
check_crawl(bool constant_handle, bool clamped)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hk-descriptor-crawl");
   nir_def *offset =
      constant_handle
         ? nir_imm_int(&b, 64)
         : nir_imul_imm(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0), 24);
   nir_def *handle = nir_bindless_image_agx(&b, offset, .desc_set = 0);
   nir_def *desc = nir_load_from_texture_handle_agx(&b, handle);

   nir_def *word = nir_load_global_constant(&b, 2, 32, nir_iadd_imm(&b, desc, 8),
                                            .align_mul = 8);
   nir_def *data = nir_load_global_constant(
      &b, 1, 32, nir_pack_64_2x32(&b, word), .align_mul = 4);
   nir_store_global(&b, data, nir_imm_int64(&b, 0x100000), .align_mul = 4);

   nir_shader_intrinsics_pass(b.shader, hk_speculate_descriptor_crawls,
                              nir_metadata_all, &clamped);

   nir_intrinsic_instr *word_load = nir_def_as_intrinsic(word);
   nir_intrinsic_instr *data_load = nir_def_as_intrinsic(data);
   CHECK(speculates(word_load) == (constant_handle || clamped));
   CHECK(!speculates(data_load));
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_crawl(true, false);
   check_crawl(false, false);
   check_crawl(false, true);
   glsl_type_singleton_decref();
   printf("hk_descriptor_crawl: PASS\n");
   return 0;
}
