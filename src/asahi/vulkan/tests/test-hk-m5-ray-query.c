/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * hk_nir_lower_m5_ray_queries(): every rq_* operation lowers to ALU and
 * read-only global loads, and sequential queries share one state while
 * overlapping ones keep their own.
 */
#include "hk_m5_rt.h"
#include "hk_nir_ray_tracing.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_debug.h"
#include "nir_builder.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return false; \
} } while (0)

static const nir_ray_query_value values[] = {
   nir_ray_query_value_intersection_type,
   nir_ray_query_value_intersection_t,
   nir_ray_query_value_intersection_instance_custom_index,
   nir_ray_query_value_intersection_instance_id,
   nir_ray_query_value_intersection_instance_sbt_index,
   nir_ray_query_value_intersection_geometry_index,
   nir_ray_query_value_intersection_primitive_index,
   nir_ray_query_value_intersection_barycentrics,
   nir_ray_query_value_intersection_front_face,
   nir_ray_query_value_intersection_object_ray_direction,
   nir_ray_query_value_intersection_object_ray_origin,
   nir_ray_query_value_intersection_object_to_world,
   nir_ray_query_value_intersection_world_to_object,
   nir_ray_query_value_flags,
   nir_ray_query_value_tmin,
   nir_ray_query_value_world_ray_direction,
   nir_ray_query_value_world_ray_origin,
};

static unsigned
value_components(nir_ray_query_value v)
{
   switch (v) {
   case nir_ray_query_value_intersection_barycentrics:
      return 2;
   case nir_ray_query_value_intersection_object_ray_direction:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
   case nir_ray_query_value_world_ray_direction:
   case nir_ray_query_value_world_ray_origin:
      return 3;
   default:
      return 1;
   }
}

static nir_def *
new_query(nir_builder *b, const char *name)
{
   nir_variable *var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), name);
   var->data.ray_query = true;
   b->shader->info.ray_queries++;
   return &nir_build_deref_var(b, var)->def;
}

static void
init(nir_builder *b, nir_def *rq, nir_def *as)
{
   nir_rq_initialize(b, rq, as, nir_imm_int(b, 0), nir_imm_int(b, 0xff),
                     nir_imm_vec3(b, 0, 0, -1), nir_imm_float(b, 0),
                     nir_imm_vec3(b, 0, 0, 1), nir_imm_float(b, 10));
}

/* A proceed loop that confirms triangles, generates AABB hits and, on the
 * last pass, terminates; then every committed and candidate value. */
static nir_def *
use(nir_builder *b, nir_def *rq)
{
   nir_push_loop(b);
   {
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, rq)));
      nir_def *type = nir_rq_load(b, 1, 32, rq, .ray_query_value =
                                  nir_ray_query_value_intersection_type,
                                  .committed = false);
      nir_push_if(b, nir_ieq_imm(b, type, 0));
      nir_rq_confirm_intersection(b, rq);
      nir_push_else(b, NULL);
      nir_rq_generate_intersection(b, rq, nir_imm_float(b, 1));
      nir_pop_if(b, NULL);
      nir_rq_terminate(b, rq);
   }
   nir_pop_loop(b, NULL);

   nir_def *sum = nir_imm_int(b, 0);
   for (unsigned committed = 0; committed < 2; ++committed) {
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
         unsigned n = value_components(values[i]);
         bool boolean = values[i] == nir_ray_query_value_intersection_front_face;
         nir_def *v = nir_rq_load(b, n, boolean ? 1 : 32, rq,
                                  .ray_query_value = values[i],
                                  .committed = committed, .column = 1);
         if (boolean)
            v = nir_b2i32(b, v);
         for (unsigned c = 0; c < n; ++c)
            sum = nir_iadd(b, sum, nir_channel(b, v, c));
      }
   }
   nir_def *aabb_opaque = nir_rq_load(b, 1, 1, rq, .ray_query_value =
                                      nir_ray_query_value_intersection_candidate_aabb_opaque);
   return nir_iadd(b, sum, nir_b2i32(b, aabb_opaque));
}

static unsigned
count_queries(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(nir))
      n += var->data.ray_query;
   return n;
}

static bool
check(bool overlapping, const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                                  "M5 ray query");
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *a = new_query(&b, "a"), *q2 = new_query(&b, "b");
   nir_def *sum;
   init(&b, a, as);
   if (overlapping) {
      /* b is initialized while a is still live: each keeps its state. */
      init(&b, q2, as);
      sum = nir_iadd(&b, use(&b, a), use(&b, q2));
   } else {
      sum = use(&b, a);
      init(&b, q2, as);
      sum = nir_iadd(&b, sum, use(&b, q2));
   }
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
   nir_validate_shader(b.shader, "built");

   NIR_PASS(_, b.shader, nir_opt_ray_queries);
   NIR_PASS(_, b.shader, nir_opt_ray_query_ranges);
   CHECK(count_queries(b.shader) == (overlapping ? 2 : 1));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_m5_ray_queries, hw);
   CHECK(progress);
   nir_validate_shader(b.shader, "lowered");

   unsigned loads = 0, stores = 0, intersect = 0, cont = 0, enter = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         CHECK(!nir_intrinsic_is_ray_query(intr->intrinsic));
         CHECK(intr->intrinsic != nir_intrinsic_load_scratch &&
               intr->intrinsic != nir_intrinsic_store_scratch);
         if (intr->intrinsic == nir_intrinsic_load_global) {
            CHECK(nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE);
            ++loads;
         }
         if (intr->intrinsic == nir_intrinsic_store_global)
            ++stores;
         if (intr->intrinsic == nir_intrinsic_intersect_ray_agx)
            ++intersect;
         if (intr->intrinsic == nir_intrinsic_continue_ray_agx)
            ++cont;
         if (intr->intrinsic == nir_intrinsic_enter_query_agx)
            ++enter;
      }
   }
   CHECK(loads > 0);
   /* Only the shader's own store: traversal never writes memory. */
   CHECK(stores == 1);
   CHECK(count_queries(b.shader) == 0);
   if (hw) {
      CHECK(enter == 1);
      CHECK(intersect > 0);
      CHECK(cont > 0);
   } else {
      CHECK(enter == 0);
      CHECK(intersect == 0);
      CHECK(cont == 0);
   }

   /* The M5 backend takes the traversal with the compute key the driver
    * uses. hk_lower_nir() clears the query count after lowering, as here. */
   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = hw ? 40 : 0,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part out = {0};
   if (!agx_compile_shader_nir(b.shader, &key, &out)) {
      const char *why = agx_last_compile_refusal();
      fprintf(stderr, "M5 backend refused: %s\n", why ? why : "(no reason)");
      return false;
   }
   printf("%s (%s) queries: %u bytes, %u registers, %u bytes scratch\n",
          overlapping ? "overlapping" : "sequential", hw ? "hw" : "sw",
          out.info.binary_size, out.info.nr_gprs, out.info.scratch_size);
   free(out.binary);
   ralloc_free(b.shader);
   return true;
}

int
main(void)
{
   struct hk_m5_rt_layout layout = {
      .cliques = 96,
      .depth = 232,
      .levels = 1,
      .user_B = 0,
      .driver_B = HK_M5_RT_S10_STRIDE_B,
   };
   uint64_t packed = hk_m5_rt_pack_layout(&layout);
   uint32_t stacks_end = 0, driver_end = 0, total_B = 0;
   CHECK(hk_m5_rt_layout_ends(packed, &stacks_end, &driver_end, &total_B));
   struct hk_m5_rt_hw_config hw = {
      .scs_layout = packed,
      .stacks_end = stacks_end,
      .driver_end = driver_end,
      .user_start = driver_end + layout.cliques * 256u,
      .levels = layout.levels,
      .user_B = layout.user_B,
      .driver_B = layout.driver_B,
   };
   glsl_type_singleton_init_or_ref();
   bool ok = check(false, NULL) && check(true, NULL) &&
             check(false, &hw) && check(true, &hw);
   glsl_type_singleton_decref();
   if (!ok)
      return 1;
   printf("m5 ray query lowering: ok\n");
   return 0;
}
