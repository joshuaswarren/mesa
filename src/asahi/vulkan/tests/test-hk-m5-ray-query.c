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
#include "asahi/compiler/agx3_graphics_program.h"
#include <string.h>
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
      .agx3_native_cprog = true,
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

static bool
def_depends_on_owner_phi(nir_def *def, unsigned depth)
{
   if (!def || depth > 16)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      bool has_zero = false, has_qid = false;
      nir_foreach_phi_src(src, phi) {
         if (nir_src_is_const(src->src)) {
            uint64_t v = nir_src_as_uint(src->src);
            if (v == 0)
               has_zero = true;
            else if (v == 1 || v == 2)
               has_qid = true;
         }
      }
      if (has_zero && has_qid)
         return true;
      nir_foreach_phi_src(src, phi) {
         if (def_depends_on_owner_phi(src->src.ssa, depth + 1))
            return true;
      }
      return false;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (def_depends_on_owner_phi(alu->src[i].src.ssa, depth + 1))
            return true;
      }
   }
   return false;
}

/* Verify that when a second ray query launches while a first query may still
 * own the per-invocation hardware slot (returned true from proceed), the
 * second query's intersect_ray_agx is guarded by the m5_hw_owner state phi
 * (0 vs non-zero query ID), whereas the first query is not. */
static bool
check_owner_guard(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "M5 owner guard");
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1"), *q2 = new_query(&b, "q2");
   init(&b, q1, as);
   nir_def *p1 = nir_rq_proceed(&b, 1, q1);
   nir_push_if(&b, p1);
   {
      init(&b, q2, as);
      nir_def *p2 = nir_rq_proceed(&b, 1, q2);
      nir_def *t1 = nir_rq_load(&b, 1, 32, q1, .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
      nir_store_global(&b, nir_iadd(&b, nir_b2i32(&b, p2), t1),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
   }
   nir_pop_if(&b, NULL);
   nir_validate_shader(b.shader, "owner-guard built");

   NIR_PASS(_, b.shader, nir_opt_ray_queries);
   NIR_PASS(_, b.shader, nir_opt_ray_query_ranges);
   CHECK(count_queries(b.shader) == 2);

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_m5_ray_queries, hw);
   CHECK(progress);
   nir_validate_shader(b.shader, "owner-guard lowered");

   unsigned seen = 0;
   bool first_guarded = false, second_guarded = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_intersect_ray_agx)
            continue;
         nir_cf_node *parent = block->cf_node.parent;
         CHECK(parent && parent->type == nir_cf_node_if);
         nir_if *nif = nir_cf_node_as_if(parent);
         bool guarded = def_depends_on_owner_phi(nif->condition.ssa, 0);
         if (seen == 0)
            first_guarded = guarded;
         else if (seen == 1)
            second_guarded = guarded;
         ++seen;
      }
   }
   CHECK(seen == 2);
   CHECK(!first_guarded);
   CHECK(second_guarded);
   ralloc_free(b.shader);
   printf("owner guard: ok\n");
   return true;
}

static bool
check_callback(const char *name, nir_shader *nir)
{
   CHECK(nir != NULL);
   nir_validate_shader(nir, name);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   agx_preprocess_nir(nir);

   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   if (!agx_compile_shader_nir(nir, &key, &part)) {
      const char *why = agx_last_compile_refusal();
      fprintf(stderr, "M5 callback %s compile failed: %s\n", name,
              why ? why : "(no reason)");
      ralloc_free(nir);
      return false;
   }
   CHECK(part.info.main_size > 0);
   CHECK(part.info.main_offset + part.info.main_size <= part.info.binary_size);
   /* Callbacks upload only main code; any compiler rodata would be lost. */
   CHECK(part.info.rodata.size_16 == 0);

   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = 0x100000,
      .shader_va = 0x101000,
      .shader_binary_size = part.info.main_size,
      .nr_gprs = part.info.nr_gprs,
      .compiler_d_valid = part.info.agx3_staging_known,
      .compiler_d = part.info.agx3_staging_halfs * 2,
      .usc_clusters = 1,
   };
   struct agx3_g17p_graphics_program program;
   CHECK(agx3_g17g_compute_program_generate(AGX_CHIP_G17S, &desc, &program));
   CHECK(program.length > 0);
   printf("callback %s: %u bytes, %u registers, %u entry bytes\n",
          name, part.info.main_size, part.info.nr_gprs, program.length);
   if (!strcmp(name, "tri"))
      CHECK(part.info.nr_gprs <= 104);
   free(part.binary);
   ralloc_free(nir);
   return true;
}

static bool
check_coalesced_opaque(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_coalesced");
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1");
   nir_def *q2 = new_query(&b, "q2");

   init(&b, q1, as);
   nir_loop *l1 = nir_push_loop(&b);
   nir_push_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q1)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, l1);
   nir_def *t1 = nir_rq_load(&b, 1, 32, q1, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_t);

   init(&b, q2, as);
   nir_loop *l2 = nir_push_loop(&b);
   nir_push_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q2)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, l2);
   nir_def *t2 = nir_rq_load(&b, 1, 32, q2, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_t);

   nir_store_global(&b, nir_fadd(&b, t1, t2), nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4);
   nir_validate_shader(b.shader, "built coalesced");

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after coalesced opaque m5 ray query lowering");

   /* Disjoint opaque queries coalesce to a single query: no hw_owner variable,
    * no SW traversal stack variable. */
   nir_foreach_variable_with_modes(var, b.shader, nir_var_shader_temp) {
      CHECK(strcmp(var->name, "m5_hw_owner") != 0);
      CHECK(!strstr(var->name, "_stack"));
   }

   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = 40,
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part part = {0};
   if (!agx_compile_shader_nir(b.shader, &key, &part)) {
      fprintf(stderr, "coalesced compile refused: %s\n", agx_last_compile_refusal());
      return false;
   }
   printf("coalesced opaque (hw): %u bytes, %u registers, %u bytes scratch\n",
          part.info.binary_size, part.info.nr_gprs, part.info.scratch_size);
   CHECK(part.info.scratch_size == 0);
   free(part.binary);
   ralloc_free(b.shader);
   return true;
}
int
main(void)
{
   struct hk_m5_rt_layout layout = {
      .cliques = 32,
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
   struct hk_m5_rt rt = {
      .layout = layout,
      .scs_layout = packed,
      .stacks_end = stacks_end,
      .driver_end = driver_end,
      .user_start = hw.user_start,
   };
   glsl_type_singleton_init_or_ref();
   bool ok = check(false, NULL) && check(true, NULL) &&
             check(false, &hw) && check(true, &hw) &&
             check_owner_guard(&hw) &&
             check_coalesced_opaque(&hw) &&
             check_callback("tri", hk_m5_rt_build_tri_program(&rt)) &&
             check_callback("aabb", hk_m5_rt_build_aabb_program(&rt)) &&
             check_callback("nop", hk_m5_rt_build_nop_program(&rt));
   glsl_type_singleton_decref();
   if (!ok)
      return 1;
   printf("m5 ray query lowering: ok\n");
   return 0;
}
