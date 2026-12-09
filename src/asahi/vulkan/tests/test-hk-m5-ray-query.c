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
      nir_rq_terminate(&b, q1);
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

/* Verify that when two ray queries have disjoint active HW traversal intervals
 * but overlapping committed-hit lifetimes (q1 committed hit is read after q2
 * finishes tracing), coalescing keeps both variables separate yet HW lowering
 * avoids SW fallback (zero scratch, no hw_owner guard, eager_launch enabled). */
static void proceed_all(nir_builder *b, nir_def *rq);

static bool
check_disjoint_hw_traversal(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "M5 disjoint HW traversal");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1"), *q2 = new_query(&b, "q2");
   init(&b, q1, as);
   proceed_all(&b, q1);
   init(&b, q2, as);
   proceed_all(&b, q2);
   nir_def *t1 = nir_rq_load(&b, 1, 32, q1,
                             .ray_query_value = nir_ray_query_value_intersection_t,
                             .committed = true);
   nir_def *t2 = nir_rq_load(&b, 1, 32, q2,
                             .ray_query_value = nir_ray_query_value_intersection_t,
                             .committed = true);
   nir_store_global(&b, nir_fadd(&b, t1, t2),
                    nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
   nir_validate_shader(b.shader, "disjoint-hw built");

   NIR_PASS(_, b.shader, nir_opt_ray_queries);
   NIR_PASS(_, b.shader, nir_opt_ray_query_ranges);
   CHECK(count_queries(b.shader) == 2);

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_m5_ray_queries, hw);
   CHECK(progress);
   nir_validate_shader(b.shader, "disjoint-hw lowered");

   unsigned intersect_cnt = 0, scratch_ops = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_intersect_ray_agx) {
            nir_cf_node *parent = block->cf_node.parent;
            CHECK(parent && parent->type == nir_cf_node_if);
            nir_if *nif = nir_cf_node_as_if(parent);
            CHECK(!def_depends_on_owner_phi(nif->condition.ssa, 0));
            ++intersect_cnt;
         } else if (intr->intrinsic == nir_intrinsic_load_scratch ||
                    intr->intrinsic == nir_intrinsic_store_scratch) {
            ++scratch_ops;
         }
      }
   }
   CHECK(intersect_cnt == 2);
   CHECK(scratch_ops == 0);

   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = 40,
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part out = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &out));
   CHECK(out.info.scratch_size == 0);
   printf("disjoint hw traversal: %u bytes, %u regs, %u scratch\n",
          out.info.binary_size, out.info.nr_gprs, out.info.scratch_size);
   free(out.binary);
   ralloc_free(b.shader);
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
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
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

static void
proceed_all(nir_builder *b, nir_def *rq)
{
   nir_loop *loop = nir_push_loop(b);
   nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, rq)));
   nir_pop_loop(b, loop);
}

static void
store_committed_t(nir_builder *b, nir_def *rq, unsigned slot)
{
   nir_def *t = nir_rq_load(b, 1, 32, rq, .committed = true,
                            .ray_query_value = nir_ray_query_value_intersection_t);
   nir_store_global(b, t, nir_imm_int64(b, 0x200000000ull + 4 * slot),
                    .align_mul = 4);
}

static nir_def *
opaque_condition(nir_builder *b, unsigned slot)
{
   return nir_ine_imm(b, nir_load_global(b, 1, 32,
                                         nir_imm_int64(b, 0x300000000ull + 4 * slot),
                                         .align_mul = 4), 0);
}

/* Two scalar queries around a loop: they share a state only when no value of
 * one can be read after the other's initialize, back edge included. */
static bool
check_loop_liveness(const struct hk_m5_rt_hw_config *hw, unsigned which)
{
   static const char *const names[] = {
      "live across loop", "live across back edge", "disjoint in loop",
      "read after second initialize",
   };
   const bool hw_overlap = which == 0 || which == 1;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_loop_liveness");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1");
   nir_def *q2 = new_query(&b, "q2");

   if (which == 0)
      init(&b, q1, as);
   if (which == 1)
      init(&b, q2, as);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, opaque_condition(&b, 0));
      switch (which) {
      case 0:
         init(&b, q2, as);
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 0);
         break;
      case 1:
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 0);
         init(&b, q2, as);
         init(&b, q1, as);
         proceed_all(&b, q1);
         store_committed_t(&b, q1, 1);
         break;
      case 2:
         init(&b, q1, as);
         proceed_all(&b, q1);
         store_committed_t(&b, q1, 0);
         init(&b, q2, as);
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 1);
         break;
      case 3:
         init(&b, q1, as);
         proceed_all(&b, q1);
         init(&b, q2, as);
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 1);
         store_committed_t(&b, q1, 0);
         break;
      }
   }
   nir_pop_loop(&b, loop);
   if (which == 0) {
      proceed_all(&b, q1);
      store_committed_t(&b, q1, 1);
   }

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after loop liveness lowering");
   unsigned launches = 0, stacks = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_intersect_ray_agx)
            ++launches;
      }
   }
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(b.shader))
      stacks += var->name && strstr(var->name, "_stack") != NULL;
   CHECK(launches == 2);
   if (stacks != (hw_overlap ? 2u : 0u)) {
      fprintf(stderr, "%s: %u software stacks\n", names[which], stacks);
      return false;
   }
   ralloc_free(b.shader);
   return true;
}

/* The internal culling flags reach the hardware only when no candidate can be
 * seen, and rayQueryGetRayFlagsEXT never returns them. */
static bool
check_candidate_elision(const struct hk_m5_rt_hw_config *hw, unsigned which)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_candidate_elision");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
      if (which == 1)
         nir_rq_confirm_intersection(&b, q);
      if (which == 2)
         nir_rq_generate_intersection(&b, q, nir_imm_float(&b, 1));
      if (which == 3)
         nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x400000000ull),
                          .align_mul = 4);
   }
   nir_pop_loop(&b, loop);
   if (which == 4)
      nir_store_global(&b, nir_b2i32(&b, nir_rq_proceed(&b, 1, q)),
                       nir_imm_int64(&b, 0x400000000ull), .align_mul = 4);
   nir_def *flags = nir_rq_load(&b, 1, 32, q, .committed = true,
                                .ray_query_value = nir_ray_query_value_flags);
   nir_store_global(&b, flags, nir_imm_int64(&b, 0x500000000ull), .align_mul = 4);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after candidate elision lowering");
   unsigned headers = 0, culled = 0, flag_stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4) {
            nir_scalar f = nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4);
            f = nir_scalar_chase_movs(f);
            if (nir_scalar_is_const(f) && nir_scalar_as_uint(f) == 0x280)
               ++culled;
            ++headers;
         }
         if (intr->intrinsic == nir_intrinsic_store_global &&
             nir_src_is_const(intr->src[1]) &&
             nir_src_as_uint(intr->src[1]) == 0x500000000ull) {
            CHECK(nir_src_is_const(intr->src[0]) && nir_src_as_uint(intr->src[0]) == 0);
            ++flag_stores;
         }
      }
   }
   CHECK(headers > 0);
   CHECK(flag_stores == 1);
   CHECK(culled == (which == 0 ? 1 : 0));
   ralloc_free(b.shader);
   return true;
}

/* Verify subnormal direction rescaling, triangle-only SkipAABBs elision, and
 * zero-length direction handling for AABB-capable queries. */
static bool
check_direction_and_aabb_specialization(const struct hk_m5_rt_hw_config *hw,
                                        bool tri_only)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      tri_only ? "m5_rq_tri_only" : "m5_rq_zero_dir_aabb");
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *dir = nir_load_global(&b, 3, 32, nir_imm_int64(&b, 0x180000000ull),
                                  .align_mul = 4);
   nir_def *q = new_query(&b, "q");
   nir_rq_initialize(&b, q, as, nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f), nir_imm_float(&b, 0.0f),
                     dir, nir_imm_float(&b, 100.0f));
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
      if (tri_only) {
         nir_def *ctype = nir_rq_load(&b, 1, 32, q, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_type);
         nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
         nir_rq_confirm_intersection(&b, q);
         nir_pop_if(&b, NULL);
      } else {
         nir_rq_generate_intersection(&b, q, nir_imm_float(&b, 1.0f));
      }
   }
   nir_pop_loop(&b, loop);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after direction/aabb specialization");

   bool saw_subnormal_thresh = false;
   bool saw_subnormal_scale = false;
   bool saw_skip_aabb_only = false;
   bool saw_skip_tri_zero = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_ult) {
               for (unsigned i = 0; i < 2; ++i) {
                  if (nir_src_num_components(alu->src[i].src) == 1 &&
                      nir_src_is_const(alu->src[i].src) &&
                      nir_src_as_uint(alu->src[i].src) == 0x00800000u)
                     saw_subnormal_thresh = true;
               }
            }
            if (alu->op == nir_op_fmul) {
               for (unsigned i = 0; i < 2; ++i) {
                  if (nir_src_num_components(alu->src[i].src) == 1 &&
                      nir_src_bit_size(alu->src[i].src) == 32 &&
                      nir_src_is_const(alu->src[i].src) &&
                      nir_src_as_float(alu->src[i].src) == 18446744073709551616.0f)
                     saw_subnormal_scale = true;
               }
            }
            if (alu->op == nir_op_bcsel) {
               for (unsigned i = 1; i <= 2; ++i) {
                  if (nir_src_num_components(alu->src[i].src) == 1 &&
                      nir_src_bit_size(alu->src[i].src) == 32 &&
                      nir_src_is_const(alu->src[i].src) &&
                      nir_src_as_uint(alu->src[i].src) == 0x100u)
                     saw_skip_tri_zero = true;
               }
            }
         }
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
                nir_src_num_components(intr->src[0]) == 4) {
               nir_scalar f = nir_scalar_chase_movs(
                  nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
               if (nir_scalar_is_const(f) && nir_scalar_as_uint(f) == 0x200u)
                  saw_skip_aabb_only = true;
            }
         }
      }
   }
   CHECK(saw_subnormal_thresh);
   CHECK(saw_subnormal_scale);
   CHECK(saw_skip_aabb_only == tri_only);
   CHECK(saw_skip_tri_zero == !tri_only);
   ralloc_free(b.shader);
   return true;
}

/* A loop that does anything for an AABB candidate keeps AABBs enabled. */
static bool
check_aabb_side_effect(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_aabb_side_effect");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   nir_loop *loop = nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
   nir_def *ctype = nir_rq_load(&b, 1, 32, q, .committed = false,
                                .ray_query_value = nir_ray_query_value_intersection_type);
   nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
   nir_rq_confirm_intersection(&b, q);
   nir_push_else(&b, NULL);
   nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x400000000ull),
                    .align_mul = 4);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after aabb side effect lowering");
   unsigned headers = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_scs_indexed_agx ||
             nir_src_num_components(intr->src[0]) != 4)
            continue;
         nir_scalar f = nir_scalar_chase_movs(
            nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
         CHECK(!nir_scalar_is_const(f) || !(nir_scalar_as_uint(f) & 0x200u));
         ++headers;
      }
   }
   CHECK(headers > 0);
   ralloc_free(b.shader);
   return true;
}

/* The launch sits at rayQueryInitializeEXT (outside the proceed loop) only
 * when every initialize is directly followed by a proceed of the same query. */
static bool
check_eager_launch(const struct hk_m5_rt_hw_config *hw, unsigned which)
{
   static const char *const names[] = {
      "initialize then loop", "terminate first", "store first",
      "proceed under a condition", "second initialize on the back edge",
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_eager");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   if (which == 1)
      nir_rq_terminate(&b, q);
   if (which == 2)
      nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x400000000ull),
                       .align_mul = 4);
   if (which == 3)
      nir_push_if(&b, opaque_condition(&b, 0));
   nir_loop *loop = nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
   if (which == 4)
      init(&b, q, as);
   nir_pop_loop(&b, loop);
   if (which == 3)
      nir_pop_if(&b, NULL);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after eager launch lowering");
   unsigned launches = 0, in_loop = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_intersect_ray_agx)
            continue;
         ++launches;
         for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
            if (n->type == nir_cf_node_loop) {
               ++in_loop;
               break;
            }
         }
      }
   }
   CHECK(launches == 1);
   if (in_loop != (which != 0)) {
      fprintf(stderr, "%s: launch %s the loop\n", names[which],
              in_loop ? "inside" : "outside");
      return false;
   }
   ralloc_free(b.shader);
   return true;
}

/* A forced suspend makes the resume write closest.t back as the ray maximum,
 * so an opaque-only query that reads any field of the committed hit must load
 * the committed t at the launch and at every resume. */
static bool
check_resume_keeps_committed_t(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_resume_t");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   proceed_all(&b, q);
   nir_def *geom = nir_rq_load(&b, 1, 32, q, .committed = true,
                               .ray_query_value = nir_ray_query_value_intersection_geometry_index);
   nir_store_global(&b, geom, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after resume committed t lowering");

   unsigned t_loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx ||
             intr->def.num_components != 1)
            continue;
         nir_scalar addr = nir_scalar_chase_movs(nir_get_scalar(intr->src[0].ssa, 0));
         if (nir_scalar_is_alu(addr) && nir_scalar_alu_op(addr) == nir_op_iadd) {
            nir_scalar off = nir_scalar_chase_alu_src(addr, 1);
            t_loads += nir_scalar_is_const(off) &&
                       nir_scalar_as_uint(off) == HK_M5_RT_S10_COMMITTED_B;
         }
      }
   }
   CHECK(t_loads == 2);
   ralloc_free(b.shader);
   return true;
}

/* Verify per-site usage specialization across coalesced queries: when an
 * opaque-only query coalesces with a candidate-observing query, the opaque
 * site still emits CullNoOpaque|SkipAABBs (0x280) and skips committed c1. */
static bool
check_coalesced_per_site(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_coalesced_per_site");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q_full = new_query(&b, "q_full");
   nir_def *q_opaque = new_query(&b, "q_opaque");

   init(&b, q_full, as);
   nir_loop *l1 = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q_full)));
      nir_def *ctype = nir_rq_load(&b, 1, 32, q_full, .committed = false,
                                   .ray_query_value = nir_ray_query_value_intersection_type);
      nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
      nir_rq_confirm_intersection(&b, q_full);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, l1);
   nir_def *geom = nir_rq_load(&b, 1, 32, q_full, .committed = true,
                               .ray_query_value = nir_ray_query_value_intersection_geometry_index);
   nir_store_global(&b, geom, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   init(&b, q_opaque, as);
   proceed_all(&b, q_opaque);
   nir_def *otype = nir_rq_load(&b, 1, 32, q_opaque, .committed = true,
                                .ray_query_value = nir_ray_query_value_intersection_type);
   nir_store_global(&b, otype, nir_imm_int64(&b, 0x200000004ull), .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after coalesced per-site lowering");

   unsigned saw_tri_only_hdr = 0, saw_opaque_hdr = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4) {
            nir_scalar f = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
            if (nir_scalar_is_const(f)) {
               if (nir_scalar_as_uint(f) == 0x200u)
                  ++saw_tri_only_hdr;
               else if (nir_scalar_as_uint(f) == 0x280u)
                  ++saw_opaque_hdr;
            }
         }
      }
   }
   CHECK(saw_tri_only_hdr == 1);
   CHECK(saw_opaque_hdr == 1);
   ralloc_free(b.shader);
   return true;
}

static bool
check_workgroup_clique_fallback_case(const struct hk_m5_rt_hw_config *hw,
                                     uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
                                     bool variable, bool expect_hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "m5_rq_wg");
   b.shader->info.workgroup_size[0] = wg_x;
   b.shader->info.workgroup_size[1] = wg_y;
   b.shader->info.workgroup_size[2] = wg_z;
   b.shader->info.workgroup_size_variable = variable;

   nir_def *as = nir_imm_int64(&b, 0x100000);
   nir_def *rq = new_query(&b, "q");
   init(&b, rq, as);
   nir_def *res = use(&b, rq);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x200000), .write_mask = 1);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after hk_nir_lower_m5_ray_queries wg check");

   unsigned enter_count = 0, intersect_count = 0, rq_left = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_enter_query_agx)
            ++enter_count;
         else if (op == nir_intrinsic_intersect_ray_agx)
            ++intersect_count;
         else if (op == nir_intrinsic_rq_initialize ||
                  op == nir_intrinsic_rq_proceed ||
                  op == nir_intrinsic_rq_load ||
                  op == nir_intrinsic_rq_confirm_intersection ||
                  op == nir_intrinsic_rq_generate_intersection ||
                  op == nir_intrinsic_rq_terminate)
            ++rq_left;
      }
   }
   CHECK(rq_left == 0);
   if (expect_hw) {
      CHECK(enter_count > 0);
      CHECK(intersect_count > 0);
   } else {
      CHECK(enter_count == 0);
      CHECK(intersect_count == 0);
   }
   ralloc_free(b.shader);
   return true;
}

static bool
check_workgroup_clique_fallback(const struct hk_m5_rt_hw_config *hw)
{
   const uint16_t max_threads = (uint16_t)(hw->cliques * 32u);
   return check_workgroup_clique_fallback_case(hw, max_threads, 1, 1, false, true) &&
          check_workgroup_clique_fallback_case(hw, hw->cliques, 32, 1, false, true) &&
          check_workgroup_clique_fallback_case(hw, max_threads + 1, 1, 1, false, false) &&
          check_workgroup_clique_fallback_case(hw, hw->cliques + 1, 32, 1, false, false) &&
          check_workgroup_clique_fallback_case(hw, 28, 32, 1, false, 28u <= hw->cliques) &&
          check_workgroup_clique_fallback_case(hw, 1024, 1, 1, false, 1024u <= max_threads) &&
          check_workgroup_clique_fallback_case(hw, 32, 32, 1, false, 32u <= hw->cliques) &&
          check_workgroup_clique_fallback_case(hw, 32, 1, 1, true, false) &&
          check_workgroup_clique_fallback_case(hw, 0, 0, 0, false, false);
}

/* Re-initializing a ray query inside a bounce loop must overwrite hit-payload
 * fields with undef so previous-iteration payload values do not stay live as
 * loop-carried phis across iterations. */
static bool
check_hit_payload_no_loop_carry(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_undef_loop_carry");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   nir_def *rq = new_query(&b, "q");
   nir_variable *iter = nir_local_variable_create(b.impl, glsl_uint_type(), "iter");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 0x1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_break_if(&b, nir_uge_imm(&b, i, 4));
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 0x1);

      init(&b, rq, as);
      nir_loop *inner = nir_push_loop(&b);
      {
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_def *cprim = nir_rq_load(&b, 1, 32, rq, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_primitive_index);
         nir_push_if(&b, nir_ine_imm(&b, cprim, 0));
         nir_rq_confirm_intersection(&b, rq);
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, inner);

      nir_def *hit = nir_ine_imm(&b,
         nir_rq_load(&b, 1, 32, rq, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_type), 0);
      nir_push_if(&b, hit);
      {
         nir_def *prim = nir_rq_load(&b, 1, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_primitive_index);
         nir_def *geom = nir_rq_load(&b, 1, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_geometry_index);
         nir_def *bary = nir_rq_load(&b, 2, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_barycentrics);
         nir_def *sum = nir_iadd(&b, nir_iadd(&b, prim, geom),
                                 nir_f2u32(&b, nir_channel(&b, bary, 0)));
         nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), sum), 0x1);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, outer);

   nir_store_global(&b, nir_load_var(&b, acc), nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after hit payload undef lowering");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_remove_phis(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after ssa/dce on bounce loop");

   /* In the outer loop header, only iter and acc (plus hw_owner) should be
    * loop-carried phis; none of the 6 committed/candidate hit-payload fields
    * (primitive, geometry, barycentrics, frontface, opaque, candidate.t) may
    * survive as loop-carried phis. */
   nir_block *outer_hdr = nir_loop_first_block(outer);
   unsigned hdr_phis = 0;
   nir_foreach_phi(phi, outer_hdr)
      ++hdr_phis;
   CHECK(hdr_phis <= 3);

   ralloc_free(b.shader);
   return true;
}

int
main(void)
{
   struct hk_m5_rt_layout layout = {
      .cliques = HK_M5_RT_SHIPPED_CLIQUES,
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
      .cliques = layout.cliques,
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
             check_workgroup_clique_fallback(&hw) &&
             check_hit_payload_no_loop_carry(&hw) &&
             check_disjoint_hw_traversal(&hw) &&
             check_coalesced_opaque(&hw) &&
             check_loop_liveness(&hw, 0) && check_loop_liveness(&hw, 1) &&
             check_loop_liveness(&hw, 2) && check_loop_liveness(&hw, 3) &&
             check_candidate_elision(&hw, 0) && check_candidate_elision(&hw, 1) &&
             check_candidate_elision(&hw, 2) && check_candidate_elision(&hw, 3) &&
             check_candidate_elision(&hw, 4) &&
             check_direction_and_aabb_specialization(&hw, true) &&
             check_direction_and_aabb_specialization(&hw, false) &&
             check_coalesced_per_site(&hw) &&
             check_aabb_side_effect(&hw) &&
             check_resume_keeps_committed_t(&hw) &&
             check_eager_launch(&hw, 0) && check_eager_launch(&hw, 1) &&
             check_eager_launch(&hw, 2) && check_eager_launch(&hw, 3) &&
             check_eager_launch(&hw, 4) &&
             check_callback("tri", hk_m5_rt_build_tri_program(&rt)) &&
             check_callback("aabb", hk_m5_rt_build_aabb_program(&rt)) &&
             check_callback("nop", hk_m5_rt_build_nop_program(&rt));
   glsl_type_singleton_decref();
   if (!ok)
      return 1;
   printf("m5 ray query lowering: ok\n");
   return 0;
}
