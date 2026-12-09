#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_nir.h"
#include "agx_nir_gen1_ray_query.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/glsl_types.h"
#include "compiler/spirv/spirv.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n",                           \
                 __FILE__, __LINE__, #cond);                                    \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

static void
standard_ray_query(unsigned count, unsigned array, bool instances, bool candidates,
                   bool wrapper)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 standard ray query");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = count + wrapper;
   nir_variable *queries[8];
   nir_def *rqs[8];
   CHECK(count && count <= 8);
   const struct glsl_type *array_type = array == 2 ?
      glsl_array_type(glsl_array_type(glsl_uint64_t_type(), 4, 0), 2, 0) :
      glsl_array_type(glsl_uint64_t_type(), count, 0);
   nir_variable *query_array = array ? nir_local_variable_create(
      b.impl, array_type, "queries") : NULL;
   if (query_array)
      query_array->data.ray_query = true;
   for (unsigned i = 0; i < count; ++i) {
      nir_variable *query = array ? query_array :
         nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
      query->data.ray_query = true;
      queries[i] = query;
      nir_deref_instr *deref = nir_build_deref_var(&b, query);
      if (array) {
         nir_def *index = nir_iand_imm(&b,
            nir_iadd_imm(&b, nir_load_local_invocation_index(&b), i), count - 1);
         if (array == 2) {
            deref = nir_build_deref_array(&b, deref, nir_ushr_imm(&b, index, 2));
            index = nir_iand_imm(&b, index, 3);
         }
         deref = nir_build_deref_array(&b, deref, index);
      }
      nir_def *rq = &deref->def;
      rqs[i] = rq;
      nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull),
                        candidates ? nir_ishl_imm(&b,nir_iand_imm(&b,nir_load_local_invocation_index(&b),1),1) : nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                        nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   }
   nir_variable *wrapper_query = NULL;
   if (wrapper) {
      CHECK(count == 1 && !array);
      wrapper_query = nir_local_variable_create(
         b.impl, glsl_uint64_t_type(), "wrapper_query");
      wrapper_query->data.ray_query = true;
      nir_deref_instr *target = nir_build_deref_var(&b, wrapper_query);
      nir_store_deref(&b, target,
                     nir_load_deref(&b, nir_build_deref_var(&b, queries[0])), 1);
      rqs[0] = &target->def;
   }
   for (unsigned i = count; i-- > 0;) {
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rqs[i])));
      if(candidates) {
         nir_def *candidate_id=nir_rq_load(&b,1,32,rqs[i],
            .ray_query_value=nir_ray_query_value_intersection_instance_id,.committed=false);
         nir_def *candidate_addr=nir_rq_load(&b,1,64,rqs[i],
            .ray_query_value=nir_ray_query_value_intersection_instance_address,.committed=false);
         nir_store_global(&b,candidate_id,nir_imm_int64(&b,0x10003020000ull),.align_mul=4,.write_mask=1);
         nir_store_global(&b,candidate_addr,nir_imm_int64(&b,0x10003020008ull),.align_mul=8,.write_mask=1);
         nir_rq_confirm_intersection(&b,rqs[i]);
      }
      nir_pop_loop(&b, NULL);
   }
   if (wrapper) {
      nir_deref_instr *target = nir_build_deref_var(&b, queries[0]);
      nir_store_deref(&b, target,
                     nir_load_deref(&b, nir_build_deref_var(&b, wrapper_query)), 1);
      rqs[0] = &target->def;
   }
   nir_def *rq = rqs[0];
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_def *distance = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_t, .committed = true);
   nir_store_global(&b, nir_vec2(&b, type, distance),
                     nir_imm_int64(&b, 0x10003010000ull),
                     .align_mul = 8, .write_mask = 3);
   if (instances) {
      nir_def *id=nir_rq_load(&b,1,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_instance_id,.committed=true);
      nir_def *custom=nir_rq_load(&b,1,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_instance_custom_index,.committed=true);
      nir_def *addr=nir_rq_load(&b,1,64,rq,
         .ray_query_value=nir_ray_query_value_intersection_instance_address,.committed=true);
      nir_def *sbt=nir_rq_load(&b,1,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_instance_sbt_index,.committed=true);
      nir_store_global(&b,nir_vec2(&b,id,custom),nir_imm_int64(&b,0x10003010008ull),.align_mul=8,.write_mask=3);
      nir_store_global(&b,addr,nir_imm_int64(&b,0x10003010010ull),.align_mul=8,.write_mask=1);
      nir_store_global(&b,sbt,nir_imm_int64(&b,0x10003010018ull),.align_mul=4,.write_mask=1);
   }
   if(candidates) {
      nir_def *object_origin=nir_rq_load(&b,3,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_object_ray_origin,.committed=true);
      nir_def *object_direction=nir_rq_load(&b,3,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_object_ray_direction,.committed=true);
      nir_def *object_to_world=nir_rq_load(&b,3,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_object_to_world,.committed=true,.column=3);
      nir_def *sbt=nir_rq_load(&b,1,32,rq,
         .ray_query_value=nir_ray_query_value_intersection_instance_sbt_index,.committed=true);
      nir_store_global(&b,object_origin,nir_imm_int64(&b,0x10003030000ull),.align_mul=4,.write_mask=7);
      nir_store_global(&b,object_direction,nir_imm_int64(&b,0x10003030010ull),.align_mul=4,.write_mask=7);
      nir_store_global(&b,object_to_world,nir_imm_int64(&b,0x10003030020ull),.align_mul=4,.write_mask=7);
      nir_store_global(&b,sbt,nir_imm_int64(&b,0x10003030030ull),.align_mul=4,.write_mask=1);
   }
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = candidates ? 118 : 124, .bvh_uniform = 96,
      .status_uniform = candidates ? 128 : instances ? 130 : 128,
      .instance_traversal=instances,.candidates=candidates,
      .launch_header = candidates ? 0x210000 : 0x110000,
   };
   struct agx_gen1_ray_query_layout bad_layout = layout;
   bad_layout.payload_uniform++;
   bool lowered_bad_layout = agx_nir_lower_gen1_ray_query(b.shader, &bad_layout);
   CHECK(!lowered_bad_layout);
   CHECK(queries[0]->data.ray_query && b.shader->info.ray_queries == count + wrapper);
   bool lowered = agx_nir_lower_gen1_ray_query(b.shader, &layout);
   CHECK(lowered);
   CHECK(!b.shader->info.ray_queries);
   if (wrapper) {
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      unsigned bounds_reads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_global ||
                 intr->intrinsic == nir_intrinsic_load_global_constant) &&
                intr->num_components == 3 &&
                nir_src_is_const(intr->src[0]) &&
                nir_src_as_uint(intr->src[0]) == 0x10002000050ull)
               bounds_reads++;
         }
      }
      CHECK(bounds_reads);
   }
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(!nir_intrinsic_is_ray_query(intr->intrinsic));
            if (intr->intrinsic == nir_intrinsic_store_scs_base_agx &&
                nir_intrinsic_base(intr) == 7) {
               /* Native Gen1 clears pending bit6, without forcing bit4. */
               CHECK(nir_def_instr(intr->src[0].ssa)->type == nir_instr_type_alu);
               nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(intr->src[0].ssa));
               CHECK(alu->op == nir_op_iand);
               CHECK(nir_src_is_const(alu->src[1].src));
               CHECK(nir_src_as_uint(alu->src[1].src) == 0xffbf);
            }
            if (intr->intrinsic == nir_intrinsic_store_scs_uniform_agx &&
                nir_intrinsic_component(intr) == 2 &&
                nir_intrinsic_base(intr) >= 256 && nir_intrinsic_base(intr) <= 288) {
               /* The native G17P packet and GPU register probe establish
                * twelve dwords (48 bytes) of saved context per resident warp. */
               nir_instr *index = nir_def_instr(intr->src[2].ssa);
               CHECK(index->type == nir_instr_type_alu);
               nir_alu_instr *mul = nir_instr_as_alu(index);
               CHECK(mul->op == nir_op_imul);
               CHECK(nir_src_is_const(mul->src[1].src));
               CHECK(nir_src_as_uint(mul->src[1].src) == 12);
            }
            if (intr->intrinsic == nir_intrinsic_load_scs_base_agx &&
                nir_intrinsic_base(intr) == 263)
               CHECK(nir_intrinsic_flags(intr) == 8);
            if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx)
               CHECK(intr->src[0].ssa->bit_size == 32);
         }
      }
   }
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17P, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   CHECK(compiled);
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_STANDARD_RAY_QUERY_PASS count=%u array=%u candidates=%u wrapper=%u\n", count, array, candidates, wrapper);
}

static void
sequential_ray_query_liveness(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 sequential ray query liveness");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_variable *iter =
      nir_local_variable_create(b.impl, glsl_uint_type(), "iter");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

   nir_def *as = nir_imm_int64(&b, 0x10002000000ull);
   nir_def *tid = nir_load_local_invocation_index(&b);

   nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, iter);
   nir_break_if(&b, nir_uge_imm(&b, i, 4));
   nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);

   /* First query: shadow ray only checks committed intersection type. */
   nir_def *rq0 = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq0, as, nir_imm_int(&b, 5), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq0)));
   nir_def *cand_type0 = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = false);
   nir_push_if(&b, nir_ieq_imm(&b, cand_type0,
      SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionTriangleKHR));
   nir_rq_confirm_intersection(&b, rq0);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *shadow_type = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);

   /* Second query reuses the same rayQuery variable and reads barycentrics +
    * instance ID on committed hits and candidate instance ID during traversal. */
   nir_def *rq1 = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq1, as,
                     nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1), 1),
                     nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -2), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 20));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
   nir_def *cand_type1 = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = false);
   nir_def *triangle = nir_ieq_imm(&b, cand_type1,
      SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionTriangleKHR);
   nir_def *cand_id = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_instance_id, .committed = false);
   nir_push_if(&b, nir_iand(&b, triangle, nir_ine_imm(&b, cand_id, 0)));
   nir_rq_confirm_intersection(&b, rq1);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);

   nir_def *sum = nir_iadd(&b, nir_load_var(&b, acc), shadow_type);
   nir_store_var(&b, acc, sum, 1);
   nir_def *committed_type = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_push_if(&b, nir_ieq_imm(&b, committed_type,
      SpvRayQueryCommittedIntersectionTypeRayQueryCommittedIntersectionTriangleKHR));
   nir_def *inst_id = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_instance_id, .committed = true);
   nir_def *bary = nir_rq_load(&b, 2, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_barycentrics, .committed = true);
   nir_def *hit = nir_iadd(&b, inst_id, nir_channel(&b, bary, 0));
   nir_store_var(&b, acc, nir_iadd(&b, sum, hit), 1);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc),
                    nir_imm_int64(&b, 0x10003040000ull),
                    .align_mul = 4, .write_mask = 1);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .instance_traversal = true, .candidates = true,
      .launch_header = 0x210000,
   };
   bool lowered = agx_nir_lower_gen1_ray_query(b.shader, &layout);
   CHECK(lowered);

   /* The outer loop header should carry only iter, acc, and rq_launched (3
    * PHIs), with zero leaked candidate PHIs from either query. */
   nir_loop *outer_loop = NULL;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_loop) {
         outer_loop = nir_cf_node_as_loop(node);
         break;
      }
   }
   CHECK(outer_loop);
   unsigned outer_phis = 0;
   nir_foreach_phi(phi, nir_loop_first_block(outer_loop))
      outer_phis++;
   if (outer_phis > 3) {
      fprintf(stderr, "Expected at most 3 outer-loop PHIs, found %u\n", outer_phis);
      exit(EXIT_FAILURE);
   }

   /* Dead non-touch SCS loads must be removed while touch sweep loads stay. */
   unsigned touch_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx ||
             intr->intrinsic == nir_intrinsic_load_scs_uniform_agx) {
            if (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)
               touch_loads++;
            else if (nir_intrinsic_flags(intr) == 0)
               CHECK(!nir_def_is_unused(&intr->def));
         }
      }
   }
   CHECK(touch_loads == 24);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   CHECK(compiled);
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_SEQUENTIAL_RAY_QUERY_LIVENESS_PASS outer_phis=%u touch=%u\n",
          outer_phis, touch_loads);
}

static void
opaque_fastpath_and_per_query_hw_fields(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 opaque fastpath and per-query hw_fields");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 2;

   nir_variable *primary =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "primary");
   primary->data.ray_query = true;
   nir_variable *shadow =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "shadow");
   shadow->data.ray_query = true;

   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);

   /* Primary ray: opaque-only empty proceed loop, reads instance_id + bary. */
   nir_def *rq0 = &nir_build_deref_var(&b, primary)->def;
   nir_rq_initialize(&b, rq0, as, nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq0)));
   nir_pop_loop(&b, NULL);
   nir_def *p_type = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_def *p_id = nir_rq_load(&b, 1, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_instance_id, .committed = true);
   nir_def *p_uv = nir_rq_load(&b, 2, 32, rq0,
      .ray_query_value = nir_ray_query_value_intersection_barycentrics, .committed = true);

   /* Shadow ray: opaque + terminate-on-first-hit empty proceed loop, reads
    * only committed intersection_type (hw_fields == 0). */
   nir_def *rq1 = &nir_build_deref_var(&b, shadow)->def;
   nir_rq_initialize(&b, rq1, as, nir_imm_int(&b, 5), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 1, 0), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 1, 1), nir_imm_float(&b, 20));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq1)));
   nir_pop_loop(&b, NULL);
   nir_def *s_type = nir_rq_load(&b, 1, 32, rq1,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);

   nir_store_global(&b,
                    nir_vec4(&b, p_type, p_id, nir_channel(&b, p_uv, 0), s_type),
                    nir_imm_int64(&b, 0x10003050000ull),
                    .align_mul = 16, .write_mask = 15);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164, .as_table_first = 1,
      .instance_traversal = true, .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dead_cf);
      NIR_PASS(progress, b.shader, nir_opt_cse);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);

   unsigned cand_loads = 0, uv_loads = 0, node_loads = 0, const_as_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            unsigned base = nir_intrinsic_base(intr);
            if (base == 1920 || base == 1928 || base == 1936 || base == 9152)
               cand_loads++;
            else if (base == 512)
               uv_loads++;
            else if (base == 8960)
               node_loads++;
         } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
            CHECK(!(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE));
            if (intr->def.num_components == 3)
               const_as_loads++;
         }
      }
   }
   /* Neither opaque query should emit candidate packet loads. */
   CHECK(cand_loads == 0);
   /* Only primary (initial + refill merge = 2) loads uv and node; shadow skips both. */
   CHECK(uv_loads == 2);
   CHECK(node_loads == 2);
   /* AS root lo/hi bounds (2 loads total) are load_global_constant and CSE'd. */
   CHECK(const_as_loads >= 2 && const_as_loads <= 4);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_OPAQUE_FASTPATH_AND_PER_QUERY_HW_FIELDS_PASS cand=%u uv=%u node=%u as=%u\n",
          cand_loads, uv_loads, node_loads, const_as_loads);
}

/* A standalone `rayQueryProceedEXT(q);` with an unused boolean result must
 * keep single-step candidate traversal so an AABB suspension returns before
 * traversing later triangles, allowing committed state to be inspected prior
 * to `rayQueryTerminateEXT(q)`. */
static void
unused_proceed_keeps_candidate_step(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 unused proceed keeps single-step candidate path");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);

   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   /* Statement-level Proceed (unused boolean), followed by committed load
    * and Terminate. */
   nir_rq_proceed(&b, 1, rq);
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_store_global(&b, type, nir_imm_int64(&b, 0x10003060000ull),
                    .align_mul = 4, .write_mask = 1);
   nir_rq_terminate(&b, rq);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164, .as_table_first = 1,
      .instance_traversal = true, .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   unsigned cand_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            unsigned base = nir_intrinsic_base(intr);
            if (base == 1920 || base == 9152)
               cand_loads++;
         }
      }
   }
   /* Single-step candidate path must remain active when Proceed is not in an
    * empty drain loop (base 1920 candidate header load stays live even when
    * unused base 9152 instance-pointer loads are pruned). */
   CHECK(cand_loads >= 1);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_UNUSED_PROCEED_KEEPS_CANDIDATE_STEP_PASS cand=%u\n", cand_loads);
}

/* Count non-speculative load_global_constant instructions emitted for a single
 * ray query with the given compile-time flags and candidate loads. */
static unsigned
run_cand_prune_case(uint32_t flags, bool load_aabb_opaque, unsigned *node_scs_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "Gen1 candidate field pruning");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, flags), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_def *prim = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_primitive_index,
      .committed = false);
   nir_def *cond = nir_ine_imm(&b, prim, 7);
   if (load_aabb_opaque) {
      nir_def *op = nir_rq_load(&b, 1, 1, rq,
         .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque,
         .committed = false);
      cond = nir_iand(&b, cond, op);
   }
   nir_push_if(&b, cond);
   nir_rq_confirm_intersection(&b, rq);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *hit_prim = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_primitive_index,
      .committed = true);
   nir_store_global(&b, hit_prim, nir_imm_int64(&b, 0x10003060000ull),
                    .align_mul = 4, .write_mask = 1);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164, .as_table_first = 1,
      .instance_traversal = true, .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   unsigned global_const_loads = 0, node_scs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_constant)
            global_const_loads++;
         else if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                  !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
                  nir_intrinsic_base(intr) == 9152)
            node_scs++;
      }
   }
   *node_scs_out = node_scs;

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   return global_const_loads;
}

static void
candidate_field_pruning(void)
{
   unsigned node_hw = 0, node_noopaque = 0, node_aabb = 0;
   unsigned ld_hw = run_cand_prune_case(0, false, &node_hw);
   unsigned ld_noopaque = run_cand_prune_case(2, false, &node_noopaque);
   unsigned ld_aabb = run_cand_prune_case(0, true, &node_aabb);
   /* all_hw_commits query reading only primitive_index prunes node SCS (9152)
    * plus geo/marker/iflags/ids global loads; NoOpaque and candidate_aabb_opaque
    * must retain them. */
   CHECK(node_hw == 0 && node_noopaque >= 1 && node_aabb >= 1);
   CHECK(ld_hw + 3 <= ld_noopaque && ld_hw + 3 <= ld_aabb);
   printf("Gen1_CAND_PRUNE_PASS hw=(%u,%u) noopaque=(%u,%u) aabb=(%u,%u)\n",
          ld_hw, node_hw, ld_noopaque, node_noopaque, ld_aabb, node_aabb);
}

static bool
alu_uses_def(const nir_alu_instr *alu, const nir_def *def)
{
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (alu->src[i].src.ssa == def)
         return true;
   }
   return false;
}

/* gen1_rq_merge_hw_commit() must accept a hardware-committed opaque hit at
 * exact distance == tmax when no hit is committed yet (inclusive initial
 * interval [tmin, tmax]), while still requiring distance < best on refills
 * once a hit is committed so a stale query+256 word cannot overwrite it. */
static void
hw_commit_merge_accepts_exact_tmax(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "Gen1 hw commit merge exact tmax");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x10002000000ull), .align_mul = 8);
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   /* rayFlags == 0: hardware commits opaque triangles (COMMIT_OPAQUE) and
    * queues non-opaque candidates, exercising both initial and refill merges. */
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_def *cand_t = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_t, .committed = false);
   nir_push_if(&b, nir_flt_imm(&b, cand_t, 5.0f));
   nir_rq_confirm_intersection(&b, rq);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *type = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
   nir_def *dist = nir_rq_load(&b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_t, .committed = true);
   nir_store_global(&b, nir_vec2(&b, type, dist),
                    nir_imm_int64(&b, 0x10003070000ull),
                    .align_mul = 8, .write_mask = 3);

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118, .bvh_uniform = 96, .status_uniform = 128,
      .context_uniform = 160, .as_table_uniform = 164, .as_table_first = 1,
      .instance_traversal = true, .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   unsigned dist_loads = 0, bcsel_merges = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scs_uniform_agx ||
             nir_intrinsic_base(intr) != 24)
            continue;
         dist_loads++;
         bool has_fge = false, has_flt = false;
         nir_foreach_use(use, &intr->def) {
            nir_instr *u = nir_src_use_instr(use);
            if (u->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(u);
            if (alu->op == nir_op_fge && alu_uses_def(alu, &intr->def))
               has_fge = true;
            else if (alu->op == nir_op_flt && alu_uses_def(alu, &intr->def))
               has_flt = true;
         }
         /* Both initial and refill merges inside the proceed loop must accept
          * exact distance == tmax via fge(best, dist) when uncommitted while
          * keeping strict flt(dist, best) once a hit is committed. */
         CHECK(has_fge && has_flt);
         bcsel_merges++;
      }
   }
   CHECK(dist_loads == 2);
   CHECK(bcsel_merges == 2);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G16G, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
      .has_scratch = true,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.uses_ray_traversal && part.info.main_size);
   free(part.binary);
   ralloc_free(b.shader);
   printf("Gen1_HW_COMMIT_MERGE_EXACT_TMAX_PASS loads=%u bcsel=%u\n",
          dist_loads, bcsel_merges);
}

int main(void) {
 setbuf(stdout, NULL);
 glsl_type_singleton_init_or_ref();
 standard_ray_query(1, 0, false, false, false);
 standard_ray_query(2, 0, false, false, false);
 standard_ray_query(8, 0, false, false, false);
 standard_ray_query(4, 1, false, false, false);
 standard_ray_query(8, 1, false, false, false);
 standard_ray_query(8, 2, false, false, false);
 standard_ray_query(1, 0, true, false, false);
 standard_ray_query(8, 2, true, false, false);
 standard_ray_query(1, 0, true, true, false);
 standard_ray_query(1, 0, true, true, true);
 sequential_ray_query_liveness();
 opaque_fastpath_and_per_query_hw_fields();
 unused_proceed_keeps_candidate_step();
 candidate_field_pruning();
 hw_commit_merge_accepts_exact_tmax();
 glsl_type_singleton_decref();
 return 0;
}
