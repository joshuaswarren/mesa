/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_lower_gs.h"
#include "hk_nir_ray_tracing.h"
#include "asahi/compiler/agx_nir_gen1_ray_query.h"
#include "poly/nir/poly_nir.h"

bool
hk_nir_lower_gs(nir_shader *gs, nir_shader **count, nir_shader **rast,
                nir_shader **pre_gs, struct poly_gs_info *info,
                const struct agx_gen1_ray_query_layout *rq_layout,
                bool m5_ray_queries,
                enum poly_gs_side_effects side_effects,
                poly_nir_remove_dead_fn remove_dead)
{
   /* rq_layout is supplied only by the G17P native ray-query profile. */
   assert(!(rq_layout && m5_ray_queries));
   poly_nir_lower_gs_with_options(gs, count, rast, pre_gs, info,
                                  rq_layout != NULL || m5_ray_queries,
                                  side_effects, remove_dead);

   /* The M5 software traversal works in every stage, so each variant lowers
    * its own queries. Poly has stripped the API stores and atomics a variant
    * must not repeat, and with them every query only those fed, before the
    * traversal loop exists. Lowered first, that loop is control flow Poly
    * cannot delete: an atomic whose result only guards a query stays in the
    * main kernel of a replayed GS, and a first-invocation compare-and-swap
    * then runs twice (binding_model.mutable_descriptor.single.
    * acceleration_structure_khr.*.geom: 30 cases).
    */
   if (m5_ray_queries) {
      nir_shader *variants[] = {gs, *count, *rast, *pre_gs};
      for (unsigned i = 0; i < ARRAY_SIZE(variants); ++i) {
         nir_shader *nir = variants[i];
         if (!nir)
            continue;

         nir_opt_ray_queries(nir);
         nir_remove_dead_variables(nir, nir_var_function_temp | nir_var_shader_temp,
                                    NULL);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
         if (!nir->info.ray_queries)
            continue;

         nir_opt_ray_query_ranges(nir);
         hk_nir_lower_m5_ray_queries(nir, NULL);
         nir->info.ray_queries = 0;
      }

      return true;
   }

   if (!rq_layout)
      return true;

   /* Poly clones the GS for rasterization and changes its stage to VERTEX.
    * Native queries must be lowered after that split: the pre-raster/count
    * shaders use the CDM query context, while the raster replay uses the
    * graphics context. Lowering before Poly bakes the CDM ABI into the vertex
    * replay, including a two-component context load where graphics needs four.
    * It also lets Poly strip query-internal global stores as GS side effects.
    */
   nir_shader *variants[] = {gs, *count, *rast};
   for (unsigned i = 0; i < ARRAY_SIZE(variants); ++i) {
      nir_shader *nir = variants[i];
      if (!nir)
         continue;

      nir_opt_ray_queries(nir);
      nir_remove_dead_variables(nir, nir_var_function_temp | nir_var_shader_temp,
                                 NULL);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (!nir->info.ray_queries)
         continue;

      nir_opt_ray_query_ranges(nir);
      if (!agx_nir_lower_gen1_ray_query(nir, rq_layout))
         return false;
   }

   return true;
}
