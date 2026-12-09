/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */

/* A mesh shader may use the API's whole shared memory budget (28 KiB) and
 * its whole output budget (32 KiB) at once; on G17P and M5 both used to live
 * in one 32 KiB block of threadgroup memory, so such shaders failed to
 * compile. With a spill pool (agx_mesh_spill_claim()) the outputs stay in
 * device memory until the API body ends. Check that the G17P and M5 lowerings
 * take that form exactly when the two do not fit together, size the slot as
 * the output arena, and keep threadgroup memory within 32 KiB; and that G17P
 * keeps part of an arena too large on its own in the slot for the export. */

#undef NDEBUG
#include "agx_compile.h"
#include "agx_nir_m5_mesh.h"
#include "nir_builder.h"

#include <assert.h>
#include <stdio.h>

#define ROOT_B 64

static nir_shader *
mesh_shader(unsigned shared_B, unsigned vec4s, unsigned vertices,
            unsigned primitives)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "mesh spill");
   nir_shader *s = b.shader;
   s->info.io_lowered = true;
   s->info.workgroup_size[0] = 32;
   s->info.workgroup_size[1] = s->info.workgroup_size[2] = 1;
   s->info.shared_size = shared_B;
   s->info.mesh.max_vertices_out = vertices;
   s->info.mesh.max_primitives_out = primitives;
   s->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   s->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES;
   s->info.per_primitive_outputs = VARYING_BIT_PRIMITIVE_INDICES;

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, vertices),
                                      nir_imm_int(&b, primitives),
                                      nir_imm_int(&b, 0));
   nir_def *f = nir_u2f32(&b, lane);
   if (shared_B) {
      /* The API body uses its shared memory around the output stores. */
      nir_store_shared(&b, lane, nir_imul_imm(&b, lane, 4), .align_mul = 4);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      f = nir_u2f32(&b, nir_load_shared(&b, 1, 32,
         nir_imm_int(&b, shared_B - 4), .align_mul = 4));
   }
   for (unsigned c = 0; c < 4; ++c) {
      nir_store_per_vertex_output(&b, f, lane, nir_imm_int(&b, 0),
         .write_mask = 1, .component = c, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   }
   for (unsigned v = 0; v < vec4s; ++v) {
      s->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + v);
      for (unsigned c = 0; c < 4; ++c) {
         nir_store_per_vertex_output(&b, nir_fadd_imm(&b, f, v * 4 + c), lane,
            nir_imm_int(&b, 0), .write_mask = 1, .component = c,
            .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0 + v, .num_slots = 1});
      }
   }
   for (unsigned c = 0; c < 3; ++c) {
      nir_store_per_primitive_output(&b, nir_iadd_imm(&b, lane, c), lane,
         nir_imm_int(&b, 0), .write_mask = 1, .component = c,
         .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
   }
   return s;
}

struct counts {
   unsigned xchg, global_stores, global_loads;
};

static struct counts
count(nir_shader *s)
{
   struct counts n = {0};
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(in, block) {
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(in);
            if (i->intrinsic == nir_intrinsic_global_atomic &&
                nir_intrinsic_atomic_op(i) == nir_atomic_op_xchg)
               n.xchg++;
            else if (i->intrinsic == nir_intrinsic_store_global)
               n.global_stores++;
            else if (i->intrinsic == nir_intrinsic_load_global)
               n.global_loads++;
         }
      }
   }
   return n;
}

/* Lower a fresh shader; returns whether it compiled and fills the results. */
static bool
lower(bool m5, unsigned shared_B, unsigned vec4s, unsigned vertices,
      unsigned primitives, bool pool, unsigned *spill_B, unsigned *tg_B,
      struct counts *n)
{
   nir_shader *s = mesh_shader(shared_B, vec4s, vertices, primitives);
   struct agx_m5_mesh_varyings varyings;
   const bool gathered = m5 ? agx_m5_mesh_gather_varyings(s, &varyings)
                            : agx_gen1_mesh_gather_varyings(s, &varyings);
   assert(gathered);
   varyings.spill_root_B = pool ? ROOT_B : 0;
   varyings.spill_B = ~0u;
   const bool ok = m5 ? agx_nir_lower_m5_mesh(s, &varyings)
                      : agx_nir_lower_gen1_mesh(s, &varyings);
   if (ok) {
      *spill_B = varyings.spill_B;
      *tg_B = s->info.shared_size;
      *n = count(s);
   }
   ralloc_free(s);
   return ok;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned m5 = 0; m5 < 2; ++m5) {
      const char *name = m5 ? "M5" : "G17P";
      unsigned spill_B, tg_B;
      struct counts n;

      /* 1. The API's limits together: 28 KiB shared memory and 256 vertices
       * and triangles with a position. Without a pool it still fails. */
      assert(!lower(m5, 28672, 0, 256, 256, false, &spill_B, &tg_B, &n));
      assert(lower(m5, 28672, 0, 256, 256, true, &spill_B, &tg_B, &n));
      /* The arena: 768 index bytes, 16 count bytes, 4 planes of 256
       * vertices, rounded to 64. */
      assert(spill_B == 4928);
      assert(tg_B == 28672 + 64 && tg_B <= 32768);
      /* One claim and one release; the body's stores and the copy back go
       * through the slot. */
      assert(n.xchg == 2 && n.global_stores > 0 && n.global_loads > 0);

      /* 2. 4 KiB shared memory and six user vec4s besides the position. */
      assert(!lower(m5, 4096, 6, 256, 256, false, &spill_B, &tg_B, &n));
      assert(lower(m5, 4096, 6, 256, 256, true, &spill_B, &tg_B, &n));
      assert(spill_B == ALIGN_POT(784 + 28 * 1024, 64) && tg_B == spill_B);
      assert(n.xchg == 2);

      /* 3. What fits together keeps threadgroup memory and no slot. */
      assert(lower(m5, 1024, 1, 64, 64, true, &spill_B, &tg_B, &n));
      assert(spill_B == 0 && n.xchg == 0 && n.global_loads == 0);
      assert(tg_B == 1024 + ALIGN_POT(ALIGN_POT(192, 16) + 16 + 8 * 256, 64));

      /* 4. Outputs that alone fill threadgroup memory: seven user vec4s and
       * the position at 256 vertices is exactly the API's 32 KiB, which the
       * index bytes and counts push past it. G17P leaves the last user-word
       * plane in the slot and stages it per export batch; M5 does not split
       * its arena. */
      assert(!lower(m5, 0, 7, 256, 256, false, &spill_B, &tg_B, &n));
      if (m5) {
         assert(!lower(m5, 0, 7, 256, 256, true, &spill_B, &tg_B, &n));
      } else {
         assert(lower(m5, 0, 7, 256, 256, true, &spill_B, &tg_B, &n));
         /* The slot holds the whole arena: 784 bytes, 32 planes of 1 KiB. */
         assert(spill_B == ALIGN_POT(784 + 32 * 1024, 64));
         /* Threadgroup memory: the arena less one plane, and one 32-word
          * window. */
         assert(tg_B == ALIGN_POT(784 + 31 * 1024, 64) + 128 && tg_B <= 32768);
         /* One claim, one release after the export. */
         assert(n.xchg == 2 && n.global_loads > 0);

         /* A vkd3d-proton shape: 128 vertices and triangles, a position, 16
          * user vec4s (34.8 KiB with the index bytes): the fewest planes
          * that fit stay in the slot. */
         assert(lower(m5, 0, 16, 128, 128, true, &spill_B, &tg_B, &n));
         assert(spill_B == ALIGN_POT(400 + 68 * 512, 64) && tg_B <= 32768);
         /* With API shared memory too, the body still spills as before. */
         assert(lower(m5, 16384, 16, 128, 128, true, &spill_B, &tg_B, &n));
         assert(tg_B <= 32768 && n.xchg == 2);
      }

      printf("%s mesh spill: ok\n", name);
   }
   /* G17P SIMD0 epilogue passes (cull, clip_m1_1, line_bias, unweld,
    * primitive_lv, primitive_stride_B) write threadgroup memory read by
    * subsequent UVB exports outside the subgroup; verify that a
    * subgroup-execution / workgroup-memory shared fence follows the last
    * epilogue store_shared before allocate_mesh_uvb_agx exactly when such a
    * pass runs. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_shader *s = mesh_shader(0, 1, 64, 64);
      if (mode == 1) {
         nir_function_impl *impl = nir_shader_get_entrypoint(s);
         nir_builder b = nir_builder_at(nir_after_impl(impl));
         nir_def *lane = nir_load_local_invocation_index(&b);
         s->info.outputs_written |= VARYING_BIT_PRIMITIVE_ID;
         s->info.per_primitive_outputs |= VARYING_BIT_PRIMITIVE_ID;
         nir_store_per_primitive_output(&b, lane, lane, nir_imm_int(&b, 0),
            .write_mask = 1, .component = 0, .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID,
                             .num_slots = 1});
      }
      struct agx_m5_mesh_varyings varyings;
      assert(agx_gen1_mesh_gather_varyings(s, &varyings));
      if (mode == 1)
         assert(varyings.primitive_stride_B > 0);
      if (mode == 2)
         varyings.clip_m1_1 = true;
      assert(agx_nir_lower_gen1_mesh(s, &varyings));

      bool seen_alloc = false;
      bool fenced_since_store = false;
      bool seen_tg_fence = false;
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(in, block) {
               if (seen_alloc || in->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *i = nir_instr_as_intrinsic(in);
               if (i->intrinsic == nir_intrinsic_allocate_mesh_uvb_agx) {
                  seen_alloc = true;
               } else if (i->intrinsic == nir_intrinsic_store_shared) {
                  fenced_since_store = false;
               } else if (i->intrinsic == nir_intrinsic_barrier &&
                          nir_intrinsic_execution_scope(i) == SCOPE_SUBGROUP &&
                          nir_intrinsic_memory_scope(i) == SCOPE_WORKGROUP &&
                          (nir_intrinsic_memory_modes(i) & nir_var_mem_shared)) {
                  fenced_since_store = true;
                  seen_tg_fence = true;
               }
            }
         }
      }
      assert(seen_alloc);
      if (mode == 0) {
         assert(!seen_tg_fence);
      } else {
         assert(seen_tg_fence && fenced_since_store);
      }
      ralloc_free(s);
   }
   printf("G17P epilogue TGSM fence: ok\n");
   glsl_type_singleton_decref();
   return 0;
}
