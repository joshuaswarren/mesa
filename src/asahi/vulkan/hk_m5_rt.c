/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_m5_rt.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx3_graphics_program.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/spirv.h"
#include "drm-uapi/asahi_drm.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_math.h"

#include "hk_device.h"
#include "hk_nir_m5_rt_packet.h"

static_assert(HK_M5_RT_POOL_B % 0x4000 == 0, "the pool is a multiple of 16 KiB");
static_assert((HK_M5_RT_FIRST_BLOCK + HK_M5_RT_BLOCKS) * HK_M5_RT_BLOCK_B <=
                 HK_M5_RT_POOL_B,
              "the table blocks fit the pool");
static_assert(HK_M5_RT_BLOCKS > 0 && HK_M5_RT_BLOCKS < (1u << 18),
              "the block count fits its 18-bit field");
static_assert(HK_M5_RT_TRI_SLOT >= HK_M5_RT_TRI_SLOT_BASE &&
                 HK_M5_RT_TRI_SLOT < HK_M5_RT_TRI_SLOT_BASE + HK_M5_RT_TRI_SLOT_COUNT &&
                 HK_M5_RT_AABB_SLOT >= HK_M5_RT_AABB_SLOT_BASE &&
                 HK_M5_RT_AABB_SLOT < HK_M5_RT_AABB_SLOT_BASE + HK_M5_RT_AABB_SLOT_COUNT &&
                 HK_M5_RT_SERIAL_SLOT_BASE + HK_M5_RT_SERIAL_SLOT_COUNT <= HK_M5_RT_SLOTS,
              "triangle, AABB, and serial slots fit the table");
static_assert(HK_M5_RT_S10_CANDS_B +
                    HK_M5_RT_S10_MAX_CANDS * HK_M5_RT_S10_CAND_STRIDE_B ==
                 HK_M5_RT_S10_STRIDE_B,
              "s10 candidate array fits the per-ray driver payload");

#define HK_M5_RT_SCS_STATE_B 0x8000u
#define HK_M5_RT_SCS_PAGE_B  4096u

/* BLAS / TLAS record layout constants (bvh/agx3_m5_legacy_leaf.comp). */
#define M5_TRI_MARKER_OPAQUE        0x8u
#define M5_TRI_GEOMETRY_MASK        0xffffffu
#define M5_PRIM_INDEX_MASK          0x3fffffffu
#define M5_PRIM_ROTATION_SHIFT      30u
#define M5_AABB_GEOMETRY_MASK       0x3fffffffu
#define M5_AABB_OPAQUE              (1u << 31)
#define M5_INST_FLAGS_B             8u
#define M5_INST_FACING_CULL_DISABLE (1u << 0)
#define M5_INST_FLIP_FACING         (1u << 1)
#define M5_INST_FORCE_OPAQUE        (1u << 2)
#define M5_INST_FORCE_NO_OPAQUE     (1u << 3)
#define M5_BOX_EPSILON              (1.0f / (1 << 20))

bool
hk_m5_rt_supported(const struct agx_device *dev)
{
   return agx_chip_g17_m5(dev->chip) &&
          agx_chip_isa_encoding(dev->chip) == AGX_ISA_ENCODING_AGX3C &&
          (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES);
}

static nir_def *
rt_scs_load(nir_builder *b, unsigned n, nir_def *addr)
{
   return nir_load_scs_indexed_agx(b, n, 32, addr, nir_imm_int(b, 0),
                                   .base = 0, .component = 4);
}

static void
rt_scs_store(nir_builder *b, nir_def *val, nir_def *addr)
{
   nir_store_scs_indexed_agx(b, val, addr, nir_imm_int(b, 0),
                             .base = 0, .component = 4);
}

static nir_def *
rt_s3_base(nir_builder *b, nir_def *tid)
{
   return nir_iadd_imm(b, nir_ishl_imm(b, tid, 6), 0x8000u);
}

static nir_def *
rt_s6_base(nir_builder *b, nir_def *tid, const struct hk_m5_rt *rt)
{
   return nir_iadd_imm(b, nir_ishl_imm(b, tid, 3), rt->driver_end);
}

static nir_def *
rt_lane_active(nir_builder *b, nir_def *active_mask, nir_def *lane)
{
   return nir_ine_imm(
      b, nir_iand(b, active_mask, nir_ishl(b, nir_imm_int(b, 1), lane)), 0);
}

static nir_def *
rt_effective_opaque(nir_builder *b, nir_def *ray_flags, nir_def *iflags,
                    nir_def *geom_opaque)
{
   nir_def *opaque = geom_opaque;
   opaque = nir_bcsel(b, nir_test_mask(b, iflags, M5_INST_FORCE_NO_OPAQUE),
                      nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, iflags, M5_INST_FORCE_OPAQUE),
                      nir_imm_true(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, ray_flags, SpvRayFlagsNoOpaqueKHRMask),
                      nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, ray_flags, SpvRayFlagsOpaqueKHRMask),
                      nir_imm_true(b), opaque);
   return opaque;
}

static nir_def *
rt_intersect_edge(nir_builder *b, nir_def *v0_x, nir_def *v0_y,
                  nir_def *v1_x, nir_def *v1_y)
{
   nir_def *x = nir_fsub(b, v1_x, v0_x);
   nir_def *y = nir_fsub(b, v1_y, v0_y);
   return nir_ior(b, nir_flt_imm(b, x, 0.0f),
                  nir_iand(b, nir_feq_imm(b, x, 0.0f), nir_flt_imm(b, y, 0.0f)));
}

static nir_def *
rt_intersect_vertex(nir_builder *b, nir_def *v0_x, nir_def *v1_x, nir_def *v2_x)
{
   nir_def *e0 = nir_fsub(b, v1_x, v0_x);
   nir_def *e1 = nir_fsub(b, v2_x, v0_x);
   return nir_iand(b, nir_fle_imm(b, e0, 0.0f), nir_fgt_imm(b, e1, 0.0f));
}

/* Watertight triangle test matching hk_nir_lower_m5_ray_queries.c, taking
 * pre-sheared vertices (sx, sy, sz_z) relative to the ray origin. */
static nir_def *
rt_test_sheared_tri(nir_builder *b, nir_def *sa, nir_def *sb, nir_def *sc,
                    nir_def **hit)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;

   nir_def *ax = nir_channel(b, sa, 0), *ay = nir_channel(b, sa, 1),
           *az = nir_channel(b, sa, 2);
   nir_def *bx = nir_channel(b, sb, 0), *by = nir_channel(b, sb, 1),
           *bz = nir_channel(b, sb, 2);
   nir_def *cx = nir_channel(b, sc, 0), *cy = nir_channel(b, sc, 1),
           *cz = nir_channel(b, sc, 2);

   nir_def *u = nir_fsub(b, nir_fmul(b, cx, by), nir_fmul(b, cy, bx));
   nir_def *vv = nir_fsub(b, nir_fmul(b, ax, cy), nir_fmul(b, ay, cx));
   nir_def *w = nir_fsub(b, nir_fmul(b, bx, ay), nir_fmul(b, by, ax));

   nir_def *any_neg = nir_ior(
      b, nir_ior(b, nir_flt_imm(b, u, 0.0f), nir_flt_imm(b, vv, 0.0f)),
      nir_flt_imm(b, w, 0.0f));
   nir_def *any_pos = nir_ior(
      b, nir_ior(b, nir_fgt_imm(b, u, 0.0f), nir_fgt_imm(b, vv, 0.0f)),
      nir_fgt_imm(b, w, 0.0f));
   nir_def *inside = nir_inot(b, nir_iand(b, any_neg, any_pos));

   nir_def *edge_a = nir_feq_imm(b, u, 0.0f);
   nir_def *edge_b = nir_feq_imm(b, vv, 0.0f);
   nir_def *edge_c = nir_feq_imm(b, w, 0.0f);
   nir_def *tie = inside;
   nir_push_if(b, nir_ior(b, edge_a, nir_ior(b, edge_b, edge_c)));
   {
      nir_def *own_edge = nir_ior(
         b,
         nir_ior(b, nir_iand(b, edge_a, rt_intersect_edge(b, bx, by, cx, cy)),
                 nir_iand(b, edge_b, rt_intersect_edge(b, cx, cy, ax, ay))),
         nir_iand(b, edge_c, rt_intersect_edge(b, ax, ay, bx, by)));
      nir_def *vert_a = nir_iand(b, edge_b, edge_c);
      nir_def *vert_b = nir_iand(b, edge_a, edge_c);
      nir_def *vert_c = nir_iand(b, edge_a, edge_b);
      nir_def *own_vertex = nir_ior(
         b,
         nir_ior(b, nir_iand(b, vert_a, rt_intersect_vertex(b, ax, bx, cx)),
                 nir_iand(b, vert_b, rt_intersect_vertex(b, bx, cx, ax))),
         nir_iand(b, vert_c, rt_intersect_vertex(b, cx, ax, bx)));
      nir_def *is_vertex = nir_ior(b, nir_ior(b, vert_a, vert_b), vert_c);
      tie = nir_iand(
         b, inside,
         nir_iand(b, own_edge, nir_ior(b, nir_inot(b, is_vertex), own_vertex)));
   }
   nir_pop_if(b, NULL);
   inside = nir_if_phi(b, tie, inside);

   nir_def *det = nir_fadd(b, u, nir_fadd(b, vv, w));
   nir_def *t = nir_fadd(b, nir_fadd(b, nir_fmul(b, u, az), nir_fmul(b, vv, bz)),
                         nir_fmul(b, w, cz));
   nir_def *inv_det = nir_frcp(b, det);

   *hit = nir_iand(b, inside, nir_fneu_imm(b, det, 0.0f));
   nir_def *res = nir_vec4(b, nir_fmul(b, t, inv_det), det,
                           nir_fmul(b, vv, inv_det), nir_fmul(b, w, inv_det));
   b->fp_math_ctrl = fp_math_ctrl;
   return res;
}

static nir_def *
rt_rotate_bary(nir_builder *b, nir_def *rot, nir_def *b1, nir_def *b2)
{
   nir_def *b0 = nir_fsub(b, nir_fsub_imm(b, 1.0f, b1), b2);
   nir_def *rot1 = nir_ieq_imm(b, rot, 1);
   nir_def *rot2 = nir_ieq_imm(b, rot, 2);
   nir_def *u = nir_bcsel(b, rot2, b2, nir_bcsel(b, rot1, b0, b1));
   nir_def *v = nir_bcsel(b, rot2, b0, nir_bcsel(b, rot1, b1, b2));
   return nir_vec2(b, u, v);
}

static nir_def *
rt_shear_vertex(nir_builder *b, nir_def *v, nir_def *org, nir_def *kx,
                nir_def *ky, nir_def *kz, nir_def *sx, nir_def *sy, nir_def *sz)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;
   nir_def *p = nir_fsub(b, v, org);
   nir_def *px = nir_vector_extract(b, p, kx);
   nir_def *py = nir_vector_extract(b, p, ky);
   nir_def *pz = nir_vector_extract(b, p, kz);
   nir_def *res = nir_vec3(b, nir_fsub(b, px, nir_fmul(b, sx, pz)),
                           nir_fsub(b, py, nir_fmul(b, sy, pz)),
                           nir_fmul(b, sz, pz));
   b->fp_math_ctrl = fp_math_ctrl;
   return res;
}

/* Decode per-lane ray-run metadata from s1_base + 0x00..0x3f:
 * lane_map[32] holds { u8 ray_lane_count, u8 offset_in_ray } per lane.
 * Must be read before any lane writes return_token[0..31] to s1. */
static void
rt_load_lane_map(nir_builder *b, nir_def *s1_base, nir_def *slane,
                 nir_def **active_mask_out, nir_def **is_leader_out,
                 nir_def **is_tail_out, nir_def **my_leader_out,
                 nir_def **ray_mask_out)
{
   nir_def *active_mask = nir_ballot(b, 1, 32, nir_imm_true(b));
   nir_def *lm_addr =
      nir_iadd(b, s1_base, nir_iand_imm(b, nir_ishl_imm(b, slane, 1), ~3u));
   nir_def *lm_word = rt_scs_load(b, 1, lm_addr);
   nir_def *lm_shift = nir_ishl_imm(b, nir_iand_imm(b, slane, 1), 4);
   nir_def *lm_half = nir_ushr(b, lm_word, lm_shift);
   nir_def *ray_cnt =
      nir_umax(b, nir_iand_imm(b, lm_half, 0xffu), nir_imm_int(b, 1));
   nir_def *off = nir_iand_imm(b, nir_ushr_imm(b, lm_half, 8), 0xffu);

   nir_def *is_leader = nir_ieq_imm(b, off, 0);
   nir_def *is_tail = nir_uge(b, nir_iadd_imm(b, off, 1), ray_cnt);
   nir_def *my_leader = nir_isub(b, slane, off);
   nir_def *clamped_cnt = nir_umin(b, ray_cnt, nir_imm_int(b, 32));
   nir_def *ray_mask = nir_ishl(
      b, nir_ushr(b, nir_imm_int(b, 0xffffffffu),
                  nir_isub(b, nir_imm_int(b, 32), clamped_cnt)),
      my_leader);

   *active_mask_out = active_mask;
   *is_leader_out = is_leader;
   *is_tail_out = is_tail;
   *my_leader_out = my_leader;
   *ray_mask_out = ray_mask;
}

/* Stage-B exit contract:
 * 1. Barrier so all s1 input reads across the clique complete before
 *    return_token[0..31] overwrites s1_base + 0x00..0x7f.
 * 2. Leader lanes (offset_in_ray == 0) write their 32-bit return_token to
 *    s1_base + 4 * slane:
 *      [11:0]  ray_id (sr58 & 0x0fff)
 *      [12]    instance_level_lsb (sr58 & 0x1000)
 *      [14:13] action: 0=cont+reload tmax, 1=cont, 2=early terminate, 3=suspend
 *      [24]    any_hit in this batch
 * 3. SCS publish barrier (17 09 00 06 00 00) immediately before stop. */
static void
rt_emit_return_token(nir_builder *b, nir_def *s1_base, nir_def *slane,
                     nir_def *raw_sr58, nir_def *is_leader,
                     nir_def *run_early_term, nir_def *run_suspend,
                     nir_def *run_has_op)
{
   nir_rt_scs_barrier_agx(b);

   nir_push_if(b, is_leader);
   {
      nir_def *act = nir_bcsel(
         b, run_early_term, nir_imm_int(b, 2),
         nir_bcsel(b, run_suspend, nir_imm_int(b, 3),
                   nir_bcsel(b, run_has_op, nir_imm_int(b, 0),
                             nir_imm_int(b, 1))));
      nir_def *tok = nir_ior(b, nir_iand_imm(b, raw_sr58, 0x1fffu),
                             nir_ishl_imm(b, act, 13));
      rt_scs_store(b, tok, nir_iadd(b, s1_base, nir_ishl_imm(b, slane, 2)));
   }
   nir_pop_if(b, NULL);

   nir_rt_scs_barrier_agx(b);
}

/* Segmented inclusive prefix sum of uint32 val over contiguous equal-my_leader
 * runs, guarding every shuffle_up against inactive lanes. */
static nir_def *
rt_segmented_prefix_sum(nir_builder *b, nir_def *val, nir_def *slane,
                        nir_def *my_leader, nir_def *active_mask)
{
   nir_def *sum = val;
   for (unsigned d = 1; d <= 2; d <<= 1) {
      nir_def *o_sum = nir_shuffle_up(b, sum, nir_imm_int(b, d));
      nir_def *o_ldr = nir_shuffle_up(b, my_leader, nir_imm_int(b, d));
      nir_def *ok = nir_iand(
         b,
         nir_iand(b, nir_uge_imm(b, slane, d),
                  rt_lane_active(b, active_mask, nir_iadd_imm(b, slane, -(int)d))),
         nir_ieq(b, o_ldr, my_leader));
      sum = nir_bcsel(b, ok, nir_iadd(b, sum, o_sum), sum);
   }
   return sum;
}

/* Stage-B triangle intersection callback (IFT slot 50). */
nir_shader *
hk_m5_rt_build_tri_program(const struct hk_m5_rt *rt)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_tri_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));

   nir_def *s1_base_top =
      nir_ishl_imm(&b, nir_u2u32(&b, nir_load_scs_batch_index_agx(&b)), 9);
   nir_def *s10_base = nir_iadd_imm(
      &b, nir_imul_imm(&b, tid, HK_M5_RT_S10_STRIDE_B), rt->stacks_end);

   /* Read per-lane leaf pointer early; lane_map and force_suspend are loaded
    * after triangle intersection (still uniform and strictly before return_token
    * writes) to keep them out of the peak-pressure intersection live range. */
   nir_def *leaf_lo =
      rt_scs_load(&b, 1, nir_iadd(&b, nir_iadd_imm(&b, s1_base_top, 0x40),
                                  nir_ishl_imm(&b, slane, 2)));
   nir_def *leaf_hi = nir_iand_imm(
      &b, rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base_top, 0xc4)), 0xffffu);
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo, leaf_hi);

   nir_def *hdr0 = rt_scs_load(&b, 2, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_FLAGS_B));
   nir_def *ray_flags = nir_channel(&b, hdr0, 0);
   nir_def *tmin = nir_channel(&b, hdr0, 1);

   nir_def *hdr1 = rt_scs_load(&b, 2, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
   nir_def *old_status = nir_channel(&b, hdr1, 0);
   nir_def *old_committed_t = nir_channel(&b, hdr1, 1);
   nir_def *old_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_COMMITTED);
   nir_def *old_new_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_NEW_COMMITTED);
   nir_def *term_first =
      nir_test_mask(&b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_def *skip_ray = nir_ior(
      &b, nir_test_mask(&b, ray_flags, SpvRayFlagsSkipTrianglesKHRMask),
      nir_iand(&b, old_cv, term_first));

   /* Per-lane hit outputs accumulated outside subgroup ops.
    * Both triangles in a leaf share the same effective opacity, so opaque hit
    * fields and non-opaque hit[0] fields are mutually exclusive and share
    * registers to reduce Stage-B GPR pressure. */
   nir_variable *has_op_v = nir_local_variable_create(b.impl, glsl_bool_type(), "has_op");
   nir_variable *op_t_v = nir_local_variable_create(b.impl, glsl_float_type(), "op_t");
   nir_variable *op_u_v = nir_local_variable_create(b.impl, glsl_float_type(), "op_u");
   nir_variable *op_v_v = nir_local_variable_create(b.impl, glsl_float_type(), "op_v");
   nir_variable *op_prim_v = nir_local_variable_create(b.impl, glsl_uint_type(), "op_prim");
   nir_variable *op_ff_v = nir_local_variable_create(b.impl, glsl_uint_type(), "op_ff");
   nir_variable *geom_v = nir_local_variable_create(b.impl, glsl_uint_type(), "geom");

   nir_variable *na_hit_v[2] = {
      nir_local_variable_create(b.impl, glsl_bool_type(), "na_hit0"),
      nir_local_variable_create(b.impl, glsl_bool_type(), "na_hit1"),
   };
   nir_variable *na_t_v[2] = {
      op_t_v,
      nir_local_variable_create(b.impl, glsl_float_type(), "na_t1"),
   };
   nir_variable *na_u_v[2] = {
      op_u_v,
      nir_local_variable_create(b.impl, glsl_float_type(), "na_u1"),
   };
   nir_variable *na_v_v[2] = {
      op_v_v,
      nir_local_variable_create(b.impl, glsl_float_type(), "na_v1"),
   };
   nir_variable *na_prim_v[2] = {
      op_prim_v,
      nir_local_variable_create(b.impl, glsl_uint_type(), "na_prim1"),
   };
   nir_variable *na_ff_v[2] = {
      op_ff_v,
      nir_local_variable_create(b.impl, glsl_uint_type(), "na_ff1"),
   };
   nir_store_var(&b, na_hit_v[0], nir_imm_false(&b), 1);
   nir_store_var(&b, na_hit_v[1], nir_imm_false(&b), 1);
   nir_store_var(&b, na_t_v[1], nir_imm_float(&b, INFINITY), 1);
   nir_store_var(&b, na_u_v[1], nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, na_v_v[1], nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, na_prim_v[1], nir_imm_int(&b, 0), 1);
   nir_store_var(&b, na_ff_v[1], nir_imm_int(&b, 0), 1);
   nir_store_var(&b, has_op_v, nir_imm_false(&b), 1);
   nir_store_var(&b, op_t_v, old_committed_t, 1);
   nir_store_var(&b, op_u_v, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, op_v_v, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, op_prim_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, op_ff_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, geom_v, nir_imm_int(&b, 0), 1);

   nir_push_if(&b, nir_iand(&b, nir_inot(&b, skip_ray), nir_ine_imm(&b, leaf_va, 0)));
   {
      nir_def *q0 = nir_load_global(&b, 4, 32, leaf_va, .align_mul = 16);
      nir_def *d0 = nir_channel(&b, q0, 0);

      nir_def *inst_va =
         nir_pack_64_2x32(&b, rt_scs_load(&b, 2, rt_s6_base(&b, tid, rt)));
      nir_def *zero_iflags = nir_imm_int(&b, 0);
      nir_def *iflags = zero_iflags;
      nir_push_if(&b, nir_ine_imm(&b, inst_va, 0));
      {
         iflags = nir_load_global(&b, 1, 32,
                                  nir_iadd_imm(&b, inst_va, M5_INST_FLAGS_B),
                                  .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
      iflags = nir_if_phi(&b, iflags, zero_iflags);

      nir_def *opaque =
         rt_effective_opaque(&b, ray_flags, iflags,
                             nir_test_mask(&b, d0, M5_TRI_MARKER_OPAQUE));
      nir_def *cull_op = nir_test_mask(&b, ray_flags, SpvRayFlagsCullOpaqueKHRMask);
      nir_def *cull_no = nir_test_mask(&b, ray_flags, SpvRayFlagsCullNoOpaqueKHRMask);
      nir_def *opacity_cull = nir_bcsel(&b, opaque, cull_op, cull_no);

      nir_push_if(&b, nir_inot(&b, opacity_cull));
      {
         nir_def *d[16];
         for (unsigned c = 0; c < 4; ++c)
            d[c] = nir_channel(&b, q0, c);
         for (unsigned q = 1; q < 4; ++q) {
            nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, leaf_va, 16 * q),
                                         .align_mul = 16);
            for (unsigned c = 0; c < 4; ++c)
               d[4 * q + c] = nir_channel(&b, v, c);
         }
         nir_store_var(&b, geom_v, nir_iand_imm(&b, d[13], M5_TRI_GEOMETRY_MASK), 1);

         /* Hardware-transformed object-space ray in s3[9..14] (+0x24..+0x38). */
         nir_def *s3_ray = rt_s3_base(&b, tid);
         nir_def *r0 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_ray, 0x20));
         nir_def *r1 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_ray, 0x30));
         nir_def *org = nir_vec3(&b, nir_channel(&b, r0, 1),
                                 nir_channel(&b, r0, 3), nir_channel(&b, r1, 1));
         nir_def *dir = nir_vec3(&b, nir_channel(&b, r0, 2),
                                 nir_channel(&b, r1, 0), nir_channel(&b, r1, 2));

         /* Compute watertight shear basis once for the pair record. */
         uint32_t fp_save = b.fp_math_ctrl;
         b.fp_math_ctrl |= nir_fp_exact;
         nir_def *abs_dir = nir_fabs(&b, dir);
         nir_def *ax_ = nir_channel(&b, abs_dir, 0);
         nir_def *ay_ = nir_channel(&b, abs_dir, 1);
         nir_def *az_ = nir_channel(&b, abs_dir, 2);
         nir_def *kz = nir_bcsel(
            &b, nir_fge(&b, ax_, ay_),
            nir_bcsel(&b, nir_fge(&b, ax_, az_), nir_imm_int(&b, 0), nir_imm_int(&b, 2)),
            nir_bcsel(&b, nir_fge(&b, ay_, az_), nir_imm_int(&b, 1), nir_imm_int(&b, 2)));
         nir_def *kx0 = nir_bcsel(&b, nir_ieq_imm(&b, kz, 2), nir_imm_int(&b, 0),
                                  nir_iadd_imm(&b, kz, 1));
         nir_def *ky0 = nir_bcsel(&b, nir_ieq_imm(&b, kx0, 2), nir_imm_int(&b, 0),
                                  nir_iadd_imm(&b, kx0, 1));
         nir_def *neg = nir_flt_imm(&b, nir_vector_extract(&b, dir, kz), 0.0f);
         nir_def *kx = nir_bcsel(&b, neg, ky0, kx0);
         nir_def *ky = nir_bcsel(&b, neg, kx0, ky0);
         nir_def *sz = nir_frcp(&b, nir_vector_extract(&b, dir, kz));
         nir_def *sx = nir_fmul(&b, nir_vector_extract(&b, dir, kx), sz);
         nir_def *sy = nir_fmul(&b, nir_vector_extract(&b, dir, ky), sz);
         b.fp_math_ctrl = fp_save;

         /* Shear all four pair vertices up front so org, shear basis, and raw
          * vertex coordinates die before either triangle test runs. */
         nir_def *v0 = nir_vec3(&b, d[1], d[5], d[9]);
         nir_def *v1 = nir_vec3(&b, d[2], d[6], d[10]);
         nir_def *v2 = nir_vec3(&b, d[3], d[7], d[11]);
         nir_def *v3 = nir_vec3(&b, d[4], d[8], d[12]);
         nir_def *sv0 = rt_shear_vertex(&b, v0, org, kx, ky, kz, sx, sy, sz);
         nir_def *sv1 = rt_shear_vertex(&b, v1, org, kx, ky, kz, sx, sy, sz);
         nir_def *sv2 = rt_shear_vertex(&b, v2, org, kx, ky, kz, sx, sy, sz);
         nir_def *sv3 = rt_shear_vertex(&b, v3, org, kx, ky, kz, sx, sy, sz);

         nir_def *cull_back =
            nir_test_mask(&b, ray_flags, SpvRayFlagsCullBackFacingTrianglesKHRMask);
         nir_def *cull_front =
            nir_test_mask(&b, ray_flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask);
         nir_def *no_fcull = nir_test_mask(&b, iflags, M5_INST_FACING_CULL_DISABLE);
         nir_def *flip = nir_test_mask(&b, iflags, M5_INST_FLIP_FACING);

         nir_def *word_a = d[14], *word_b = d[15];
         nir_def *has_b = nir_ine(&b, word_a, word_b);

         for (unsigned tri_i = 0; tri_i < 2; ++tri_i) {
            if (tri_i == 1)
               nir_push_if(&b, has_b);

            nir_def *sa = tri_i == 0 ? sv0 : sv2;
            nir_def *sb = sv1;
            nir_def *sc = tri_i == 0 ? sv2 : sv3;
            nir_def *word = tri_i == 0 ? word_a : word_b;

            nir_def *hit;
            nir_def *res = rt_test_sheared_tri(&b, sa, sb, sc, &hit);
            nir_def *t = nir_channel(&b, res, 0);
            nir_def *det = nir_channel(&b, res, 1);

            nir_def *ff = nir_ixor(&b, nir_fgt_imm(&b, det, 0.0f), flip);
            nir_def *fcull = nir_iand(&b, nir_bcsel(&b, ff, cull_front, cull_back),
                                      nir_inot(&b, no_fcull));

            nir_def *cur_cv = nir_ior(&b, old_cv, nir_load_var(&b, has_op_v));
            nir_def *cur_t = nir_bcsel(&b, opaque, nir_load_var(&b, op_t_v), old_committed_t);
            nir_def *upper_ok =
               nir_bcsel(&b, cur_cv, nir_flt(&b, t, cur_t), nir_fge(&b, cur_t, t));
            nir_def *in_iv = nir_iand(&b, nir_fge(&b, t, tmin), upper_ok);
            nir_def *accept =
               nir_iand(&b, nir_iand(&b, hit, in_iv), nir_inot(&b, fcull));

            nir_push_if(&b, accept);
            {
               nir_def *bary = rt_rotate_bary(
                  &b, nir_ushr_imm(&b, word, M5_PRIM_ROTATION_SHIFT),
                  nir_channel(&b, res, 2), nir_channel(&b, res, 3));
               nir_def *prim = nir_iand_imm(&b, word, M5_PRIM_INDEX_MASK);

               nir_def *ff_u = nir_b2i32(&b, ff);

               nir_push_if(&b, opaque);
               {
                  nir_store_var(&b, has_op_v, nir_imm_true(&b), 1);
                  nir_store_var(&b, op_t_v, t, 1);
                  nir_store_var(&b, op_u_v, nir_channel(&b, bary, 0), 1);
                  nir_store_var(&b, op_v_v, nir_channel(&b, bary, 1), 1);
                  nir_store_var(&b, op_prim_v, prim, 1);
                  nir_store_var(&b, op_ff_v, ff_u, 1);
               }
               nir_push_else(&b, NULL);
               {
                  nir_store_var(&b, na_hit_v[tri_i], nir_imm_true(&b), 1);
                  nir_store_var(&b, na_t_v[tri_i], t, 1);
                  nir_store_var(&b, na_u_v[tri_i], nir_channel(&b, bary, 0), 1);
                  nir_store_var(&b, na_v_v[tri_i], nir_channel(&b, bary, 1), 1);
                  nir_store_var(&b, na_prim_v[tri_i], prim, 1);
                  nir_store_var(&b, na_ff_v[tri_i], ff_u, 1);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);

            if (tri_i == 1)
               nir_pop_if(&b, NULL);
         }
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* Subgroup-uniform coordination across contiguous equal-tid runs.
    * Read all remaining s1 inputs here, strictly before return_token writes. */
   nir_def *s1_base =
      nir_ishl_imm(&b, nir_u2u32(&b, nir_load_scs_batch_index_agx(&b)), 9);
   nir_def *active_mask, *is_leader, *is_tail, *my_leader, *ray_mask;
   rt_load_lane_map(&b, s1_base, slane, &active_mask, &is_leader, &is_tail,
                    &my_leader, &ray_mask);
   nir_def *force_suspend = nir_ine_imm(
      &b, nir_ushr_imm(&b, rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4)), 16), 0);

   nir_def *has_op = nir_load_var(&b, has_op_v);
   nir_def *op_t = nir_load_var(&b, op_t_v);
   nir_def *na0 = nir_load_var(&b, na_hit_v[0]);
   nir_def *na1 = nir_load_var(&b, na_hit_v[1]);

   nir_def *any_op_wave = nir_ine_imm(&b, nir_ballot(&b, 1, 32, has_op), 0);
   nir_def *any_na_wave =
      nir_ine_imm(&b, nir_ballot(&b, 1, 32, nir_ior(&b, na0, na1)), 0);
   nir_def *has_dup =
      nir_ine_imm(&b, nir_ballot(&b, 1, 32, nir_inot(&b, is_leader)), 0);

   nir_variable *run_has_op_v =
      nir_local_variable_create(b.impl, glsl_bool_type(), "run_has_op");
   nir_variable *run_suspend_v =
      nir_local_variable_create(b.impl, glsl_bool_type(), "run_suspend");
   nir_store_var(&b, run_has_op_v, nir_imm_false(&b), 1);
   nir_store_var(&b, run_suspend_v, nir_imm_false(&b), 1);

   /* Fast path: 100% opaque wave where every active lane belongs to a
    * distinct ray (the common case for coherent primary/bounce rays). */
   nir_push_if(&b, nir_iand(&b, nir_inot(&b, any_na_wave), nir_inot(&b, has_dup)));
   {
      nir_def *early = nir_iand(&b, term_first, nir_ior(&b, old_cv, has_op));
      nir_def *susp = nir_iand(&b, force_suspend, nir_inot(&b, early));
      nir_store_var(&b, run_has_op_v, has_op, 1);
      nir_store_var(&b, run_suspend_v, susp, 1);

      nir_push_if(&b, has_op);
      {
         nir_def *inst_w = rt_scs_load(&b, 2, rt_s6_base(&b, tid, rt));
         rt_scs_store(&b,
                      nir_vec4(&b, op_t, nir_load_var(&b, op_u_v),
                               nir_load_var(&b, op_v_v),
                               nir_load_var(&b, op_prim_v)),
                      nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_COMMITTED_B));
         rt_scs_store(&b,
                      nir_vec4(&b, nir_load_var(&b, geom_v),
                               nir_load_var(&b, op_ff_v),
                               nir_channel(&b, inst_w, 0),
                               nir_channel(&b, inst_w, 1)),
                      nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_COMMITTED_B + 16));
         nir_def *st = nir_ior_imm(
            &b, old_status, HK_M5_RT_S10_COMMITTED | HK_M5_RT_S10_NEW_COMMITTED);
         st = nir_bcsel(&b, susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
         rt_scs_store(&b, nir_vec2(&b, st, op_t),
                      nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
         rt_scs_store(&b, hk_m5_rt_admit_tmax(&b, op_t),
                      nir_iadd_imm(&b, rt_s3_base(&b, tid), 0x18));
      }
      nir_push_else(&b, NULL);
      {
         nir_push_if(&b, susp);
         {
            rt_scs_store(&b, nir_ior_imm(&b, old_status, HK_M5_RT_S10_SUSPENDED),
                         nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   {
      /* General path: race-free segmented reduction for multi-hit runs and/or
       * non-opaque candidate appending. */
      nir_variable *run_min_t_v =
         nir_local_variable_create(b.impl, glsl_float_type(), "run_min_t");
      nir_variable *pref_v =
         nir_local_variable_create(b.impl, glsl_uint_type(), "pref");
      nir_store_var(&b, run_min_t_v, old_committed_t, 1);
      nir_store_var(&b, pref_v, nir_imm_int(&b, 0), 1);

      nir_push_if(&b, any_op_wave);
      {
         nir_def *r_t = nir_bcsel(&b, has_op, op_t, nir_imm_float(&b, INFINITY));
         nir_def *r_win = slane;
         nir_def *r_has = nir_b2i32(&b, has_op);

         for (unsigned d = 1; d <= 2; d <<= 1) {
            nir_def *o_t = nir_shuffle_down(&b, r_t, nir_imm_int(&b, d));
            nir_def *o_win = nir_shuffle_down(&b, r_win, nir_imm_int(&b, d));
            nir_def *o_has = nir_shuffle_down(&b, r_has, nir_imm_int(&b, d));
            nir_def *o_ldr = nir_shuffle_down(&b, my_leader, nir_imm_int(&b, d));
            nir_def *valid = nir_iand(
               &b,
               nir_iand(&b,
                        nir_iand(&b, nir_ult_imm(&b, slane, 32 - d),
                                 rt_lane_active(&b, active_mask,
                                                nir_iadd_imm(&b, slane, d))),
                        nir_ieq(&b, o_ldr, my_leader)),
               nir_ine_imm(&b, o_has, 0));
            nir_def *better =
               nir_iand(&b, valid,
                        nir_ior(&b, nir_ieq_imm(&b, r_has, 0), nir_flt(&b, o_t, r_t)));
            r_t = nir_bcsel(&b, better, o_t, r_t);
            r_win = nir_bcsel(&b, better, o_win, r_win);
            r_has = nir_bcsel(&b, valid, nir_imm_int(&b, 1), r_has);
         }

         /* Broadcast (r_t, r_win, r_has) from my_leader across the run. */
         for (unsigned d = 1; d <= 2; d <<= 1) {
            nir_def *o_t = nir_shuffle_up(&b, r_t, nir_imm_int(&b, d));
            nir_def *o_win = nir_shuffle_up(&b, r_win, nir_imm_int(&b, d));
            nir_def *o_has = nir_shuffle_up(&b, r_has, nir_imm_int(&b, d));
            nir_def *o_ldr = nir_shuffle_up(&b, my_leader, nir_imm_int(&b, d));
            nir_def *ok = nir_iand(
               &b,
               nir_iand(&b, nir_uge_imm(&b, slane, d),
                        rt_lane_active(&b, active_mask,
                                       nir_iadd_imm(&b, slane, -(int)d))),
               nir_ieq(&b, o_ldr, my_leader));
            r_t = nir_bcsel(&b, ok, o_t, r_t);
            r_win = nir_bcsel(&b, ok, o_win, r_win);
            r_has = nir_bcsel(&b, ok, o_has, r_has);
         }

         nir_def *r_has_b = nir_ine_imm(&b, r_has, 0);
         nir_store_var(&b, run_has_op_v, r_has_b, 1);
         nir_store_var(&b, run_min_t_v, nir_bcsel(&b, r_has_b, r_t, old_committed_t), 1);

         nir_push_if(&b, nir_iand(&b, r_has_b, nir_ieq(&b, slane, r_win)));
         {
            nir_def *inst_w = rt_scs_load(&b, 2, rt_s6_base(&b, tid, rt));
            rt_scs_store(&b,
                         nir_vec4(&b, op_t, nir_load_var(&b, op_u_v),
                                  nir_load_var(&b, op_v_v),
                                  nir_load_var(&b, op_prim_v)),
                         nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_COMMITTED_B));
            rt_scs_store(&b,
                         nir_vec4(&b, nir_load_var(&b, geom_v),
                                  nir_load_var(&b, op_ff_v),
                                  nir_channel(&b, inst_w, 0),
                                  nir_channel(&b, inst_w, 1)),
                         nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_COMMITTED_B + 16));
            rt_scs_store(&b, op_t, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_COMMITTED_T_B));
            rt_scs_store(&b, hk_m5_rt_admit_tmax(&b, op_t),
                         nir_iadd_imm(&b, rt_s3_base(&b, tid), 0x18));
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);

      nir_def *run_has_op = nir_load_var(&b, run_has_op_v);
      nir_def *new_cv = nir_ior(&b, old_cv, run_has_op);
      nir_def *new_new_cv = nir_ior(&b, old_new_cv, run_has_op);
      nir_def *run_early = nir_iand(&b, new_cv, term_first);
      nir_def *old_cnt = nir_iand_imm(&b, old_status, HK_M5_RT_S10_CAND_MASK);
      nir_def *old_ovf = nir_test_mask(&b, old_status, HK_M5_RT_S10_OVERFLOW);

      nir_push_if(&b, any_na_wave);
      {
         nir_def *new_ct = nir_load_var(&b, run_min_t_v);
         nir_def *t0 = nir_load_var(&b, na_t_v[0]);
         nir_def *t1 = nir_load_var(&b, na_t_v[1]);
         nir_def *ok0 = nir_iand(
            &b, nir_iand(&b, na0, nir_inot(&b, run_early)),
            nir_bcsel(&b, new_cv, nir_flt(&b, t0, new_ct), nir_fge(&b, new_ct, t0)));
         nir_def *ok1 = nir_iand(
            &b, nir_iand(&b, na1, nir_inot(&b, run_early)),
            nir_bcsel(&b, new_cv, nir_flt(&b, t1, new_ct), nir_fge(&b, new_ct, t1)));

         nir_def *my_cnt = nir_iadd(&b, nir_b2i32(&b, ok0), nir_b2i32(&b, ok1));
         nir_def *pref =
            rt_segmented_prefix_sum(&b, my_cnt, slane, my_leader, active_mask);
         nir_store_var(&b, pref_v, pref, 1);

         nir_def *geom = nir_load_var(&b, geom_v);
         nir_push_if(&b, ok0);
         {
            nir_def *slot = nir_isub(&b, nir_iadd(&b, old_cnt, pref), my_cnt);
            nir_push_if(&b, nir_ult_imm(&b, slot, HK_M5_RT_S10_MAX_CANDS));
            {
               nir_def *c_at = nir_iadd_imm(
                  &b, nir_iadd(&b, s10_base, nir_ishl_imm(&b, slot, 5)),
                  HK_M5_RT_S10_CANDS_B);
               rt_scs_store(&b,
                            nir_vec4(&b, t0, nir_load_var(&b, na_u_v[0]),
                                     nir_load_var(&b, na_v_v[0]),
                                     nir_load_var(&b, na_prim_v[0])),
                            c_at);
               nir_def *inst_w = rt_scs_load(&b, 2, rt_s6_base(&b, tid, rt));
               rt_scs_store(&b,
                            nir_vec4(&b, geom, nir_load_var(&b, na_ff_v[0]),
                                     nir_channel(&b, inst_w, 0),
                                     nir_channel(&b, inst_w, 1)),
                            nir_iadd_imm(&b, c_at, 16));
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);

         nir_push_if(&b, ok1);
         {
            nir_def *slot = nir_iadd_imm(&b, nir_iadd(&b, old_cnt, pref), -1);
            nir_push_if(&b, nir_ult_imm(&b, slot, HK_M5_RT_S10_MAX_CANDS));
            {
               nir_def *inst_w = rt_scs_load(&b, 2, rt_s6_base(&b, tid, rt));
               nir_def *c_at = nir_iadd_imm(
                  &b, nir_iadd(&b, s10_base, nir_ishl_imm(&b, slot, 5)),
                  HK_M5_RT_S10_CANDS_B);
               rt_scs_store(&b,
                            nir_vec4(&b, t1, nir_load_var(&b, na_u_v[1]),
                                     nir_load_var(&b, na_v_v[1]),
                                     nir_load_var(&b, na_prim_v[1])),
                            c_at);
               rt_scs_store(&b,
                            nir_vec4(&b, geom, nir_load_var(&b, na_ff_v[1]),
                                     nir_channel(&b, inst_w, 0),
                                     nir_channel(&b, inst_w, 1)),
                            nir_iadd_imm(&b, c_at, 16));
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);

      /* Unified s10.status write on each ray's tail lane. */
      nir_def *pref = nir_load_var(&b, pref_v);
      nir_def *total = nir_iadd(&b, old_cnt, pref);
      nir_def *tail_susp = nir_iand(
         &b, nir_inot(&b, run_early),
         nir_ior(&b, force_suspend,
                 nir_ugt_imm(&b, total, HK_M5_RT_S10_SUSPEND_THRESH)));

      nir_push_if(&b, nir_iand(&b, is_tail,
                               nir_ior(&b, nir_ior(&b, run_has_op, nir_ine_imm(&b, pref, 0)),
                                       tail_susp)));
      {
         nir_def *ovf =
            nir_ior(&b, old_ovf, nir_ugt_imm(&b, total, HK_M5_RT_S10_MAX_CANDS));
         nir_def *new_cnt = nir_umin(&b, total, nir_imm_int(&b, HK_M5_RT_S10_MAX_CANDS));
         nir_def *st = new_cnt;
         st = nir_bcsel(&b, ovf, nir_ior_imm(&b, st, HK_M5_RT_S10_OVERFLOW), st);
         st = nir_bcsel(&b, tail_susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
         st = nir_bcsel(&b, new_cv, nir_ior_imm(&b, st, HK_M5_RT_S10_COMMITTED), st);
         st = nir_bcsel(&b, new_new_cv,
                        nir_ior_imm(&b, st, HK_M5_RT_S10_NEW_COMMITTED), st);
         rt_scs_store(&b, st, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
      }
      nir_pop_if(&b, NULL);

      /* Broadcast per-ray suspend to the ray's leader lane. */
      nir_def *susp_ballot = nir_ballot(&b, 1, 32, nir_iand(&b, is_tail, tail_susp));
      nir_store_var(&b, run_suspend_v,
                    nir_ine_imm(&b, nir_iand(&b, susp_ballot, ray_mask), 0), 1);
   }
   nir_pop_if(&b, NULL);

   nir_def *run_has_op_f = nir_load_var(&b, run_has_op_v);
   nir_def *run_early_f =
      nir_iand(&b, term_first, nir_ior(&b, old_cv, run_has_op_f));
   rt_emit_return_token(&b, s1_base, slane, raw_sr58, is_leader, run_early_f,
                        nir_load_var(&b, run_suspend_v), run_has_op_f);
   return b.shader;
}

/* Stage-B AABB intersection callback (IFT slot 560). */
nir_shader *
hk_m5_rt_build_aabb_program(const struct hk_m5_rt *rt)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_aabb_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *batch = nir_u2u32(&b, nir_load_scs_batch_index_agx(&b));
   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));

   nir_def *s1_base = nir_ishl_imm(&b, batch, 9);
   nir_def *s3_base = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 6), 0x8000u);
   nir_def *s6_base = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 3), rt->driver_end);
   nir_def *s10_base = nir_iadd_imm(
      &b, nir_imul_imm(&b, tid, HK_M5_RT_S10_STRIDE_B), rt->stacks_end);

   /* Read all s1 inputs before any s1 output return_token writes. */
   nir_def *active_mask, *is_leader, *is_tail, *my_leader, *ray_mask;
   rt_load_lane_map(&b, s1_base, slane, &active_mask, &is_leader, &is_tail,
                    &my_leader, &ray_mask);
   nir_def *leaf_lo =
      rt_scs_load(&b, 1, nir_iadd(&b, nir_iadd_imm(&b, s1_base, 0x40),
                                  nir_ishl_imm(&b, slane, 2)));
   nir_def *meta_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *leaf_hi = nir_iand_imm(&b, meta_c4, 0xffffu);
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, meta_c4, 16), 0);
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo, leaf_hi);

   nir_def *hdr0 = rt_scs_load(&b, 2, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_FLAGS_B));
   nir_def *ray_flags = nir_channel(&b, hdr0, 0);
   nir_def *tmin = nir_channel(&b, hdr0, 1);

   nir_def *hdr1 = rt_scs_load(&b, 2, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
   nir_def *old_status = nir_channel(&b, hdr1, 0);
   nir_def *old_committed_t = nir_channel(&b, hdr1, 1);
   nir_def *old_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_COMMITTED);
   nir_def *old_new_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_NEW_COMMITTED);
   nir_def *term_first =
      nir_test_mask(&b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_def *run_early = nir_iand(&b, old_cv, term_first);
   nir_def *skip_ray = nir_ior(
      &b, nir_test_mask(&b, ray_flags, SpvRayFlagsSkipAABBsKHRMask), run_early);

   nir_def *inst_w = rt_scs_load(&b, 2, s6_base);
   nir_def *inst_lo = nir_channel(&b, inst_w, 0);
   nir_def *inst_hi = nir_channel(&b, inst_w, 1);
   nir_def *inst_va = nir_pack_64_2x32(&b, inst_w);

   nir_variable *hit_v = nir_local_variable_create(b.impl, glsl_bool_type(), "hit");
   nir_variable *tn_v = nir_local_variable_create(b.impl, glsl_float_type(), "tn");
   nir_variable *prim_v = nir_local_variable_create(b.impl, glsl_uint_type(), "prim");
   nir_variable *geom_v = nir_local_variable_create(b.impl, glsl_uint_type(), "geom");
   nir_variable *cflags_v = nir_local_variable_create(b.impl, glsl_uint_type(), "cflags");
   nir_store_var(&b, hit_v, nir_imm_false(&b), 1);
   nir_store_var(&b, tn_v, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, prim_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, geom_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, cflags_v, nir_imm_int(&b, HK_M5_RT_CAND_IS_AABB), 1);

   nir_push_if(&b, nir_iand(&b, nir_inot(&b, skip_ray), nir_ine_imm(&b, leaf_va, 0)));
   {
      nir_def *d[12];
      for (unsigned q = 0; q < 3; ++q) {
         nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, leaf_va, 16 * q),
                                      .align_mul = 16);
         for (unsigned c = 0; c < 4; ++c)
            d[4 * q + c] = nir_channel(&b, v, c);
      }
      nir_def *lo = nir_vec3(&b, d[1], d[2], d[3]);
      nir_def *hi = nir_vec3(&b, d[4], d[5], d[6]);
      nir_def *geom_word = d[7];

      nir_def *zero_iflags = nir_imm_int(&b, 0);
      nir_def *iflags = zero_iflags;
      nir_push_if(&b, nir_ine_imm(&b, inst_va, 0));
      {
         iflags = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, inst_va, M5_INST_FLAGS_B),
                                  .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
      iflags = nir_if_phi(&b, iflags, zero_iflags);

      nir_def *opaque =
         rt_effective_opaque(&b, ray_flags, iflags,
                             nir_test_mask(&b, geom_word, M5_AABB_OPAQUE));
      nir_def *cull_op = nir_test_mask(&b, ray_flags, SpvRayFlagsCullOpaqueKHRMask);
      nir_def *cull_no = nir_test_mask(&b, ray_flags, SpvRayFlagsCullNoOpaqueKHRMask);
      nir_def *opacity_cull = nir_bcsel(&b, opaque, cull_op, cull_no);

      nir_push_if(&b, nir_inot(&b, opacity_cull));
      {
         nir_def *r0 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_base, 0x20));
         nir_def *r1 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_base, 0x30));
         nir_def *org = nir_vec3(&b, nir_channel(&b, r0, 1),
                                 nir_channel(&b, r0, 3), nir_channel(&b, r1, 1));
         nir_def *dir = nir_vec3(&b, nir_channel(&b, r0, 2),
                                 nir_channel(&b, r1, 0), nir_channel(&b, r1, 2));

         /* Safe reciprocal and conservative slab test matching m5_box_hit. */
         nir_def *inv = nir_frcp(&b, dir);
         nir_def *big_s =
            nir_ior_imm(&b, nir_iand_imm(&b, dir, 0x80000000u), 0x7f7fffffu);
         nir_def *inf =
            nir_ieq_imm(&b, nir_iand_imm(&b, inv, 0x7f800000u), 0x7f800000u);
         nir_def *inv_dir = nir_bcsel(&b, inf, big_s, inv);

         nir_def *t0 = nir_fmul(&b, nir_fsub(&b, lo, org), inv_dir);
         nir_def *t1 = nir_fmul(&b, nir_fsub(&b, hi, org), inv_dir);
         nir_def *tn3 = nir_fmin(&b, t0, t1);
         nir_def *tf3 = nir_fmax(&b, t0, t1);
         nir_def *still =
            nir_ieq_imm(&b, nir_iand_imm(&b, inv_dir, 0x7fffffffu), 0x7f7fffffu);
         nir_def *in_slab =
            nir_iand(&b, nir_fge(&b, org, lo), nir_fge(&b, hi, org));
         nir_def *big = nir_imm_vec3(&b, FLT_MAX, FLT_MAX, FLT_MAX);
         nir_def *nbig = nir_fneg(&b, big);
         tn3 = nir_bcsel(&b, still, nir_bcsel(&b, in_slab, nbig, big), tn3);
         tf3 = nir_bcsel(&b, still, nir_bcsel(&b, in_slab, big, nbig), tf3);
         nir_def *tn = nir_fmax(&b, nir_fmax(&b, nir_channel(&b, tn3, 0),
                                             nir_channel(&b, tn3, 1)),
                                nir_channel(&b, tn3, 2));
         nir_def *tf = nir_fmin(&b, nir_fmin(&b, nir_channel(&b, tf3, 0),
                                             nir_channel(&b, tf3, 1)),
                                nir_channel(&b, tf3, 2));
         tn = nir_fsub(&b, tn, nir_fmul_imm(&b, nir_fabs(&b, tn), M5_BOX_EPSILON));
         tf = nir_fadd(&b, tf, nir_fmul_imm(&b, nir_fabs(&b, tf), M5_BOX_EPSILON));
         nir_def *box_hit = nir_iand(
            &b, nir_fge(&b, tf, tn),
            nir_iand(&b, nir_fge(&b, tf, tmin), nir_fge(&b, old_committed_t, tn)));

         nir_store_var(&b, hit_v, box_hit, 1);
         nir_store_var(&b, tn_v, tn, 1);
         nir_store_var(&b, prim_v, nir_iand_imm(&b, d[8], M5_PRIM_INDEX_MASK), 1);
         nir_store_var(&b, geom_v, nir_iand_imm(&b, geom_word, M5_AABB_GEOMETRY_MASK), 1);
         nir_def *cf = nir_bcsel(&b, opaque,
                                 nir_imm_int(&b, HK_M5_RT_CAND_IS_AABB | HK_M5_RT_CAND_OPAQUE),
                                 nir_imm_int(&b, HK_M5_RT_CAND_IS_AABB));
         nir_store_var(&b, cflags_v, cf, 1);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_def *hit = nir_load_var(&b, hit_v);
   nir_def *hit_ballot = nir_ballot(&b, 1, 32, hit);
   nir_def *old_cnt = nir_iand_imm(&b, old_status, HK_M5_RT_S10_CAND_MASK);
   nir_def *old_ovf = nir_test_mask(&b, old_status, HK_M5_RT_S10_OVERFLOW);

   nir_variable *pref_v =
      nir_local_variable_create(b.impl, glsl_uint_type(), "pref");
   nir_store_var(&b, pref_v, nir_imm_int(&b, 0), 1);

   nir_push_if(&b, nir_ine_imm(&b, hit_ballot, 0));
   {
      nir_def *pref = rt_segmented_prefix_sum(&b, nir_b2i32(&b, hit), slane,
                                              my_leader, active_mask);
      nir_store_var(&b, pref_v, pref, 1);

      nir_push_if(&b, hit);
      {
         nir_def *slot = nir_iadd_imm(&b, nir_iadd(&b, old_cnt, pref), -1);
         nir_push_if(&b, nir_ult_imm(&b, slot, HK_M5_RT_S10_MAX_CANDS));
         {
            nir_def *c_at = nir_iadd_imm(
               &b, nir_iadd(&b, s10_base, nir_ishl_imm(&b, slot, 5)),
               HK_M5_RT_S10_CANDS_B);
            rt_scs_store(&b,
                         nir_vec4(&b, nir_load_var(&b, tn_v),
                                  nir_imm_float(&b, 0.0f),
                                  nir_imm_float(&b, 0.0f),
                                  nir_load_var(&b, prim_v)),
                         c_at);
            rt_scs_store(&b,
                         nir_vec4(&b, nir_load_var(&b, geom_v),
                                  nir_load_var(&b, cflags_v), inst_lo, inst_hi),
                         nir_iadd_imm(&b, c_at, 16));
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_def *pref = nir_load_var(&b, pref_v);
   nir_def *total = nir_iadd(&b, old_cnt, pref);
   nir_def *tail_susp = nir_iand(
      &b, nir_inot(&b, run_early),
      nir_ior(&b, force_suspend,
              nir_ugt_imm(&b, total, HK_M5_RT_S10_SUSPEND_THRESH)));

   nir_push_if(&b, nir_iand(&b, is_tail,
                            nir_ior(&b, nir_ine_imm(&b, pref, 0), tail_susp)));
   {
      nir_def *ovf =
         nir_ior(&b, old_ovf, nir_ugt_imm(&b, total, HK_M5_RT_S10_MAX_CANDS));
      nir_def *new_cnt = nir_umin(&b, total, nir_imm_int(&b, HK_M5_RT_S10_MAX_CANDS));
      nir_def *st = new_cnt;
      st = nir_bcsel(&b, ovf, nir_ior_imm(&b, st, HK_M5_RT_S10_OVERFLOW), st);
      st = nir_bcsel(&b, tail_susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
      st = nir_bcsel(&b, old_cv, nir_ior_imm(&b, st, HK_M5_RT_S10_COMMITTED), st);
      st = nir_bcsel(&b, old_new_cv,
                     nir_ior_imm(&b, st, HK_M5_RT_S10_NEW_COMMITTED), st);
      rt_scs_store(&b, st, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
   }
   nir_pop_if(&b, NULL);

   nir_def *susp_ballot = nir_ballot(&b, 1, 32, nir_iand(&b, is_tail, tail_susp));
   nir_def *run_suspend = nir_ine_imm(&b, nir_iand(&b, susp_ballot, ray_mask), 0);
   rt_emit_return_token(&b, s1_base, slane, raw_sr58, is_leader, run_early,
                        run_suspend, nir_imm_false(&b));
   return b.shader;
}

nir_shader *
hk_m5_rt_build_nop_program(const struct hk_m5_rt *rt)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_nop_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *batch = nir_u2u32(&b, nir_load_scs_batch_index_agx(&b));
   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));
   nir_def *s1_base = nir_ishl_imm(&b, batch, 9);
   nir_def *s10_base = nir_iadd_imm(
      &b, nir_imul_imm(&b, tid, HK_M5_RT_S10_STRIDE_B), rt->stacks_end);

   nir_def *active_mask, *is_leader, *is_tail, *my_leader, *ray_mask;
   rt_load_lane_map(&b, s1_base, slane, &active_mask, &is_leader, &is_tail,
                    &my_leader, &ray_mask);
   nir_def *meta_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, meta_c4, 16), 0);

   nir_push_if(&b, nir_iand(&b, is_leader, force_suspend));
   {
      nir_def *st = rt_scs_load(&b, 1, nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
      rt_scs_store(&b, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED),
                   nir_iadd_imm(&b, s10_base, HK_M5_RT_S10_STATUS_B));
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, s1_base, slane, raw_sr58, is_leader,
                        nir_imm_false(&b), force_suspend, nir_imm_false(&b));
   return b.shader;
}

bool
hk_m5_rt_upload_program(struct hk_device *dev, nir_shader *nir,
                        struct hk_m5_rt_program *out)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   struct agx_shader_key key = {
      .dev = agx_gather_device_key(&dev->dev),
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   agx_preprocess_nir(nir);
   if (!agx_compile_shader_nir(nir, &key, &part)) {
      mesa_loge("M5 RT intersection program compile failed (%s)",
                nir->info.name ? nir->info.name : "?");
      return false;
   }

   if (part.info.rodata.size_16) {
      mesa_loge("M5 RT intersection program has unexpected rodata (%s: %u halfs)",
                nir->info.name ? nir->info.name : "?",
                part.info.rodata.size_16);
      free(part.binary);
      return false;
   }

   const unsigned size = part.info.main_size;
   const unsigned at = ALIGN_POT(rt->code_used, HK_M5_RT_CODE_ALIGN);
   bool ok = size && part.info.main_offset + size <= part.info.binary_size &&
             at + size <= HK_M5_RT_CODE_B;
   if (ok) {
      memcpy((uint8_t *)agx_bo_map(rt->code) + at,
             (const uint8_t *)part.binary + part.info.main_offset, size);
      rt->code_used = at + size;
      *out = (struct hk_m5_rt_program){
         .va = rt->code->va->addr + at,
         .size = size,
         .nr_gprs = part.info.nr_gprs,
         .staging_known = part.info.agx3_staging_known,
         .staging_halfs = part.info.agx3_staging_halfs,
      };
   }
   free(part.binary);
   return ok;
}

uint64_t
hk_m5_rt_upload_entry(struct hk_device *dev, const struct hk_m5_rt_program *body)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   const unsigned at = ALIGN_POT(rt->code_used, HK_M5_RT_CODE_ALIGN);
   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = rt->code->va->addr + at,
      .shader_va = body->va,
      .shader_binary_size = body->size,
      .nr_gprs = body->nr_gprs,
      .compiler_d_valid = body->staging_known,
      .compiler_d = body->staging_halfs * 2,
      .usc_clusters = dev->dev.params.num_clusters_total,
   };
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_compute_program_generate(dev->dev.chip, &desc, &program) ||
       at + program.length > HK_M5_RT_CODE_B)
      return 0;
   memcpy((uint8_t *)agx_bo_map(rt->code) + at, program.bytes, program.length);
   rt->code_used = at + program.length;
   return desc.program_va;
}

static bool
hk_m5_rt_init_table(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   struct hk_m5_rt_program tri_body, aabb_body, nop_body;

   nir_shader *tri_nir = hk_m5_rt_build_tri_program(rt);
   bool ok = hk_m5_rt_upload_program(dev, tri_nir, &tri_body);
   ralloc_free(tri_nir);
   if (!ok)
      return false;

   nir_shader *aabb_nir = hk_m5_rt_build_aabb_program(rt);
   ok = hk_m5_rt_upload_program(dev, aabb_nir, &aabb_body);
   ralloc_free(aabb_nir);
   if (!ok)
      return false;

   nir_shader *nop_nir = hk_m5_rt_build_nop_program(rt);
   ok = hk_m5_rt_upload_program(dev, nop_nir, &nop_body);
   ralloc_free(nop_nir);
   if (!ok)
      return false;

   const uint64_t tri_entry = hk_m5_rt_upload_entry(dev, &tri_body);
   const uint64_t aabb_entry = hk_m5_rt_upload_entry(dev, &aabb_body);
   const uint64_t nop_entry = hk_m5_rt_upload_entry(dev, &nop_body);
   if (!tri_entry || !aabb_entry || !nop_entry)
      return false;

   uint64_t *table = (uint64_t *)((uint8_t *)agx_bo_map(rt->pool) +
                                  HK_M5_RT_FIRST_BLOCK * HK_M5_RT_BLOCK_B);
   const unsigned slots = rt->table_blocks * (HK_M5_RT_BLOCK_B / HK_M5_RT_ENTRY_B);
   for (unsigned s = 0; s < slots; ++s) {
      if (s >= HK_M5_RT_TRI_SLOT_BASE &&
          s < HK_M5_RT_TRI_SLOT_BASE + HK_M5_RT_TRI_SLOT_COUNT) {
         table[2 * s] = tri_entry;
         table[2 * s + 1] = HK_M5_RT_TRI_CTRL;
      } else if (s >= HK_M5_RT_AABB_SLOT_BASE &&
                 s < HK_M5_RT_AABB_SLOT_BASE + HK_M5_RT_AABB_SLOT_COUNT) {
         table[2 * s] = aabb_entry;
         table[2 * s + 1] = HK_M5_RT_AABB_CTRL;
      } else if (s >= HK_M5_RT_NONLEAF_SLOT_BASE &&
                 s < HK_M5_RT_NONLEAF_SLOT_BASE + HK_M5_RT_NONLEAF_SLOT_COUNT) {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_NONLEAF_CTRL;
      } else if (s >= HK_M5_RT_SERIAL_SLOT_BASE &&
                 s < HK_M5_RT_SERIAL_SLOT_BASE + HK_M5_RT_SERIAL_SLOT_COUNT) {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_SERIAL_CTRL;
      } else {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_NOP_CTRL;
      }
   }

   rt->default_program = nop_entry;
   rt->default_control = HK_M5_RT_DEFAULT_CTRL;
   return true;
}

VkResult
hk_m5_rt_init(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   memset(rt, 0, sizeof(*rt));
   if (!hk_m5_rt_supported(&dev->dev))
      return VK_SUCCESS;

   /* One instance level (a TLAS over BLASes). The stack covers the deepest
    * node chain the M5 planner builds, seven pending siblings per level.
    * The 512-byte driver payload holds the per-ray query state, committed
    * opaque hit, and up to 14 non-opaque/AABB candidates. */
   rt->layout = (struct hk_m5_rt_layout){
      .cliques = 32,
      .depth = 232,
      .levels = 1,
      .user_B = 0,
      .driver_B = HK_M5_RT_S10_STRIDE_B,
   };
   rt->scs_layout = hk_m5_rt_pack_layout(&rt->layout);
   uint32_t total_B;
   if (!hk_m5_rt_layout_ends(rt->scs_layout, &rt->stacks_end, &rt->driver_end,
                             &total_B))
      return VK_SUCCESS;
   /* The auxiliary allocation is a per-USC page count on top of the
    * layout's pages; the kernel allots at least 8. Take the fixed state
    * (sections 1 and 2) and the level records (section 6). */
   const uint32_t level_B =
      rt->layout.cliques * 256 * (rt->layout.levels + (rt->layout.levels > 1));
   rt->user_start = rt->driver_end + level_B;
   rt->auxiliary_pages =
      DIV_ROUND_UP(HK_M5_RT_SCS_STATE_B + level_B, HK_M5_RT_SCS_PAGE_B);

   rt->pool_B = HK_M5_RT_POOL_B;
   rt->pool = agx_bo_create(&dev->dev, rt->pool_B, rt->pool_B,
                            AGX_BO_WRITEBACK, "M5 intersection table");
   enum agx_bo_flags code_flags = AGX_BO_EXEC | AGX_BO_LOW_VA;
   rt->code = agx_bo_create(&dev->dev, HK_M5_RT_CODE_B, HK_M5_RT_CODE_ALIGN,
                            code_flags, "M5 intersection programs");
   rt->as_table_uniform =
      agx_bo_create(&dev->dev, 4096, 4096, AGX_BO_WRITEBACK,
                    "M5 RT AS table uniform");
   if (!rt->pool || !rt->code || !rt->as_table_uniform ||
       !agx_bo_map(rt->pool) || !agx_bo_map(rt->code) ||
       !agx_bo_map(rt->as_table_uniform)) {
      hk_m5_rt_finish(dev);
      return VK_SUCCESS;
   }
   memset(agx_bo_map(rt->pool), 0, rt->pool_B);
   memset(agx_bo_map(rt->code), 0, HK_M5_RT_CODE_B);
   memset(agx_bo_map(rt->as_table_uniform), 0, 4096);
   uint64_t *u = (uint64_t *)agx_bo_map(rt->as_table_uniform);
   u[0] = rt->as_table_uniform->va->addr + 64u;
   u[1] = rt->as_table_uniform->va->addr + 128u + 48u;
   if (dev->m5_as_table_va)
      u[2] = dev->m5_as_table_va->addr;
   rt->table_blocks = HK_M5_RT_BLOCKS;
   if (!hk_m5_rt_init_table(dev)) {
      hk_m5_rt_finish(dev);
      return VK_SUCCESS;
   }
   rt->enabled = true;
   return VK_SUCCESS;
}

void
hk_m5_rt_finish(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   agx_bo_unreference(&dev->dev, rt->pool);
   agx_bo_unreference(&dev->dev, rt->code);
   agx_bo_unreference(&dev->dev, rt->as_table_uniform);
   memset(rt, 0, sizeof(*rt));
}

void
hk_m5_rt_fill_compute(const struct hk_device *dev,
                      struct drm_asahi_cmd_compute_with_prior *cmd)
{
   const struct hk_m5_rt *rt = &dev->m5_rt;
   assert(rt->enabled);
   cmd->scs_layout = rt->scs_layout;
   cmd->cdm_auxiliary_allocation = rt->auxiliary_pages;
   cmd->intersection_pool = rt->pool->va->addr;
   cmd->intersection_pool_bytes = rt->pool_B;
   cmd->intersection_first = HK_M5_RT_FIRST_BLOCK;
   cmd->intersection_count = rt->table_blocks;
   cmd->intersection_default_program = rt->default_program;
   cmd->intersection_default_control = rt->default_control;
}
