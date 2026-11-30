/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_ray_query on the native M5 acceleration-structure format, traversed
 * in software: every rq_* intrinsic lowers to ALU and read-only global loads
 * of the image the M5 builder writes (bvh/agx3_m5_legacy_*.comp). It needs no
 * ray-tracing unit, uniform, command field or scratch memory of its own, so
 * it works in every shader stage.
 *
 * Image layout read here (offsets relative to the 1 KiB-aligned image start,
 * which is the acceleration structure's device address rounded up to 1 KiB):
 *
 *  - slot 0 (bytes 0..63): the root node; slots 1 and 2: the header, with
 *    the readiness word at 0xa0 (zero for an empty structure).
 *  - Every node is eight 64-bit words. The low 16 bits of the words hold the
 *    node header: word 0 bits 0..7 the node kind (bits 1..3 the quantized-
 *    triangle block capacity of a triangle leaf), bits 8..15 the X exponent;
 *    words 1..3 the upper 16 bits of the binary32 base point; word 4 the Y
 *    and Z exponents; words 5 and 6 the first child slot; word 7 the child
 *    count. Word t also holds child t's box, 7 bits per bound, which
 *    dequantizes to base + q * 2^(exponent - 127) and contains the child.
 *  - An inner node's children are nodes in consecutive slots. A triangle
 *    leaf's children are its quantized blocks, then one 64-byte record per
 *    triangle pair; a bounding-box leaf's are 48-byte records packed from the
 *    first child slot; an instance leaf's are 128-byte instance records.
 *
 * Traversal keeps, per query, a stack of (first child slot, mask of children
 * still to visit) per node level, with a flag for instance records, plus the
 * records of one leaf still to test. Both make rayQueryProceedEXT resumable
 * at any candidate. Child boxes are tested conservatively, triangles with the
 * watertight test of hk_nir_ray_tracing.c (shared edges and vertices are hit
 * once).
 */

#include "hk_nir_ray_tracing.h"

#include <float.h>

#include "compiler/spirv/spirv.h"
#include "nir_builder.h"
#include "util/hash_table.h"

/* Image header (bvh/agx3_m5_legacy_envelope.comp). */
#define M5_AS_READY_B 0xa0u
#define M5_ROOT_SLOT  0u
#define M5_SLOT_B     64u

/* Node kinds, word 0 bits 0..7 (bvh/agx3_m5_legacy_leaf.comp). A triangle
 * leaf is the inner code with its block capacity in bits 1..3. */
#define M5_NODE_INNER     0xa0u
#define M5_NODE_INSTANCES 0xe1u
#define M5_NODE_AABBS     0x81u
#define M5_NODE_CAPACITY_SHIFT 1u
#define M5_NODE_CAPACITY_MASK  0x7u

/* Child box quantization: lower X, Y, Z then upper X, Y, Z. */
static const unsigned m5_box_shift[6] = {57, 50, 43, 36, 29, 22};

/* Triangle pair record, 64 bytes: marker (opacity type), X, Y and Z of four
 * vertices, geometry index, primitive words of triangles A = (v0, v1, v2)
 * and B = (v2, v1, v3). A record that holds one triangle repeats word A. */
#define M5_TRI_MARKER_OPAQUE 0x8u
#define M5_TRI_GEOMETRY_MASK 0xffffffu
#define M5_PRIM_INDEX_MASK   0x3fffffffu
#define M5_PRIM_ROTATION_SHIFT 30u

/* Bounding-box record, 48 bytes: marker, min at +4, max at +16, geometry
 * index with the opaque flag in bit 31 at +28, primitive index at +32. */
#define M5_AABB_RECORD_B      48u
#define M5_AABB_GEOMETRY_MASK 0x3fffffffu
#define M5_AABB_OPAQUE        (1u << 31)

/* Instance record, 128 bytes (two slots). */
#define M5_INST_RECORD_SLOTS 2u
#define M5_INST_FLAGS_B      8u   /* VkGeometryInstanceFlagsKHR */
#define M5_INST_MASK_B       12u
#define M5_INST_WTO_B        16u  /* 4 columns of 3 binary32 */
#define M5_INST_BLAS_B       88u
#define M5_INST_CUSTOM_B     96u
#define M5_INST_INDEX_B      100u
#define M5_INST_TRANSFORM_B  104u /* signed offset to the transform entry */
/* Transform entry: object-to-world (4 columns of 3), then the SBT record
 * offset and flags word. */
#define M5_XFORM_SBT_B 48u

#define M5_INST_FACING_CULL_DISABLE (1u << 0)
#define M5_INST_FLIP_FACING         (1u << 1)
#define M5_INST_FORCE_OPAQUE        (1u << 2)
#define M5_INST_FORCE_NO_OPAQUE     (1u << 3)

/* Traversal stack: one entry per node level of a TLAS and its BLAS. The M5
 * planner collapses three binary levels into one node, so 48 levels cover a
 * binary tree depth of over 130. Each entry is the first child slot (low 32
 * bits) and the children left to visit (bits 32..39), with bit 40 set for
 * instance records. At 384 bytes the array lives in scratch memory
 * (AGX_SCRATCH_ARRAY_THRESHOLD_B), one access per push or pop, rather than
 * in registers behind select trees. */
#define M5_STACK_ENTRIES 48u
#define M5_ENTRY_INSTANCES (1u << 8)
#define M5_NONE            0xffffffffu

/* Relative widening of a box's ray interval, covering the rounding of the
 * slab computation. */
#define M5_BOX_EPSILON (1.0f / (1 << 20))

enum m5_hit_kind {
   M5_HIT_NONE,
   M5_HIT_TRIANGLE,
   M5_HIT_AABB,
};

typedef struct {
   nir_variable *variable;
   unsigned array_length;
} rq_variable;

static rq_variable *
rq_variable_create(void *ctx, nir_shader *shader, unsigned array_length,
                   const struct glsl_type *type, const char *base,
                   const char *name)
{
   rq_variable *result = ralloc(ctx, rq_variable);
   result->array_length = array_length;

   const struct glsl_type *variable_type = type;
   if (array_length != 1)
      variable_type = glsl_array_type(type, array_length, 0);

   result->variable = nir_variable_create(shader, nir_var_shader_temp,
                                          variable_type,
                                          ralloc_asprintf(ctx, "%s%s", base, name));
   return result;
}

static nir_deref_instr *
rq_deref(nir_builder *b, nir_def *index, rq_variable *var)
{
   nir_deref_instr *deref = nir_build_deref_var(b, var->variable);
   if (var->array_length != 1)
      deref = nir_build_deref_array(b, deref, index);
   return deref;
}

static nir_def *
rq_load(nir_builder *b, nir_def *index, rq_variable *var)
{
   return nir_load_deref(b, rq_deref(b, index, var));
}

static void
rq_store(nir_builder *b, nir_def *index, rq_variable *var, nir_def *value)
{
   nir_store_deref(b, rq_deref(b, index, var), value,
                   nir_component_mask(value->num_components));
}

struct m5_hit_vars {
   rq_variable *kind;
   rq_variable *t;
   rq_variable *primitive;
   rq_variable *geometry;
   rq_variable *barycentrics;
   rq_variable *frontface;
   rq_variable *opaque;
   rq_variable *instance;
};

struct m5_rq_vars {
   rq_variable *root;
   rq_variable *flags;
   rq_variable *cull_mask;
   rq_variable *origin;
   rq_variable *tmin;
   rq_variable *direction;
   rq_variable *active;

   struct m5_hit_vars closest;
   struct m5_hit_vars candidate;

   /* Traversal position. */
   rq_variable *base;
   rq_variable *trav_origin;
   rq_variable *trav_direction;
   rq_variable *instance;
   rq_variable *instance_flags;
   rq_variable *pending;
   rq_variable *sp;
   rq_variable *blas_sp;
   rq_variable *leaf_mask;
   rq_variable *leaf_records;
   rq_variable *leaf_aabbs;
   rq_variable *stack;
};

static void
init_hit_vars(void *ctx, nir_shader *shader, unsigned n, const char *base,
              struct m5_hit_vars *hit)
{
   hit->kind = rq_variable_create(ctx, shader, n, glsl_uint_type(), base, "_kind");
   hit->t = rq_variable_create(ctx, shader, n, glsl_float_type(), base, "_t");
   hit->primitive =
      rq_variable_create(ctx, shader, n, glsl_uint_type(), base, "_primitive");
   hit->geometry =
      rq_variable_create(ctx, shader, n, glsl_uint_type(), base, "_geometry");
   hit->barycentrics = rq_variable_create(
      ctx, shader, n, glsl_vector_type(GLSL_TYPE_FLOAT, 2), base, "_barycentrics");
   hit->frontface =
      rq_variable_create(ctx, shader, n, glsl_bool_type(), base, "_frontface");
   hit->opaque = rq_variable_create(ctx, shader, n, glsl_bool_type(), base, "_opaque");
   hit->instance =
      rq_variable_create(ctx, shader, n, glsl_uint64_t_type(), base, "_instance");
}

static struct m5_rq_vars *
create_rq_vars(void *ctx, nir_shader *shader, nir_variable *query)
{
   struct m5_rq_vars *vars = rzalloc(ctx, struct m5_rq_vars);
   unsigned n = glsl_type_is_array(query->type) ? glsl_get_length(query->type) : 1;
   const char *name = query->name ? query->name : "rq";
   const struct glsl_type *vec3 = glsl_vector_type(GLSL_TYPE_FLOAT, 3);
   const struct glsl_type *u32 = glsl_uint_type();
   const struct glsl_type *u64 = glsl_uint64_t_type();

   vars->root = rq_variable_create(ctx, shader, n, u64, name, "_root");
   vars->flags = rq_variable_create(ctx, shader, n, u32, name, "_flags");
   vars->cull_mask = rq_variable_create(ctx, shader, n, u32, name, "_cull_mask");
   vars->origin = rq_variable_create(ctx, shader, n, vec3, name, "_origin");
   vars->tmin = rq_variable_create(ctx, shader, n, glsl_float_type(), name, "_tmin");
   vars->direction = rq_variable_create(ctx, shader, n, vec3, name, "_direction");
   vars->active = rq_variable_create(ctx, shader, n, glsl_bool_type(), name, "_active");

   init_hit_vars(ctx, shader, n, ralloc_asprintf(ctx, "%s_closest", name),
                 &vars->closest);
   init_hit_vars(ctx, shader, n, ralloc_asprintf(ctx, "%s_candidate", name),
                 &vars->candidate);

   vars->base = rq_variable_create(ctx, shader, n, u64, name, "_base");
   vars->trav_origin = rq_variable_create(ctx, shader, n, vec3, name, "_trav_origin");
   vars->trav_direction =
      rq_variable_create(ctx, shader, n, vec3, name, "_trav_direction");
   vars->instance = rq_variable_create(ctx, shader, n, u64, name, "_instance");
   vars->instance_flags =
      rq_variable_create(ctx, shader, n, u32, name, "_instance_flags");
   vars->pending = rq_variable_create(ctx, shader, n, u32, name, "_pending");
   vars->sp = rq_variable_create(ctx, shader, n, u32, name, "_sp");
   vars->blas_sp = rq_variable_create(ctx, shader, n, u32, name, "_blas_sp");
   vars->leaf_mask = rq_variable_create(ctx, shader, n, u32, name, "_leaf_mask");
   vars->leaf_records = rq_variable_create(ctx, shader, n, u64, name, "_leaf_records");
   vars->leaf_aabbs =
      rq_variable_create(ctx, shader, n, glsl_bool_type(), name, "_leaf_aabbs");
   vars->stack = rq_variable_create(ctx, shader, n,
                                    glsl_array_type(u64, M5_STACK_ENTRIES, 0),
                                    name, "_stack");
   return vars;
}

/* Acceleration-structure memory does not change while a shader runs. */
static nir_def *
m5_load(nir_builder *b, nir_def *addr, unsigned offset, unsigned components,
        unsigned align)
{
   return nir_load_global(b, components, 32, nir_iadd_imm(b, addr, offset),
                          .align_mul = align,
                          .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
}

/* A load from an instance record, or zero when there is none (a committed
 * intersection of kind none has no instance; reading it must not fault). */
static nir_def *
m5_load_instance(nir_builder *b, nir_def *instance, unsigned offset,
                 unsigned components)
{
   nir_def *zero = nir_imm_zero(b, components, 32);
   nir_def *value;
   nir_push_if(b, nir_ine_imm(b, instance, 0));
   {
      value = m5_load(b, instance, offset, components, 4);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, value, zero);
}

static nir_def *
m5_transform_entry(nir_builder *b, nir_def *instance)
{
   nir_def *rel = m5_load_instance(b, instance, M5_INST_TRANSFORM_B, 2);
   return nir_iadd(b, instance, nir_pack_64_2x32(b, rel));
}

/* Column c of the instance's world-to-object matrix. */
static nir_def *
m5_wto_column(nir_builder *b, nir_def *instance, unsigned c)
{
   return m5_load_instance(b, instance, M5_INST_WTO_B + 12 * c, 3);
}

static nir_def *
m5_transform(nir_builder *b, nir_def *cols[4], nir_def *v, bool translate)
{
   nir_def *r = translate ? cols[3] : nir_imm_vec3(b, 0, 0, 0);
   for (unsigned c = 0; c < 3; ++c)
      r = nir_fadd(b, r, nir_fmul(b, cols[c], nir_channel(b, v, c)));
   return r;
}

static void
m5_load_wto(nir_builder *b, nir_def *instance, nir_def *cols[4])
{
   for (unsigned c = 0; c < 4; ++c)
      cols[c] = m5_wto_column(b, instance, c);
}

/* 1/d per component, with zero components mapped to a finite value of the
 * same sign so a slab test never multiplies zero by infinity. The infinite
 * reciprocal is found by its exponent bits: float comparisons with infinity
 * do not survive optimization that assumes finite values. */
static nir_def *
m5_inv_dir(nir_builder *b, nir_def *dir)
{
   nir_def *inv = nir_frcp(b, dir);
   nir_def *big = nir_ior_imm(b, nir_iand_imm(b, dir, 0x80000000u), 0x7f7fffffu);
   nir_def *inf = nir_ieq_imm(b, nir_iand_imm(b, inv, 0x7f800000u), 0x7f800000u);
   return nir_bcsel(b, inf, big, inv);
}

struct m5_ray_flags {
   nir_def *force_opaque;
   nir_def *force_no_opaque;
   nir_def *terminate_on_first_hit;
   nir_def *cull_back;
   nir_def *cull_front;
   nir_def *cull_opaque;
   nir_def *cull_no_opaque;
   nir_def *skip_triangles;
   nir_def *skip_aabbs;
};

static struct m5_ray_flags
m5_ray_flags(nir_builder *b, nir_def *flags)
{
   return (struct m5_ray_flags){
      .force_opaque = nir_test_mask(b, flags, SpvRayFlagsOpaqueKHRMask),
      .force_no_opaque = nir_test_mask(b, flags, SpvRayFlagsNoOpaqueKHRMask),
      .terminate_on_first_hit =
         nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
      .cull_back = nir_test_mask(b, flags, SpvRayFlagsCullBackFacingTrianglesKHRMask),
      .cull_front =
         nir_test_mask(b, flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask),
      .cull_opaque = nir_test_mask(b, flags, SpvRayFlagsCullOpaqueKHRMask),
      .cull_no_opaque = nir_test_mask(b, flags, SpvRayFlagsCullNoOpaqueKHRMask),
      .skip_triangles = nir_test_mask(b, flags, SpvRayFlagsSkipTrianglesKHRMask),
      .skip_aabbs = nir_test_mask(b, flags, SpvRayFlagsSkipAABBsKHRMask),
   };
}

/* Effective opacity: ray flags, then instance flags, then the geometry. */
static nir_def *
m5_effective_opaque(nir_builder *b, const struct m5_ray_flags *rf,
                    nir_def *instance_flags, nir_def *geometry_opaque)
{
   nir_def *opaque = geometry_opaque;
   opaque = nir_bcsel(b, nir_test_mask(b, instance_flags, M5_INST_FORCE_NO_OPAQUE),
                      nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, instance_flags, M5_INST_FORCE_OPAQUE),
                      nir_imm_true(b), opaque);
   opaque = nir_bcsel(b, rf->force_no_opaque, nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, rf->force_opaque, nir_imm_true(b), opaque);
   return opaque;
}

/* Whether the ray interval [tmin, tmax] meets the box, inclusively and
 * widened by M5_BOX_EPSILON. */
static nir_def *
m5_box_hit(nir_builder *b, nir_def *lo, nir_def *hi, nir_def *origin,
           nir_def *inv_dir, nir_def *tmin, nir_def *tmax)
{
   nir_def *t0 = nir_fmul(b, nir_fsub(b, lo, origin), inv_dir);
   nir_def *t1 = nir_fmul(b, nir_fsub(b, hi, origin), inv_dir);
   nir_def *tn3 = nir_fmin(b, t0, t1);
   nir_def *tf3 = nir_fmax(b, t0, t1);
   /* An axis the ray does not move along (m5_inv_dir() gave it +-FLT_MAX)
    * admits every t when the origin is in the closed slab and none
    * otherwise. The products above would give t = 0 for an origin on a
    * face and lose a ray that runs along it. */
   nir_def *still = nir_ieq_imm(b, nir_iand_imm(b, inv_dir, 0x7fffffffu), 0x7f7fffffu);
   nir_def *in_slab = nir_iand(b, nir_fge(b, origin, lo), nir_fge(b, hi, origin));
   nir_def *big = nir_imm_vec3(b, FLT_MAX, FLT_MAX, FLT_MAX);
   nir_def *nbig = nir_fneg(b, big);
   tn3 = nir_bcsel(b, still, nir_bcsel(b, in_slab, nbig, big), tn3);
   tf3 = nir_bcsel(b, still, nir_bcsel(b, in_slab, big, nbig), tf3);
   nir_def *tn = nir_fmax(b, nir_fmax(b, nir_channel(b, tn3, 0), nir_channel(b, tn3, 1)),
                          nir_channel(b, tn3, 2));
   nir_def *tf = nir_fmin(b, nir_fmin(b, nir_channel(b, tf3, 0), nir_channel(b, tf3, 1)),
                          nir_channel(b, tf3, 2));
   tn = nir_fsub(b, tn, nir_fmul_imm(b, nir_fabs(b, tn), M5_BOX_EPSILON));
   tf = nir_fadd(b, tf, nir_fmul_imm(b, nir_fabs(b, tf), M5_BOX_EPSILON));
   return nir_iand(b, nir_fge(b, tf, tn),
                   nir_iand(b, nir_fge(b, tf, tmin), nir_fge(b, tmax, tn)));
}

static nir_def *
m5_intersect_edge(nir_builder *b, nir_def *v0_x, nir_def *v0_y, nir_def *v1_x,
                  nir_def *v1_y)
{
   /* Shared edges are antiparallel in the two triangles that share them:
    * the one whose edge points along +x (or +y when vertical) owns it. */
   nir_def *x = nir_fsub(b, v1_x, v0_x);
   nir_def *y = nir_fsub(b, v1_y, v0_y);
   return nir_ior(b, nir_flt_imm(b, x, 0.0f),
                  nir_iand(b, nir_feq_imm(b, x, 0.0f), nir_flt_imm(b, y, 0.0f)));
}

static nir_def *
m5_intersect_vertex(nir_builder *b, nir_def *v0_x, nir_def *v1_x, nir_def *v2_x)
{
   /* Of a closed fan around a shared vertex, the one triangle whose other
    * two vertices lie on both sides of the plane x = v0_x owns it. */
   nir_def *e0 = nir_fsub(b, v1_x, v0_x);
   nir_def *e1 = nir_fsub(b, v2_x, v0_x);
   return nir_iand(b, nir_fle_imm(b, e0, 0.0), nir_fgt_imm(b, e1, 0.0));
}

/* Watertight ray/triangle test (Woop, Benthin and Wald 2013, with the tie
 * rule of hk_nir_ray_tracing.c). Returns (t, det, b1, b2), where b1 and b2
 * are the barycentrics of v1 and v2; hit is set when the ray's line meets
 * the triangle with a nonzero determinant. */
static nir_def *
m5_intersect_triangle(nir_builder *b, nir_def *v[3], nir_def *origin,
                      nir_def *dir, nir_def **hit)
{
   /* No contraction: the two triangles sharing an edge must compute
    * exactly negated edge functions for the tie rule to hold. */
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;
   nir_def *abs_dir = nir_fabs(b, dir);
   nir_def *ax_ = nir_channel(b, abs_dir, 0), *ay_ = nir_channel(b, abs_dir, 1),
           *az_ = nir_channel(b, abs_dir, 2);
   nir_def *kz = nir_bcsel(
      b, nir_fge(b, ax_, ay_),
      nir_bcsel(b, nir_fge(b, ax_, az_), nir_imm_int(b, 0), nir_imm_int(b, 2)),
      nir_bcsel(b, nir_fge(b, ay_, az_), nir_imm_int(b, 1), nir_imm_int(b, 2)));
   nir_def *kx = nir_imod_imm(b, nir_iadd_imm(b, kz, 1), 3);
   nir_def *ky = nir_imod_imm(b, nir_iadd_imm(b, kx, 1), 3);
   /* Swap kx and ky to preserve the winding when the major axis is negative. */
   nir_def *neg = nir_flt_imm(b, nir_vector_extract(b, dir, kz), 0.0f);
   nir_def *kx2 = nir_bcsel(b, neg, ky, kx);
   nir_def *ky2 = nir_bcsel(b, neg, kx, ky);
   kx = kx2;
   ky = ky2;

   nir_def *sz = nir_frcp(b, nir_vector_extract(b, dir, kz));
   nir_def *sx = nir_fmul(b, nir_vector_extract(b, dir, kx), sz);
   nir_def *sy = nir_fmul(b, nir_vector_extract(b, dir, ky), sz);

   nir_def *va = nir_fsub(b, v[0], origin);
   nir_def *vb = nir_fsub(b, v[1], origin);
   nir_def *vc = nir_fsub(b, v[2], origin);

#define SHEAR(p, k, s) \
   nir_fsub(b, nir_vector_extract(b, p, k), nir_fmul(b, s, nir_vector_extract(b, p, kz)))
   nir_def *ax = SHEAR(va, kx, sx), *ay = SHEAR(va, ky, sy);
   nir_def *bx = SHEAR(vb, kx, sx), *by = SHEAR(vb, ky, sy);
   nir_def *cx = SHEAR(vc, kx, sx), *cy = SHEAR(vc, ky, sy);
#undef SHEAR

   nir_def *u = nir_fsub(b, nir_fmul(b, cx, by), nir_fmul(b, cy, bx));
   nir_def *vv = nir_fsub(b, nir_fmul(b, ax, cy), nir_fmul(b, ay, cx));
   nir_def *w = nir_fsub(b, nir_fmul(b, bx, ay), nir_fmul(b, by, ax));

   nir_def *any_neg = nir_ior(b, nir_ior(b, nir_flt_imm(b, u, 0.0f), nir_flt_imm(b, vv, 0.0f)),
                              nir_flt_imm(b, w, 0.0f));
   nir_def *any_pos = nir_ior(b, nir_ior(b, nir_fgt_imm(b, u, 0.0f), nir_fgt_imm(b, vv, 0.0f)),
                              nir_fgt_imm(b, w, 0.0f));
   nir_def *inside = nir_inot(b, nir_iand(b, any_neg, any_pos));

   /* A ray through an edge or vertex: report it for one triangle only. */
   nir_def *edge_a = nir_feq_imm(b, u, 0.0f);
   nir_def *edge_b = nir_feq_imm(b, vv, 0.0f);
   nir_def *edge_c = nir_feq_imm(b, w, 0.0f);
   nir_def *tie = inside;
   nir_push_if(b, nir_ior(b, edge_a, nir_ior(b, edge_b, edge_c)));
   {
      nir_def *own_edge =
         nir_ior(b, nir_ior(b, nir_iand(b, edge_a, m5_intersect_edge(b, bx, by, cx, cy)),
                            nir_iand(b, edge_b, m5_intersect_edge(b, cx, cy, ax, ay))),
                 nir_iand(b, edge_c, m5_intersect_edge(b, ax, ay, bx, by)));
      nir_def *vert_a = nir_iand(b, edge_b, edge_c);
      nir_def *vert_b = nir_iand(b, edge_a, edge_c);
      nir_def *vert_c = nir_iand(b, edge_a, edge_b);
      nir_def *own_vertex =
         nir_ior(b, nir_ior(b, nir_iand(b, vert_a, m5_intersect_vertex(b, ax, bx, cx)),
                            nir_iand(b, vert_b, m5_intersect_vertex(b, bx, cx, ax))),
                 nir_iand(b, vert_c, m5_intersect_vertex(b, cx, ax, bx)));
      nir_def *is_vertex = nir_ior(b, nir_ior(b, vert_a, vert_b), vert_c);
      tie = nir_iand(b, inside,
                     nir_iand(b, own_edge, nir_ior(b, nir_inot(b, is_vertex), own_vertex)));
   }
   nir_pop_if(b, NULL);
   inside = nir_if_phi(b, tie, inside);

   nir_def *det = nir_fadd(b, u, nir_fadd(b, vv, w));
   nir_def *az = nir_fmul(b, sz, nir_vector_extract(b, va, kz));
   nir_def *bz = nir_fmul(b, sz, nir_vector_extract(b, vb, kz));
   nir_def *cz = nir_fmul(b, sz, nir_vector_extract(b, vc, kz));
   nir_def *t = nir_fadd(b, nir_fadd(b, nir_fmul(b, u, az), nir_fmul(b, vv, bz)),
                         nir_fmul(b, w, cz));
   nir_def *inv_det = nir_frcp(b, det);

   *hit = nir_iand(b, inside, nir_fneu_imm(b, det, 0.0f));
   nir_def *res = nir_vec4(b, nir_fmul(b, t, inv_det), det, nir_fmul(b, vv, inv_det),
                           nir_fmul(b, w, inv_det));
   b->fp_math_ctrl = fp_math_ctrl;
   return res;
}

static void
copy_hit(nir_builder *b, nir_def *index, struct m5_hit_vars *dst,
         struct m5_hit_vars *src)
{
   rq_store(b, index, dst->kind, rq_load(b, index, src->kind));
   rq_store(b, index, dst->t, rq_load(b, index, src->t));
   rq_store(b, index, dst->primitive, rq_load(b, index, src->primitive));
   rq_store(b, index, dst->geometry, rq_load(b, index, src->geometry));
   rq_store(b, index, dst->barycentrics, rq_load(b, index, src->barycentrics));
   rq_store(b, index, dst->frontface, rq_load(b, index, src->frontface));
   rq_store(b, index, dst->opaque, rq_load(b, index, src->opaque));
   rq_store(b, index, dst->instance, rq_load(b, index, src->instance));
}

static void
terminate_on_first_hit(nir_builder *b, nir_def *index, struct m5_rq_vars *vars)
{
   nir_push_if(b, nir_test_mask(b, rq_load(b, index, vars->flags),
                                SpvRayFlagsTerminateOnFirstHitKHRMask));
   {
      rq_store(b, index, vars->active, nir_imm_false(b));
   }
   nir_pop_if(b, NULL);
}

struct m5_proceed {
   nir_def *index;
   struct m5_rq_vars *vars;
   struct m5_ray_flags rf;
   nir_variable *result;
   nir_variable *stop;
   nir_variable *inv_dir;
};

/* Leave the traversal loop at the end of this iteration. The loop body is
 * an if/else chain with no other jumps, and its one exit is the break at the
 * top: loop-carried and exit values then each have a single path. */
static void
m5_leave(nir_builder *b, struct m5_proceed *p)
{
   nir_store_var(b, p->stop, nir_imm_true(b), 0x1);
}

/* Return a candidate to the application: proceed returns true. */
static void
m5_yield(nir_builder *b, struct m5_proceed *p)
{
   nir_store_var(b, p->result, nir_imm_true(b), 0x1);
   m5_leave(b, p);
}

static nir_def *
m5_interval_upper(nir_builder *b, struct m5_proceed *p, nir_def *t)
{
   /* The initial maximum is inclusive; a tie with a committed hit keeps it. */
   nir_def *none = nir_ieq_imm(b, rq_load(b, p->index, p->vars->closest.kind),
                               M5_HIT_NONE);
   nir_def *tmax = rq_load(b, p->index, p->vars->closest.t);
   return nir_bcsel(b, none, nir_fge(b, tmax, t), nir_flt(b, t, tmax));
}

static void
m5_store_traversal_ray(nir_builder *b, struct m5_proceed *p, nir_def *origin,
                       nir_def *dir)
{
   rq_store(b, p->index, p->vars->trav_origin, origin);
   rq_store(b, p->index, p->vars->trav_direction, dir);
   nir_store_var(b, p->inv_dir, m5_inv_dir(b, dir), 0x7);
}

static void
m5_push(nir_builder *b, struct m5_proceed *p, nir_def *first, nir_def *hi)
{
   nir_def *sp = rq_load(b, p->index, p->vars->sp);
   /* A level past the stack loses its subtree but never reads or writes
    * outside the array. */
   nir_push_if(b, nir_ult_imm(b, sp, M5_STACK_ENTRIES));
   {
      nir_store_deref(b, nir_build_deref_array(b, rq_deref(b, p->index, p->vars->stack), sp),
                      nir_pack_64_2x32_split(b, first, hi), 0x1);
      rq_store(b, p->index, p->vars->sp, nir_iadd_imm(b, sp, 1));
   }
   nir_pop_if(b, NULL);
}

/* Visit the node at a slot of the current image: test its child boxes and
 * queue the children it hits. */
static void
m5_visit_node(nir_builder *b, struct m5_proceed *p, nir_def *slot)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *base = rq_load(b, p->index, vars->base);
   nir_def *node = nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, slot), M5_SLOT_B));

   nir_def *d[16];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *v = m5_load(b, node, 16 * i, 4, 16);
      for (unsigned c = 0; c < 4; ++c)
         d[4 * i + c] = nir_channel(b, v, c);
   }

   nir_def *kind = nir_iand_imm(b, d[0], 0xff);
   nir_def *exponent[3] = {
      nir_ubitfield_extract_imm(b, d[0], 8, 8),
      nir_ubitfield_extract_imm(b, d[8], 8, 8),
      nir_iand_imm(b, d[8], 0xff),
   };
   nir_def *origin_q[3];
   nir_def *step[3];
   for (unsigned a = 0; a < 3; ++a) {
      origin_q[a] = nir_ishl_imm(b, d[2 + 2 * a], 16);
      step[a] = nir_ishl_imm(b, exponent[a], 23);
   }
   nir_def *qbase = nir_vec(b, origin_q, 3);
   nir_def *qstep = nir_vec(b, step, 3);
   nir_def *first = nir_ior(b, nir_ishl_imm(b, d[10], 16), nir_iand_imm(b, d[12], 0xffff));
   nir_def *w7 = d[14];

   nir_def *inner = nir_ieq_imm(b, kind, M5_NODE_INNER);
   nir_def *inner_count = nir_iand_imm(b, w7, 0x7);
   inner_count = nir_bcsel(b, nir_ieq_imm(b, inner_count, 0), nir_imm_int(b, 8), inner_count);
   nir_def *leaf_count = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, w7, 0x3f), 0x3f),
                                   nir_imm_int(b, 8), nir_ubitfield_extract_imm(b, w7, 3, 3));
   nir_def *count = nir_bcsel(b, inner, inner_count, leaf_count);

   nir_def *origin = rq_load(b, p->index, vars->trav_origin);
   nir_def *inv_dir = nir_load_var(b, p->inv_dir);
   nir_def *tmin = rq_load(b, p->index, vars->tmin);
   nir_def *tmax = rq_load(b, p->index, vars->closest.t);

   nir_def *mask = nir_imm_int(b, 0);
   for (unsigned t = 0; t < 8; ++t) {
      nir_def *word = nir_pack_64_2x32_split(b, d[2 * t], d[2 * t + 1]);
      nir_def *q[6];
      for (unsigned i = 0; i < 6; ++i)
         q[i] = nir_u2f32(b, nir_iand_imm(b, nir_u2u32(b, nir_ushr_imm(b, word, m5_box_shift[i])),
                                         0x7f));
      nir_def *lo = nir_fadd(b, qbase, nir_fmul(b, nir_vec3(b, q[0], q[1], q[2]), qstep));
      nir_def *hi = nir_fadd(b, qbase, nir_fmul(b, nir_vec3(b, q[3], q[4], q[5]), qstep));
      nir_def *hit = nir_iand(b, nir_ult(b, nir_imm_int(b, t), count),
                     m5_box_hit(b, lo, hi, origin, inv_dir, tmin, tmax));
      mask = nir_ior(b, mask, nir_ishl_imm(b, nir_b2i32(b, hit), t));
   }

   nir_def *triangles = nir_iand(b, nir_ieq_imm(b, nir_iand_imm(b, kind, 0xf1), M5_NODE_INNER),
                                 nir_inot(b, inner));
   nir_def *aabbs = nir_ieq_imm(b, kind, M5_NODE_AABBS);
   nir_def *instances = nir_ieq_imm(b, kind, M5_NODE_INSTANCES);
   mask = nir_bcsel(b, nir_iand(b, triangles, p->rf.skip_triangles), nir_imm_int(b, 0), mask);
   mask = nir_bcsel(b, nir_iand(b, aabbs, p->rf.skip_aabbs), nir_imm_int(b, 0), mask);

   /* The kinds are exclusive: one independent branch each. */
   nir_def *any = nir_ine_imm(b, mask, 0);
   nir_push_if(b, nir_iand(b, any, nir_ior(b, inner, instances)));
   {
      m5_push(b, p, first, nir_bcsel(b, instances, nir_ior_imm(b, mask, M5_ENTRY_INSTANCES), mask));
   }
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_iand(b, any, triangles));
   {
      /* Records follow ceil(count / capacity) quantized blocks. Each record
       * may hold a pair: bit t + 8 is triangle B. */
      nir_def *capacity = nir_ubitfield_extract_imm(b, kind, M5_NODE_CAPACITY_SHIFT, 3);
      nir_def *blocks = nir_udiv(b, nir_iadd(b, count, nir_iadd_imm(b, capacity, -1)), capacity);
      rq_store(b, p->index, vars->leaf_records,
               nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, nir_iadd(b, first, blocks)),
                                              M5_SLOT_B)));
      rq_store(b, p->index, vars->leaf_aabbs, nir_imm_false(b));
      rq_store(b, p->index, vars->leaf_mask, nir_ior(b, mask, nir_ishl_imm(b, mask, 8)));
   }
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_iand(b, any, aabbs));
   {
      rq_store(b, p->index, vars->leaf_records,
               nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, first), M5_SLOT_B)));
      rq_store(b, p->index, vars->leaf_aabbs, nir_imm_true(b));
      rq_store(b, p->index, vars->leaf_mask, mask);
   }
   nir_pop_if(b, NULL);
}

/* Apply a record's rotation to barycentrics computed in stored vertex order,
 * giving them in the application's order. */
static nir_def *
m5_rotate_barycentrics(nir_builder *b, nir_def *rotation, nir_def *b1, nir_def *b2)
{
   nir_def *b0 = nir_fsub(b, nir_fsub_imm(b, 1.0f, b1), b2);
   nir_def *rot1 = nir_ieq_imm(b, rotation, 1);
   nir_def *rot2 = nir_ieq_imm(b, rotation, 2);
   nir_def *u = nir_bcsel(b, rot2, b2, nir_bcsel(b, rot1, b0, b1));
   nir_def *v = nir_bcsel(b, rot2, b0, nir_bcsel(b, rot1, b1, b2));
   return nir_vec2(b, u, v);
}

static void
m5_test_triangle(nir_builder *b, struct m5_proceed *p, nir_def *bit)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *second = nir_uge_imm(b, bit, 8);
   nir_def *record = nir_iadd(b, rq_load(b, p->index, vars->leaf_records),
                              nir_u2u64(b, nir_imul_imm(b, nir_iand_imm(b, bit, 7), M5_SLOT_B)));
   nir_def *d[16];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *v = m5_load(b, record, 16 * i, 4, 16);
      for (unsigned c = 0; c < 4; ++c)
         d[4 * i + c] = nir_channel(b, v, c);
   }
   nir_def *word_a = d[14], *word_b = d[15];

   /* A record with one triangle repeats word A: it has no triangle B. */
   nir_push_if(b, nir_inot(b, nir_iand(b, second, nir_ieq(b, word_a, word_b))));
   {
      nir_def *vtx[4];
      for (unsigned i = 0; i < 4; ++i)
         vtx[i] = nir_vec3(b, d[1 + i], d[5 + i], d[9 + i]);
      nir_def *tri[3] = {
         nir_bcsel(b, second, vtx[2], vtx[0]),
         vtx[1],
         nir_bcsel(b, second, vtx[3], vtx[2]),
      };
      nir_def *word = nir_bcsel(b, second, word_b, word_a);

      nir_def *hit;
      nir_def *res = m5_intersect_triangle(b, tri, rq_load(b, p->index, vars->trav_origin),
                                           rq_load(b, p->index, vars->trav_direction), &hit);
      nir_def *t = nir_channel(b, res, 0);
      nir_def *iflags = rq_load(b, p->index, vars->instance_flags);

      nir_def *frontface = nir_fgt_imm(b, nir_channel(b, res, 1), 0.0f);
      frontface = nir_ixor(b, frontface, nir_test_mask(b, iflags, M5_INST_FLIP_FACING));
      nir_def *facing_cull = nir_bcsel(b, frontface, p->rf.cull_front, p->rf.cull_back);
      facing_cull = nir_iand(b, facing_cull,
                             nir_inot(b, nir_test_mask(b, iflags, M5_INST_FACING_CULL_DISABLE)));

      nir_def *opaque = m5_effective_opaque(b, &p->rf, iflags,
                                            nir_test_mask(b, d[0], M5_TRI_MARKER_OPAQUE));
      nir_def *opacity_cull = nir_bcsel(b, opaque, p->rf.cull_opaque, p->rf.cull_no_opaque);

      nir_def *in_interval = nir_iand(b, nir_fge(b, t, rq_load(b, p->index, vars->tmin)),
                                      m5_interval_upper(b, p, t));
      nir_def *accept = nir_iand(b, nir_iand(b, hit, in_interval),
                                 nir_inot(b, nir_ior(b, facing_cull, opacity_cull)));

      nir_push_if(b, accept);
      {
         struct m5_hit_vars *c = &vars->candidate;
         rq_store(b, p->index, c->kind, nir_imm_int(b, M5_HIT_TRIANGLE));
         rq_store(b, p->index, c->t, t);
         rq_store(b, p->index, c->primitive, nir_iand_imm(b, word, M5_PRIM_INDEX_MASK));
         rq_store(b, p->index, c->geometry, nir_iand_imm(b, d[13], M5_TRI_GEOMETRY_MASK));
         rq_store(b, p->index, c->barycentrics,
                  m5_rotate_barycentrics(b, nir_ushr_imm(b, word, M5_PRIM_ROTATION_SHIFT),
                                         nir_channel(b, res, 2), nir_channel(b, res, 3)));
         rq_store(b, p->index, c->frontface, frontface);
         rq_store(b, p->index, c->opaque, opaque);
         rq_store(b, p->index, c->instance, rq_load(b, p->index, vars->instance));

         nir_push_if(b, opaque);
         {
            /* Opaque triangles commit without the application. */
            copy_hit(b, p->index, &vars->closest, c);
            nir_push_if(b, p->rf.terminate_on_first_hit);
            {
               rq_store(b, p->index, vars->active, nir_imm_false(b));
               m5_leave(b, p);
            }
            nir_pop_if(b, NULL);
         }
         nir_push_else(b, NULL);
         {
            m5_yield(b, p);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static void
m5_test_aabb(nir_builder *b, struct m5_proceed *p, nir_def *bit)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *record = nir_iadd(b, rq_load(b, p->index, vars->leaf_records),
                              nir_u2u64(b, nir_imul_imm(b, bit, M5_AABB_RECORD_B)));
   nir_def *d[12];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *v = m5_load(b, record, 16 * i, 4, 16);
      for (unsigned c = 0; c < 4; ++c)
         d[4 * i + c] = nir_channel(b, v, c);
   }
   nir_def *lo = nir_vec3(b, d[1], d[2], d[3]);
   nir_def *hi = nir_vec3(b, d[4], d[5], d[6]);
   nir_def *geometry = d[7];

   nir_def *iflags = rq_load(b, p->index, vars->instance_flags);
   nir_def *opaque = m5_effective_opaque(b, &p->rf, iflags,
                                         nir_test_mask(b, geometry, M5_AABB_OPAQUE));
   nir_def *opacity_cull = nir_bcsel(b, opaque, p->rf.cull_opaque, p->rf.cull_no_opaque);
   nir_def *hit = m5_box_hit(b, lo, hi, rq_load(b, p->index, vars->trav_origin),
                             nir_load_var(b, p->inv_dir), rq_load(b, p->index, vars->tmin),
                             rq_load(b, p->index, vars->closest.t));

   nir_push_if(b, nir_iand(b, hit, nir_inot(b, opacity_cull)));
   {
      struct m5_hit_vars *c = &vars->candidate;
      rq_store(b, p->index, c->kind, nir_imm_int(b, M5_HIT_AABB));
      rq_store(b, p->index, c->primitive, nir_iand_imm(b, d[8], M5_PRIM_INDEX_MASK));
      rq_store(b, p->index, c->geometry, nir_iand_imm(b, geometry, M5_AABB_GEOMETRY_MASK));
      rq_store(b, p->index, c->opaque, opaque);
      rq_store(b, p->index, c->frontface, nir_imm_false(b));
      rq_store(b, p->index, c->instance, rq_load(b, p->index, vars->instance));
      m5_yield(b, p);
   }
   nir_pop_if(b, NULL);
}

/* Enter the BLAS of the instance record at a slot of the TLAS. */
static void
m5_enter_instance(nir_builder *b, struct m5_proceed *p, nir_def *slot)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *record = nir_iadd(b, rq_load(b, p->index, vars->base),
                              nir_imul_imm(b, nir_u2u64(b, slot), M5_SLOT_B));
   nir_def *head = m5_load(b, record, 0, 4, 16);
   nir_def *iflags = nir_channel(b, head, M5_INST_FLAGS_B / 4);
   nir_def *imask = nir_channel(b, head, M5_INST_MASK_B / 4);

   nir_push_if(b, nir_ine_imm(b, nir_iand(b, imask, rq_load(b, p->index, vars->cull_mask)), 0));
   {
      nir_def *blas = nir_pack_64_2x32(b, m5_load(b, record, M5_INST_BLAS_B, 2, 8));
      nir_def *not_ready = nir_imm_int(b, 0);
      nir_def *ready;
      nir_push_if(b, nir_ine_imm(b, blas, 0));
      {
         ready = m5_load(b, blas, M5_AS_READY_B, 1, 4);
      }
      nir_pop_if(b, NULL);
      ready = nir_if_phi(b, ready, not_ready);

      nir_push_if(b, nir_ine_imm(b, ready, 0));
      {
         nir_def *cols[4];
         for (unsigned c = 0; c < 4; ++c)
            cols[c] = m5_load(b, record, M5_INST_WTO_B + 12 * c, 3, 4);
         rq_store(b, p->index, vars->instance, record);
         rq_store(b, p->index, vars->instance_flags, iflags);
         rq_store(b, p->index, vars->blas_sp, rq_load(b, p->index, vars->sp));
         rq_store(b, p->index, vars->base, blas);
         m5_store_traversal_ray(b, p,
                                m5_transform(b, cols, rq_load(b, p->index, vars->origin), true),
                                m5_transform(b, cols, rq_load(b, p->index, vars->direction), false));
         rq_store(b, p->index, vars->pending, nir_imm_int(b, M5_ROOT_SLOT));
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
lower_rq_proceed(nir_builder *b, nir_def *index, struct m5_rq_vars *vars)
{
   struct m5_proceed p = {
      .index = index,
      .vars = vars,
      .result = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_proceed"),
      .stop = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_stop"),
      .inv_dir = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, 3),
                                           "rq_inv_dir"),
   };
   nir_store_var(b, p.result, nir_imm_false(b), 0x1);
   nir_store_var(b, p.stop, nir_imm_false(b), 0x1);

   nir_push_if(b, rq_load(b, index, vars->active));
   {
      p.rf = m5_ray_flags(b, rq_load(b, index, vars->flags));
      nir_store_var(b, p.inv_dir, m5_inv_dir(b, rq_load(b, index, vars->trav_direction)), 0x7);

      nir_loop *loop = nir_push_loop(b);
      {
         nir_break_if(b, nir_load_var(b, p.stop));

         /* One step per iteration, as an if/else chain: the records of the
          * current leaf, else a node to visit (a root), else the stack. */
         nir_def *leaf_mask = rq_load(b, index, vars->leaf_mask);
         nir_def *pending = rq_load(b, index, vars->pending);
         nir_push_if(b, nir_ine_imm(b, leaf_mask, 0));
         {
            nir_def *bit = nir_find_lsb(b, leaf_mask);
            rq_store(b, index, vars->leaf_mask,
                     nir_iand(b, leaf_mask, nir_iadd_imm(b, leaf_mask, -1)));
            nir_push_if(b, rq_load(b, index, vars->leaf_aabbs));
            {
               m5_test_aabb(b, &p, bit);
            }
            nir_push_else(b, NULL);
            {
               m5_test_triangle(b, &p, bit);
            }
            nir_pop_if(b, NULL);
         }
         nir_push_else(b, NULL);
         nir_push_if(b, nir_ine_imm(b, pending, M5_NONE));
         {
            rq_store(b, index, vars->pending, nir_imm_int(b, M5_NONE));
            m5_visit_node(b, &p, pending);
         }
         nir_push_else(b, NULL);
         {
            /* Back in the TLAS once its BLAS levels are done. */
            nir_def *sp = rq_load(b, index, vars->sp);
            nir_push_if(b, nir_ieq(b, sp, rq_load(b, index, vars->blas_sp)));
            {
               rq_store(b, index, vars->blas_sp, nir_imm_int(b, M5_NONE));
               rq_store(b, index, vars->base, rq_load(b, index, vars->root));
               rq_store(b, index, vars->instance, nir_imm_int64(b, 0));
               rq_store(b, index, vars->instance_flags, nir_imm_int(b, 0));
               m5_store_traversal_ray(b, &p, rq_load(b, index, vars->origin),
                                      rq_load(b, index, vars->direction));
            }
            nir_pop_if(b, NULL);

            nir_push_if(b, nir_ieq_imm(b, sp, 0));
            {
               rq_store(b, index, vars->active, nir_imm_false(b));
               m5_leave(b, &p);
            }
            nir_push_else(b, NULL);
            {
               nir_def *top = nir_iadd_imm(b, sp, -1);
               nir_def *entry = nir_load_deref(
                  b, nir_build_deref_array(b, rq_deref(b, index, vars->stack), top));
               nir_def *first = nir_unpack_64_2x32_split_x(b, entry);
               nir_def *hi = nir_unpack_64_2x32_split_y(b, entry);
               nir_def *mask = nir_iand_imm(b, hi, 0xff);
               nir_def *bit = nir_find_lsb(b, mask);
               nir_def *rest = nir_iand(b, mask, nir_iadd_imm(b, mask, -1));
               nir_push_if(b, nir_ieq_imm(b, rest, 0));
               {
                  rq_store(b, index, vars->sp, top);
               }
               nir_push_else(b, NULL);
               {
                  nir_store_deref(
                     b, nir_build_deref_array(b, rq_deref(b, index, vars->stack), top),
                     nir_pack_64_2x32_split(b, first,
                                            nir_ior(b, nir_iand_imm(b, hi, ~0xffu), rest)),
                     0x1);
               }
               nir_pop_if(b, NULL);

               nir_push_if(b, nir_test_mask(b, hi, M5_ENTRY_INSTANCES));
               {
                  m5_enter_instance(
                     b, &p, nir_iadd(b, first, nir_imul_imm(b, bit, M5_INST_RECORD_SLOTS)));
               }
               nir_push_else(b, NULL);
               {
                  rq_store(b, index, vars->pending, nir_iadd(b, first, bit));
               }
               nir_pop_if(b, NULL);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, loop);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, p.result);
}

static void
lower_rq_initialize(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
                    struct m5_rq_vars *vars)
{
   /* A descriptor holds the image address already; an address converted
    * from an integer is the structure's device address. */
   nir_def *as = nir_iand_imm(b, nir_iadd_imm(b, instr->src[1].ssa, 1023), ~UINT64_C(1023));
   rq_store(b, index, vars->root, as);
   rq_store(b, index, vars->flags, instr->src[2].ssa);
   rq_store(b, index, vars->cull_mask, nir_iand_imm(b, instr->src[3].ssa, 0xff));
   rq_store(b, index, vars->origin, instr->src[4].ssa);
   rq_store(b, index, vars->tmin, instr->src[5].ssa);
   rq_store(b, index, vars->direction, instr->src[6].ssa);

   rq_store(b, index, vars->closest.kind, nir_imm_int(b, M5_HIT_NONE));
   rq_store(b, index, vars->closest.t, instr->src[7].ssa);
   rq_store(b, index, vars->closest.instance, nir_imm_int64(b, 0));
   rq_store(b, index, vars->candidate.kind, nir_imm_int(b, M5_HIT_NONE));
   rq_store(b, index, vars->candidate.instance, nir_imm_int64(b, 0));

   rq_store(b, index, vars->base, as);
   rq_store(b, index, vars->trav_origin, instr->src[4].ssa);
   rq_store(b, index, vars->trav_direction, instr->src[6].ssa);
   rq_store(b, index, vars->instance, nir_imm_int64(b, 0));
   rq_store(b, index, vars->instance_flags, nir_imm_int(b, 0));
   rq_store(b, index, vars->pending, nir_imm_int(b, M5_ROOT_SLOT));
   rq_store(b, index, vars->sp, nir_imm_int(b, 0));
   rq_store(b, index, vars->blas_sp, nir_imm_int(b, M5_NONE));
   rq_store(b, index, vars->leaf_mask, nir_imm_int(b, 0));

   /* An empty structure has a zero readiness word: it reports no hit. */
   nir_def *not_ready = nir_imm_int(b, 0);
   nir_def *ready;
   nir_push_if(b, nir_ine_imm(b, as, 0));
   {
      ready = m5_load(b, as, M5_AS_READY_B, 1, 4);
   }
   nir_pop_if(b, NULL);
   ready = nir_if_phi(b, ready, not_ready);
   rq_store(b, index, vars->active, nir_ine_imm(b, ready, 0));
}

static void
lower_rq_confirm_intersection(nir_builder *b, nir_def *index, struct m5_rq_vars *vars)
{
   copy_hit(b, index, &vars->closest, &vars->candidate);
   terminate_on_first_hit(b, index, vars);
}

static void
lower_rq_generate_intersection(nir_builder *b, nir_def *index,
                               nir_intrinsic_instr *instr, struct m5_rq_vars *vars)
{
   nir_def *t = instr->src[1].ssa;
   nir_push_if(b, nir_iand(b, nir_fge(b, t, rq_load(b, index, vars->tmin)),
                           nir_fge(b, rq_load(b, index, vars->closest.t), t)));
   {
      copy_hit(b, index, &vars->closest, &vars->candidate);
      rq_store(b, index, vars->closest.t, t);
      terminate_on_first_hit(b, index, vars);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
lower_rq_load(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
              struct m5_rq_vars *vars)
{
   bool committed = nir_intrinsic_committed(instr);
   struct m5_hit_vars *hit = committed ? &vars->closest : &vars->candidate;
   unsigned column = nir_intrinsic_column(instr);

   switch (nir_intrinsic_ray_query_value(instr)) {
   case nir_ray_query_value_flags:
      return rq_load(b, index, vars->flags);
   case nir_ray_query_value_tmin:
      return rq_load(b, index, vars->tmin);
   case nir_ray_query_value_world_ray_origin:
      return rq_load(b, index, vars->origin);
   case nir_ray_query_value_world_ray_direction:
      return rq_load(b, index, vars->direction);
   case nir_ray_query_value_intersection_type: {
      nir_def *kind = rq_load(b, index, hit->kind);
      /* Candidates are triangle (0) or AABB (1); committed hits none (0),
       * triangle (1) or generated (2). */
      return committed ? kind : nir_iadd_imm(b, kind, -1);
   }
   case nir_ray_query_value_intersection_t:
      return rq_load(b, index, hit->t);
   case nir_ray_query_value_intersection_primitive_index:
      return rq_load(b, index, hit->primitive);
   case nir_ray_query_value_intersection_geometry_index:
      return rq_load(b, index, hit->geometry);
   case nir_ray_query_value_intersection_barycentrics:
      return rq_load(b, index, hit->barycentrics);
   case nir_ray_query_value_intersection_front_face:
      return rq_load(b, index, hit->frontface);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return nir_iand(b, rq_load(b, index, vars->candidate.opaque),
                      nir_ieq_imm(b, rq_load(b, index, vars->candidate.kind), M5_HIT_AABB));
   case nir_ray_query_value_intersection_instance_address:
      return rq_load(b, index, hit->instance);
   case nir_ray_query_value_intersection_instance_custom_index:
      return nir_iand_imm(b, m5_load_instance(b, rq_load(b, index, hit->instance),
                                              M5_INST_CUSTOM_B, 1),
                          0xffffff);
   case nir_ray_query_value_intersection_instance_id:
      return m5_load_instance(b, rq_load(b, index, hit->instance), M5_INST_INDEX_B, 1);
   case nir_ray_query_value_intersection_instance_sbt_index: {
      nir_def *instance = rq_load(b, index, hit->instance);
      nir_def *entry = m5_transform_entry(b, instance);
      return nir_iand_imm(b, m5_load_instance(b, entry, M5_XFORM_SBT_B, 1), 0xffffff);
   }
   case nir_ray_query_value_intersection_object_ray_origin: {
      nir_def *cols[4];
      m5_load_wto(b, rq_load(b, index, hit->instance), cols);
      return m5_transform(b, cols, rq_load(b, index, vars->origin), true);
   }
   case nir_ray_query_value_intersection_object_ray_direction: {
      nir_def *cols[4];
      m5_load_wto(b, rq_load(b, index, hit->instance), cols);
      return m5_transform(b, cols, rq_load(b, index, vars->direction), false);
   }
   case nir_ray_query_value_intersection_world_to_object:
      return m5_wto_column(b, rq_load(b, index, hit->instance), column);
   case nir_ray_query_value_intersection_object_to_world: {
      nir_def *instance = rq_load(b, index, hit->instance);
      nir_def *entry = m5_transform_entry(b, instance);
      return m5_load_instance(b, nir_bcsel(b, nir_ine_imm(b, instance, 0), entry,
                                           nir_imm_int64(b, 0)),
                              12 * column, 3);
   }
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      /* VK_KHR_ray_tracing_position_fetch is not exposed. */
      return nir_imm_zero(b, 3, 32);
   default:
      UNREACHABLE("Invalid nir_ray_query_value");
   }
}

static void
add_query(nir_shader *shader, nir_variable *var, struct hash_table *ht)
{
   _mesa_hash_table_insert(ht, var, create_rq_vars(ht, shader, var));
}

bool
hk_nir_lower_m5_ray_queries(nir_shader *shader)
{
   bool progress = false;
   struct hash_table *ht = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query) {
         add_query(shader, var, ht);
         progress = true;
      }
   }

   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);

      nir_foreach_variable_in_list(var, &impl->locals) {
         if (var->data.ray_query) {
            add_query(shader, var, ht);
            progress = true;
         }
      }

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;

            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            nir_def *index = NULL;
            if (deref->deref_type == nir_deref_type_array) {
               index = deref->arr.index.ssa;
               deref = nir_deref_instr_parent(deref);
            }
            assert(deref->deref_type == nir_deref_type_var);
            struct hash_entry *entry = _mesa_hash_table_search(ht, deref->var);
            assert(entry);
            struct m5_rq_vars *vars = entry->data;

            b.cursor = nir_before_instr(instr);
            nir_def *def = NULL;
            switch (intr->intrinsic) {
            case nir_intrinsic_rq_initialize:
               lower_rq_initialize(&b, index, intr, vars);
               break;
            case nir_intrinsic_rq_proceed:
               def = lower_rq_proceed(&b, index, vars);
               break;
            case nir_intrinsic_rq_terminate:
               rq_store(&b, index, vars->active, nir_imm_false(&b));
               break;
            case nir_intrinsic_rq_confirm_intersection:
               lower_rq_confirm_intersection(&b, index, vars);
               break;
            case nir_intrinsic_rq_generate_intersection:
               lower_rq_generate_intersection(&b, index, intr, vars);
               break;
            case nir_intrinsic_rq_load:
               def = lower_rq_load(&b, index, intr, vars);
               break;
            default:
               UNREACHABLE("Unsupported ray query intrinsic");
            }

            if (def)
               nir_def_rewrite_uses(&intr->def, def);
            nir_instr_remove(instr);
            progress = true;
         }
      }

      nir_progress(true, impl, nir_metadata_none);
   }

   ralloc_free(ht);

   if (progress) {
      NIR_PASS(_, shader, nir_lower_global_vars_to_local);
      NIR_PASS(_, shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, shader, nir_opt_constant_folding);
      NIR_PASS(_, shader, nir_opt_cse);
      NIR_PASS(_, shader, nir_opt_dce);
      /* The query variables themselves are now unused. */
      NIR_PASS(_, shader, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, NULL);
   }

   return progress;
}
