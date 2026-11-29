/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_m5_rt_packet.h"

#include <float.h>

#include "compiler/spirv/spirv.h"

/* Relative size of the setup word's error bound: the bound is this fraction
 * of the largest distance, along any axis, from the ray origin to the root
 * box. Eight ulps of binary32 at that distance, then one more ulp outward. */
#define HK_M5_RT_BOUND_SCALE (1.0f / (1 << 20))

/* Flags the control word cannot express. A ray with any of them takes the
 * software traversal. */
#define HK_M5_RT_UNSUPPORTED_FLAGS                                             \
   (SpvRayFlagsNoOpaqueKHRMask | SpvRayFlagsCullOpaqueKHRMask |                \
    SpvRayFlagsCullNoOpaqueKHRMask | SpvRayFlagsSkipTrianglesKHRMask |         \
    SpvRayFlagsSkipAABBsKHRMask)

nir_def *
hk_m5_rt_admit_tmax(nir_builder *b, nir_def *tmax)
{
   nir_def *bits = tmax;
   /* Zero, or positive with a zero exponent: zero or subnormal. */
   nir_def *small = nir_ult_imm(b, bits, 0x00800000);
   return nir_bcsel(b, small, nir_imm_float(b, FLT_MIN), tmax);
}

nir_def *
hk_m5_rt_flags_supported(nir_builder *b, nir_def *flags)
{
   return nir_ieq_imm(b, nir_iand_imm(b, flags, HK_M5_RT_UNSUPPORTED_FLAGS), 0);
}

/* The major axis of the direction, and the two shear axes after it,
 * swapped when the major component is negative (watertight test). */
static void
shear_axes(nir_builder *b, nir_def *direction, nir_def **kx, nir_def **ky,
           nir_def **kz)
{
   nir_def *ax = nir_fabs(b, nir_channel(b, direction, 0));
   nir_def *ay = nir_fabs(b, nir_channel(b, direction, 1));
   nir_def *az = nir_fabs(b, nir_channel(b, direction, 2));
   nir_def *z_major = nir_iand(b, nir_fge(b, az, ax), nir_fge(b, az, ay));
   nir_def *y_major = nir_fge(b, ay, ax);
   *kz = nir_bcsel(b, z_major, nir_imm_int(b, 2),
                   nir_bcsel(b, y_major, nir_imm_int(b, 1), nir_imm_int(b, 0)));
   nir_def *x = nir_bcsel(b, nir_ieq_imm(b, *kz, 2), nir_imm_int(b, 0),
                          nir_iadd_imm(b, *kz, 1));
   nir_def *y = nir_bcsel(b, nir_ieq_imm(b, x, 2), nir_imm_int(b, 0),
                          nir_iadd_imm(b, x, 1));
   nir_def *dkz = nir_bcsel(b, z_major, nir_channel(b, direction, 2),
                            nir_bcsel(b, y_major, nir_channel(b, direction, 1),
                                      nir_channel(b, direction, 0)));
   nir_def *negative = nir_flt_imm(b, dkz, 0.0);
   *kx = nir_bcsel(b, negative, y, x);
   *ky = nir_bcsel(b, negative, x, y);
}

nir_def *
hk_m5_rt_control(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                 nir_def *direction)
{
   nir_def *kx, *ky, *kz;
   shear_axes(b, direction, &kx, &ky, &kz);

   nir_def *forced =
      nir_ine_imm(b, nir_iand_imm(b, flags, SpvRayFlagsOpaqueKHRMask), 0);
   nir_def *opacity = nir_bcsel(b, forced, nir_imm_int(b, HK_M5_RT_CTRL_FORCE_OPAQUE),
                                nir_imm_int(b, HK_M5_RT_CTRL_GEOMETRY_OPAQUE));
   /* The Vulkan facing-cull flags (bits 4 and 5) in the hardware's order. */
   nir_def *cull = nir_ishl_imm(
      b, nir_ubfe_imm(b, flags, 4, 2), HK_M5_RT_CTRL_CULL_SHIFT);
   /* The intersector commits opaque triangles itself unless the ray asks to
    * see or skip them; under TerminateOnFirstHit it also stops there. */
   nir_def *first_hit = nir_bcsel(
      b, nir_ine_imm(b, nir_iand_imm(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask), 0),
      nir_imm_int(b, HK_M5_RT_CTRL_FIRST_HIT), nir_imm_int(b, 0));

   nir_def *w = nir_ior(b, opacity, cull);
   w = nir_ior(b, w, nir_ishl_imm(b, kx, HK_M5_RT_CTRL_KX_SHIFT));
   w = nir_ior(b, w, nir_ishl_imm(b, ky, HK_M5_RT_CTRL_KY_SHIFT));
   w = nir_ior_imm(b, w, HK_M5_RT_CTRL_COMMIT_OPAQUE);
   w = nir_ior(b, w, first_hit);
   w = nir_ior(b, w, nir_ishl_imm(b, nir_iand_imm(b, cull_mask, 0xff),
                                  HK_M5_RT_CTRL_MASK_SHIFT));
   return w;
}

nir_def *
hk_m5_rt_callback_control(nir_builder *b, nir_def *cull_mask,
                          nir_def *direction)
{
   nir_def *kx, *ky, *kz;
   shear_axes(b, direction, &kx, &ky, &kz);

   nir_def *w = nir_imm_int(b, HK_M5_RT_CTRL_FORCE_CALLBACK |
                               HK_M5_RT_CTRL_COMMIT_OPAQUE);
   w = nir_ior(b, w, nir_ishl_imm(b, kx, HK_M5_RT_CTRL_KX_SHIFT));
   w = nir_ior(b, w, nir_ishl_imm(b, ky, HK_M5_RT_CTRL_KY_SHIFT));
   w = nir_ior(b, w, nir_ishl_imm(b, nir_iand_imm(b, cull_mask, 0xff),
                                  HK_M5_RT_CTRL_MASK_SHIFT));
   return w;
}

nir_def *
hk_m5_rt_encode_bound(nir_builder *b, nir_def *bound)
{
   /* Round the float's bits 17..30 up; a bound past the field saturates. */
   nir_def *bits = nir_iand_imm(b, bound, 0x7fffffff);
   nir_def *field = nir_ushr_imm(b, nir_iadd_imm(b, bits, 0x1ffff), 17);
   return nir_umin(b, field, nir_imm_int(b, 0x3fff));
}

nir_def *
hk_m5_rt_setup(nir_builder *b, const struct hk_m5_rt_ray *ray)
{
   nir_def *kx, *ky, *kz;
   shear_axes(b, ray->direction, &kx, &ky, &kz);

   nir_def *lo = nir_fabs(b, nir_fsub(b, ray->root_min, ray->origin));
   nir_def *hi = nir_fabs(b, nir_fsub(b, ray->root_max, ray->origin));
   nir_def *d = nir_fmax(b, lo, hi);
   d = nir_fmax(b, nir_channel(b, d, 0),
                nir_fmax(b, nir_channel(b, d, 1), nir_channel(b, d, 2)));
   /* An empty structure's NaN bounds give no distance. */
   d = nir_bcsel(b, nir_feq(b, d, d), d, nir_imm_float(b, 0.0));
   nir_def *bound = nir_fmul_imm(b, d, HK_M5_RT_BOUND_SCALE);
   /* One ulp outward. */
   bound = nir_iadd_imm(b, bound, 1);

   return nir_ior(b, nir_ishl_imm(b, kz, HK_M5_RT_SETUP_KZ_SHIFT),
                  nir_ishl_imm(b, hk_m5_rt_encode_bound(b, bound),
                               HK_M5_RT_SETUP_BOUND_SHIFT));
}

void
hk_m5_rt_packet(nir_builder *b, const struct hk_m5_rt_ray *ray,
                nir_def *w[HK_M5_RT_PACKET_WORDS])
{
   w[0] = nir_channel(b, ray->origin, 0);
   w[1] = nir_channel(b, ray->direction, 0);
   w[2] = nir_channel(b, ray->origin, 1);
   w[3] = nir_channel(b, ray->direction, 1);
   w[4] = nir_channel(b, ray->origin, 2);
   w[5] = nir_channel(b, ray->direction, 2);
   w[6] = hk_m5_rt_admit_tmax(b, ray->tmax);
   w[7] = hk_m5_rt_control(b, ray->flags, ray->cull_mask, ray->direction);
   w[8] = hk_m5_rt_setup(b, ray);
   /* The configuration word's meaning is not established (probe P7); zero
    * is the only value our probes use. */
   w[9] = nir_imm_int(b, 0);
   w[10] = ray->tmin;
   for (unsigned i = 11; i < HK_M5_RT_PACKET_WORDS; ++i)
      w[i] = nir_imm_int(b, 0);
}
