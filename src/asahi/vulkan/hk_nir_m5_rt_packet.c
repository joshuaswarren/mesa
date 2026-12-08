/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_m5_rt_packet.h"

#include <float.h>

/* Relative size of the setup word's error bound: the bound is this fraction
 * of the largest distance, along any axis, from the ray origin to the root
 * box. Eight ulps of binary32 at that distance, then one more ulp outward. */
#define HK_M5_RT_BOUND_SCALE (1.0f / (1 << 20))

nir_def *
hk_m5_rt_admit_tmax(nir_builder *b, nir_def *tmax)
{
   /* Unsigned view: positive zero and positive subnormals are below FLT_MIN
    * (0x00800000); negatives and -0 have bit 31 set, so they are above it. */
   nir_def *small = nir_ult_imm(b, tmax, 0x00800000);
   return nir_bcsel(b, small, nir_imm_float(b, FLT_MIN), tmax);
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
hk_m5_rt_callback_control(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                          nir_def *direction)
{
   nir_def *kx, *ky, *kz;
   shear_axes(b, direction, &kx, &ky, &kz);

   /* Vulkan CullBackFacingTriangles (bit 4) and CullFrontFacingTriangles
    * (bit 5) map directly to hardware facing cull bits 8..9 (1 = back,
    * 2 = front). Leave hardware cull off if both bits are set (3). */
   nir_def *cull = nir_ubitfield_extract_imm(b, flags, 4, 2);
   cull = nir_bcsel(b, nir_ieq_imm(b, cull, 3), nir_imm_int(b, 0), cull);

   nir_def *w = nir_imm_int(b, HK_M5_RT_CTRL_FORCE_CALLBACK |
                               HK_M5_RT_CTRL_COMMIT_OPAQUE);
   w = nir_ior(b, w, nir_ishl_imm(b, kx, HK_M5_RT_CTRL_KX_SHIFT));
   w = nir_ior(b, w, nir_ishl_imm(b, ky, HK_M5_RT_CTRL_KY_SHIFT));
   w = nir_ior(b, w, nir_ishl_imm(b, cull, HK_M5_RT_CTRL_CULL_SHIFT));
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
