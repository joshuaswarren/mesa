/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The 64-byte ray packet the M5 intersector reads for one invocation, built
 * from a ray query's parameters (hk_nir_m5_rt_packet.c).
 *
 * Words, relative to the packet start:
 *   0..3   origin x, direction x, origin y, direction y
 *   4..7   origin z, direction z, ray maximum, control word
 *   8..11  watertight setup word, configuration word, tmin, zero
 *   12..15 zero
 *
 * Control word:
 *   0..1   forced opacity: 1 forces opaque, 0 lets the geometry decide
 *   2..3   shear axis kx, 4..5 shear axis ky
 *   8..9   triangle facing cull: back 1, front 2
 *   10     the intersector commits opaque triangles itself
 *   11     accept the first committed hit and stop
 *   14     per-geometry opacity (set when forced opacity is zero)
 *   18..25 cull mask
 * Setup word: 16..17 major axis kz, 18..31 a conservative error bound, the
 * upper bits (17..30) of a nonnegative binary32 rounded up.
 */
#pragma once

#include "nir_builder.h"

#define HK_M5_RT_PACKET_B     64u
#define HK_M5_RT_PACKET_WORDS 16u

#define HK_M5_RT_CTRL_FORCE_OPAQUE   (1u << 0)
#define HK_M5_RT_CTRL_FORCE_CALLBACK (2u << 0)
#define HK_M5_RT_CTRL_KX_SHIFT       2u
#define HK_M5_RT_CTRL_KY_SHIFT       4u
#define HK_M5_RT_CTRL_CULL_SHIFT     8u
#define HK_M5_RT_CTRL_COMMIT_OPAQUE  (1u << 10)
#define HK_M5_RT_CTRL_FIRST_HIT      (1u << 11)
#define HK_M5_RT_CTRL_GEOMETRY_OPAQUE (1u << 14)
#define HK_M5_RT_CTRL_MASK_SHIFT     18u

#define HK_M5_RT_SETUP_KZ_SHIFT    16u
#define HK_M5_RT_SETUP_BOUND_SHIFT 18u

struct hk_m5_rt_ray {
   nir_def *origin;    /* vec3 */
   nir_def *direction; /* vec3 */
   nir_def *tmin;
   nir_def *tmax;
   nir_def *flags;     /* SpvRayFlags */
   nir_def *cull_mask;
   nir_def *root_min;  /* vec3, the acceleration structure's root bounds */
   nir_def *root_max;
};

/* The ray maximum the intersector is given: a zero or positive subnormal
 * maximum admits no candidate on the hardware, so it becomes the smallest
 * normal binary32. Other values pass unchanged. */
nir_def *hk_m5_rt_admit_tmax(nir_builder *b, nir_def *tmax);

/* The control word for a ray. The caller has checked that the flags only
 * ask for what the word can express (hk_m5_rt_flags_supported). */
nir_def *hk_m5_rt_control(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                          nir_def *direction);

/* Control word routing every leaf to our Stage-B callbacks, which evaluate
 * all Vulkan ray flags themselves while hardware applies cull_mask. */
nir_def *hk_m5_rt_callback_control(nir_builder *b, nir_def *cull_mask,
                                   nir_def *direction);

/* Whether the control word can express these ray flags. */
nir_def *hk_m5_rt_flags_supported(nir_builder *b, nir_def *flags);

/* The watertight setup word: major axis and error bound. */
nir_def *hk_m5_rt_setup(nir_builder *b, const struct hk_m5_rt_ray *ray);

/* Encode a nonnegative binary32 bound into the setup word's 14-bit field,
 * rounding up. */
nir_def *hk_m5_rt_encode_bound(nir_builder *b, nir_def *bound);

/* All sixteen words. */
void hk_m5_rt_packet(nir_builder *b, const struct hk_m5_rt_ray *ray,
                     nir_def *words[HK_M5_RT_PACKET_WORDS]);
