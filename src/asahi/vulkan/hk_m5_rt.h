/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Device-lifetime state of the M5 hardware intersector back end of ray
 * queries: the SCS layout every traversal dispatch declares, and the
 * intersection-function table with the programs the intersector calls. All
 * of it is created once per device and only read by the GPU afterwards.
 */
#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#include "vulkan/vulkan_core.h"
#include "compiler/nir/nir.h"

struct hk_device;
struct agx_device;
struct agx_bo;
struct drm_asahi_cmd_compute_with_prior;

/* Table geometry (drm_asahi_cmd_compute_with_prior): 128-byte blocks of
 * eight 16-byte entries in a 16 KiB-aligned pool. Blocks 1..127 cover
 * 1016 slots, which includes both the triangle slot (50) and the AABB
 * slot (560). */
#define HK_M5_RT_POOL_B      0x4000u
#define HK_M5_RT_BLOCK_B     128u
#define HK_M5_RT_ENTRY_B     16u
#define HK_M5_RT_FIRST_BLOCK 1u
#define HK_M5_RT_BLOCKS      127u
#define HK_M5_RT_SLOTS       (HK_M5_RT_BLOCKS * (HK_M5_RT_BLOCK_B / HK_M5_RT_ENTRY_B))

/* Intersector dispatch configuration word passed to intersect_ray_agx. */
#define HK_M5_RT_INTERSECT_CONFIG 0x00216000u

/* Intersection-function table slot ranges dispatched by the M5 intersector:
 *   0..63    triangle leaf callbacks (including HK_M5_RT_TRI_SLOT = 50)
 *   448..449 non-leaf callbacks
 *   512..575 procedural / AABB leaf callbacks (including HK_M5_RT_AABB_SLOT = 560)
 *   768..831 serial callbacks
 *   other    default no-op callbacks
 * Per-entry and default control words encode:
 *   bits [34:32] threads_per_leaf_log2, [37:35] max_parallel_leaves_log2,
 *   [38] parallel, [39] leaf_req, [40] valid, [41] triangle_parallel_flag,
 *   [63] present. */
#define HK_M5_RT_TRI_SLOT_BASE      0u
#define HK_M5_RT_TRI_SLOT_COUNT     64u
#define HK_M5_RT_TRI_SLOT           50u
#define HK_M5_RT_NONLEAF_SLOT_BASE  448u
#define HK_M5_RT_NONLEAF_SLOT_COUNT 2u
#define HK_M5_RT_AABB_SLOT_BASE     512u
#define HK_M5_RT_AABB_SLOT_COUNT    64u
#define HK_M5_RT_AABB_SLOT          560u
#define HK_M5_RT_SERIAL_SLOT_BASE   768u
#define HK_M5_RT_SERIAL_SLOT_COUNT  64u
#define HK_M5_RT_TRI_CTRL     UINT64_C(0x800001c000000000)
#define HK_M5_RT_AABB_CTRL    UINT64_C(0x800001c000000000)
#define HK_M5_RT_NOP_CTRL     UINT64_C(0x8000016000000000)
#define HK_M5_RT_NONLEAF_CTRL UINT64_C(0x8000015000000000)
#define HK_M5_RT_SERIAL_CTRL  UINT64_C(0x8000018000000000)
#define HK_M5_RT_DEFAULT_CTRL UINT64_C(0x0000016000000000)

/* Per-clique (32-lane) section-10 driver payload (4 KiB per clique = 128 B
 * per resident ray), laid out warp-contiguously (SoA across the 32 lanes of a
 * clique) so header, committed hit, and each candidate slot coalesce into
 * 512 B / 1024 B blocks and untouched candidate slots consume zero cache lines:
 *   warp_base = stacks_end + (tid & ~31u) * 128u,  lane = tid & 31u
 *   +0x0000..+0x01ff  header (32 x 16 B): {committed_t, status, ray_flags, tmin}
 *                     +0x00 committed_t (binary32, initialized to tmax)
 *                     +0x04 status: bits 0..7 cand_count (0..2), bit 8 overflow,
 *                           bit 9 suspended, bit 16 committed_valid,
 *                           bit 17 new_committed (written in current HW batch),
 *                           bits 24..31 (+0x07) reserved zero (dedicated byte
 *                           read by the hardware completion wait)
 *                     +0x08 ray_flags (SpvRayFlags)
 *                     +0x0c tmin (binary32)
 *   +0x0200..+0x05ff  committed opaque triangle hit (32 x 32 B):
 *                     {t, u, v, prim}, {geom, frontface, inst_lo, inst_hi}
 *   +0x0600..+0x0dff  2 candidate slots x (32 x 32 B = 1024 B):
 *                     {t, u, v, prim}, {geom, cflags, inst_lo, inst_hi}
 *                     cflags: bit 0 frontface, bit 1 is_aabb, bit 2 opaque.
 * With max_parallel_leaves_log2 = 0 (1 leaf/ray, at most 2 hits/wave),
 * suspending immediately on any non-opaque/AABB hit (cand_count > 0) lets
 * shadow rays terminate and closest-hit rays tighten tmax before traversing
 * deeper foliage, while guaranteeing 0 + 2 <= MAX_CANDS (zero overflow) in a
 * 4x smaller 128 B/thread driver payload. */
#define HK_M5_RT_S10_STRIDE_B        128u
#define HK_M5_RT_S10_STRIDE_SHIFT    7u
#define HK_M5_RT_S10_CLIQUE_B        (32u * HK_M5_RT_S10_STRIDE_B)
#define HK_M5_RT_S10_HDR_B           0x0000u
#define HK_M5_RT_S10_HDR_STRIDE_B    16u
#define HK_M5_RT_S10_COMMITTED_T_B   0x00u
#define HK_M5_RT_S10_STATUS_B        0x04u
#define HK_M5_RT_S10_WAIT_B          0x07u
#define HK_M5_RT_S10_FLAGS_B         0x08u
#define HK_M5_RT_S10_TMIN_B          0x0cu
#define HK_M5_RT_S10_COMMITTED_B     0x0200u
#define HK_M5_RT_S10_COMMITTED_STRIDE_B 32u
#define HK_M5_RT_S10_CANDS_B         0x0600u
#define HK_M5_RT_S10_CAND_STRIDE_B   32u
#define HK_M5_RT_S10_CAND_SLOT_B     (32u * HK_M5_RT_S10_CAND_STRIDE_B)
#define HK_M5_RT_S10_MAX_CANDS       2u
#define HK_M5_RT_S10_SUSPEND_THRESH  0u
#define HK_M5_RT_S10_MAX_WAVE_HITS   2u
static_assert(HK_M5_RT_S10_SUSPEND_THRESH + HK_M5_RT_S10_MAX_WAVE_HITS <=
                 HK_M5_RT_S10_MAX_CANDS,
              "a wave cannot overflow the candidate slots");
static_assert(HK_M5_RT_S10_CANDS_B +
                    HK_M5_RT_S10_MAX_CANDS * HK_M5_RT_S10_CAND_SLOT_B <=
                 HK_M5_RT_S10_CLIQUE_B,
              "SoA s10 layout fits within the per-clique driver payload");

#define HK_M5_RT_S10_CAND_MASK       0xffu
#define HK_M5_RT_S10_OVERFLOW        (1u << 8)
#define HK_M5_RT_S10_SUSPENDED       (1u << 9)
#define HK_M5_RT_S10_COMMITTED       (1u << 16)
#define HK_M5_RT_S10_NEW_COMMITTED   (1u << 17)

#define HK_M5_RT_CAND_FRONTFACE     (1u << 0)
#define HK_M5_RT_CAND_IS_AABB       (1u << 1)
#define HK_M5_RT_CAND_OPAQUE        (1u << 2)

/* Fixed compute uniform half-register slots reserved below root (u0..u39)
 * for M5 hardware ray traversal:
 *   u24..u27: 64-bit zeroed scratch VA (as_table_uniform + 64)
 *   u28..u31: 64-bit record-end VA (as_table_uniform + 176)
 *   u32..u35: 64-bit AS-ID table base VA (read directly by intersect_ray)
 */
#define HK_M5_RT_UNIFORM_BASE       24u
#define HK_M5_RT_UNIFORM_HALFS      12u
#define HK_M5_RT_UNIFORM_ZERO_VA    24u
#define HK_M5_RT_UNIFORM_RECORD_END 28u
#define HK_M5_RT_UNIFORM_AS_TABLE   32u

/* The programs' code. Entries name 64-byte-aligned addresses in it. */
#define HK_M5_RT_CODE_B     0x40000u
#define HK_M5_RT_CODE_ALIGN 64u

/* Shipped per-USC SCS clique count for compute ray queries: 40 cliques
 * (1280 thread slots, ~2.9 MiB per USC with the 128 B driver payload). A
 * single USC executes at most 1024 resident threads (32 cliques), so the 8
 * extra cliques give headroom for overlapping dispatches and Stage-B callback
 * waves while allowing every fixed-size compute workgroup (up to 1024 threads)
 * on hardware. Empirically tuned across 32..80 cliques on J714s (M5 Pro, 48 MiB
 * SLC); this value applies to all M5 parts.
 * On M5 compute shaders, the hardware intersector requires each workgroup's
 * clique count (ceil(wg_threads / 32)) to fit inside the declared SCS clique
 * budget, so hk_nir_lower_m5_ray_queries() falls back to software traversal
 * for compute workgroups exceeding cliques * 32 threads or with variable
 * workgroup size. Checked against the occupancy ceiling in
 * hk_m5_rt_layout_test. */
#define HK_M5_RT_SHIPPED_CLIQUES 40u

struct hk_m5_rt_layout {
   uint32_t cliques;  /* resident 32-thread cliques */
   uint32_t depth;    /* per-thread stack entries, 8 bytes each */
   uint32_t levels;   /* instance levels with saved state */
   uint32_t user_B;   /* per-thread user payload */
   uint32_t driver_B; /* per-thread driver payload */
};

struct hk_m5_rt {
   bool enabled;
   struct hk_m5_rt_layout layout;
   uint64_t scs_layout;
   uint32_t auxiliary_pages;
   /* Section ends relative to the SCS base, as the kernel derives them:
    * stacks (section 5) and driver payload (section 10). */
   uint32_t stacks_end;
   uint32_t driver_end;
   /* Start of the user payload (section 11): the end of the level records
    * (section 6). */
   uint32_t user_start;

   struct agx_bo *pool;
   struct agx_bo *code;
   /* 4 KiB zeroed buffer:
    *   bytes 0..7     64-bit zeroed scratch VA (as_table_uniform + 64), u24..u27
    *   bytes 8..15    64-bit record-end VA (as_table_uniform + 176), u28..u31
    *   bytes 16..23   64-bit AS-ID table base VA, u32..u35
    *   bytes 64..4095 read-only zeroed scratch region referenced by section 2. */
   struct agx_bo *as_table_uniform;
   uint32_t code_used;
   /* Table blocks the command names, from HK_M5_RT_FIRST_BLOCK. */
   uint32_t table_blocks;
   /* The intersection pool size (HK_M5_RT_POOL_B). */
   uint32_t pool_B;
   uint64_t default_program;
   uint64_t default_control;
};

/* Threads in one clique of the SCS layout. */
#define HK_M5_RT_CLIQUE_THREADS 32u

/* Threads the SCS window of a compute command that drives the intersector
 * holds: the layout's cliques, which the kernel opens once for the whole
 * command (one register per command, not per launch), so it also covers the
 * command's launches that take no ray query. A larger workgroup is outside
 * what the layout provides. On J714s the 1024-thread workgroup that
 * hk_nir_lower_m5_ray_queries() gives software traversal never finished in
 * such a command, while plain compute workgroups of 769 and 1024 threads did.
 * Which per-USC resource the window takes is not known, so every workgroup
 * past the window goes to a command of its own (hk_m5_rt_window_holds()).
 * Zero without the intersector back end. */
static inline uint32_t
hk_m5_rt_window_threads(const struct hk_m5_rt *rt)
{
   if (!rt || !rt->enabled || !rt->layout.cliques || rt->layout.cliques > 0xffu)
      return 0;
   return rt->layout.cliques * HK_M5_RT_CLIQUE_THREADS;
}

/* Whether a compute command keeps every workgroup inside the SCS window
 * (hk_m5_rt_window_threads(), zero for none): either none of its launches
 * drives the intersector, or its largest workgroup fits the window.
 * Recording, merging and packing of M5 compute streams keep this. */
static inline bool
hk_m5_rt_window_holds(uint32_t window_threads, bool drives_intersector,
                      uint32_t max_workgroup_threads)
{
   return !window_threads || !drives_intersector ||
          max_workgroup_threads <= window_threads;
}

/* The device can run the intersector back end: an M5 chip with the AGX3C
 * intersector encodings, and a kernel that sizes per-dispatch SCS storage
 * (it needs the dispatch storage declarations of COMPUTE_RESOURCES). */
bool hk_m5_rt_supported(const struct agx_device *dev);

/* Fixed SCS sections before the per-thread ones (sections 1 to 4 on M5),
 * as the kernel lays them out. */
#define HK_M5_RT_SCS_FIXED_B 0x68000u

/* Section ends of a packed layout, as the kernel computes them, or false
 * when the kernel would refuse it (driver end past 24 bits, or 32-bit
 * overflow of the last section). */
static inline uint64_t
hk_m5_rt_pack_layout(const struct hk_m5_rt_layout *l)
{
   if (!l || !l->cliques || l->cliques > 0xffu || l->levels > 0xffu ||
       l->depth > 0xffffu || l->user_B > 0xffffu || l->driver_B > 0xffffu)
      return 0;

   return (uint64_t)l->depth | ((uint64_t)l->levels << 16) |
          ((uint64_t)l->cliques << 24) | ((uint64_t)l->user_B << 32) |
          ((uint64_t)l->driver_B << 48);
}

static inline bool
hk_m5_rt_layout_ends(uint64_t packed, uint32_t *stacks_end,
                     uint32_t *driver_end, uint32_t *total_B)
{
   const uint64_t depth = packed & 0xffff;
   const uint64_t levels = (packed >> 16) & 0xff;
   const uint64_t cliques = (packed >> 24) & 0xff;
   const uint64_t user_B = (packed >> 32) & 0xffff;
   const uint64_t driver_B = (packed >> 48) & 0xffff;

   if (!cliques)
      return false;

   const uint64_t stacks = HK_M5_RT_SCS_FIXED_B + cliques * 32 * depth * 8;
   const uint64_t driver = stacks + cliques * 32 * driver_B;
   if (driver > 0xffffffu)
      return false;

   const uint64_t level_B = cliques * 256 * (levels + (levels > 1));
   const uint64_t total = driver + level_B + cliques * 32 * user_B;
   if (total > UINT32_MAX)
      return false;

   if (stacks_end)
      *stacks_end = (uint32_t)stacks;
   if (driver_end)
      *driver_end = (uint32_t)driver;
   if (total_B)
      *total_B = (uint32_t)total;
   return true;
}

VkResult hk_m5_rt_init(struct hk_device *dev);
void hk_m5_rt_finish(struct hk_device *dev);

/* A compiled intersection-table program placed in rt->code. */
struct hk_m5_rt_program {
   uint64_t va;
   uint32_t size;
   uint16_t nr_gprs;
   bool staging_known;
   uint16_t staging_halfs;
};

/* Compile a compute NIR shader for the M5 chip and copy its code into
 * rt->code at a 64-byte boundary. */
bool hk_m5_rt_upload_program(struct hk_device *dev, nir_shader *nir,
                             struct hk_m5_rt_program *out);

/* Emit a compute state program in rt->code that launches body with its
 * register and staging counts, returning its 64-byte-aligned address or zero
 * on failure. */
uint64_t hk_m5_rt_upload_entry(struct hk_device *dev,
                               const struct hk_m5_rt_program *body);

/* Build the Stage-B intersection callback NIR shaders (triangle, AABB, nop). */
nir_shader *hk_m5_rt_build_tri_program(const struct hk_m5_rt *rt);
nir_shader *hk_m5_rt_build_aabb_program(const struct hk_m5_rt *rt);
nir_shader *hk_m5_rt_build_nop_program(const struct hk_m5_rt *rt);

/* Copy the device's intersector fields into a compute submit. */
void hk_m5_rt_fill_compute(const struct hk_device *dev,
                           struct drm_asahi_cmd_compute_with_prior *cmd);

