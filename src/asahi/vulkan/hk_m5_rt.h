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

#include <stdbool.h>
#include <stdint.h>

#include "vulkan/vulkan_core.h"
#include "compiler/nir/nir.h"

struct hk_device;
struct agx_device;
struct agx_bo;
struct drm_asahi_cmd_compute_with_prior;

/* Table geometry (drm_asahi_cmd_compute_with_prior): 128-byte blocks of
 * eight 16-byte entries in a 16 KiB-aligned pool. */
#define HK_M5_RT_POOL_B      0x4000u
#define HK_M5_RT_BLOCK_B     128u
#define HK_M5_RT_ENTRY_B     16u
#define HK_M5_RT_FIRST_BLOCK 1u
#define HK_M5_RT_BLOCKS      16u
#define HK_M5_RT_SLOTS       (HK_M5_RT_BLOCKS * (HK_M5_RT_BLOCK_B / HK_M5_RT_ENTRY_B))

/* Bytes of the pool after the table that the device keeps for itself. */
#define HK_M5_RT_POOL_DATA_B (HK_M5_RT_POOL_B - (HK_M5_RT_FIRST_BLOCK + HK_M5_RT_BLOCKS) * HK_M5_RT_BLOCK_B)

/* The programs' code. Entries name 64-byte-aligned addresses in it. */
#define HK_M5_RT_CODE_B     0x10000u
#define HK_M5_RT_CODE_ALIGN 64u

/* Program-address bits of a table entry or the default program word; the
 * bits above are resource-specification bits. */
#define HK_M5_RT_PROGRAM_ADDRESS_MASK UINT64_C(0x0000ffffffffffff)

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

   struct agx_bo *pool;
   struct agx_bo *code;
   uint32_t code_used;
   uint64_t default_program;
   uint64_t default_control;
};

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
   return (uint64_t)(l->depth & 0xffff) | ((uint64_t)(l->levels & 0xff) << 16) |
          ((uint64_t)(l->cliques & 0xff) << 24) |
          ((uint64_t)(l->user_B & 0xffff) << 32) |
          ((uint64_t)(l->driver_B & 0xffff) << 48);
}

static inline bool
hk_m5_rt_layout_ends(uint64_t packed, uint32_t *stacks_end,
                     uint32_t *driver_end, uint32_t *total_B)
{
   const uint64_t depth = packed & 0xffff;
   const uint64_t levels = (packed >> 16) & 0xff;
   const uint64_t cliques = (packed >> 24) & 0xff;
   const uint64_t user = (packed >> 32) & 0xffff;
   const uint64_t driver = packed >> 48;
   const uint64_t threads = cliques * 32;

   const uint64_t stacks = HK_M5_RT_SCS_FIXED_B + threads * depth * 8;
   const uint64_t drivers = stacks + threads * driver;
   /* The kernel names the driver end in a 24-bit field. */
   if (!cliques || drivers > 0xffffff)
      return false;
   const uint64_t total =
      drivers + cliques * 256 * (levels + (levels > 1)) + threads * user;
   if (total > UINT32_MAX)
      return false;
   *stacks_end = stacks;
   *driver_end = drivers;
   *total_B = total;
   return true;
}

VkResult hk_m5_rt_init(struct hk_device *dev);
void hk_m5_rt_finish(struct hk_device *dev);

/* Compile `nir`, a compute-stage program of our own, for the device and
 * append its code to the program heap. Returns the program address, or 0. */
uint64_t hk_m5_rt_upload_program(struct hk_device *dev, nir_shader *nir,
                                 unsigned *nr_gprs);

/* Write table slot `slot`: program address and resource bits. */
void hk_m5_rt_set_slot(struct hk_device *dev, unsigned slot, uint64_t entry);

/* Fill the SCS and intersection fields of a traversal dispatch's command. */
void hk_m5_rt_fill_compute(const struct hk_device *dev,
                           struct drm_asahi_cmd_compute_with_prior *cmd);
