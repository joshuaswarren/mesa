/*
 * Copyright 2026 Joshua Warren
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/asahi_drm.h"

/*
 * A G18G compute stream carries one set of resource words, and the kernel
 * sizes the firmware plan (SMA pages, warps, counters) of every launch in the
 * stream from that set alone. Each launch that joins the stream, user
 * dispatch or precompiled helper, must raise the words, never replace them.
 * Scalars take the running maximum. Flag bit0 (main staging known) is ANDed:
 * a running maximum is only as known as its least-known launch. The other
 * flags record presence and are ORed. The local size comes
 * from the launch with the largest x*y*z: a per-axis maximum can pass the
 * kernel's 1024-thread bound.
 */
static inline void
hk_g18_merge_compute_resources(struct drm_asahi_g18_compute_resources *acc,
                               const struct drm_asahi_g18_compute_resources *launch,
                               bool first)
{
   if (first) {
      *acc = *launch;
      return;
   }

#define HK_G18_MAX(f) acc->f = launch->f > acc->f ? launch->f : acc->f
   HK_G18_MAX(registers_16);
   HK_G18_MAX(scratch_bytes);
   HK_G18_MAX(spectpr_scratch_bytes);
   HK_G18_MAX(staging_16);
   HK_G18_MAX(constant_registers_16);
   HK_G18_MAX(constant_scratch_bytes);
   HK_G18_MAX(constant_staging_16);
   HK_G18_MAX(local_bytes);
   HK_G18_MAX(imageblock_stride);
   HK_G18_MAX(variable_shared_bytes);
#undef HK_G18_MAX

   acc->flags = (acc->flags & launch->flags & 1u) |
                ((acc->flags | launch->flags) & ~1u);

   const uint64_t acc_threads = (uint64_t)acc->local_size[0] *
                                acc->local_size[1] * acc->local_size[2];
   const uint64_t launch_threads = (uint64_t)launch->local_size[0] *
                                   launch->local_size[1] *
                                   launch->local_size[2];
   if (launch_threads >= acc_threads) {
      acc->local_size[0] = launch->local_size[0];
      acc->local_size[1] = launch->local_size[1];
      acc->local_size[2] = launch->local_size[2];
   }
}
