/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that every M5 acceleration-structure precompiled kernel (including
 * indirect dispatch sizing helpers used by compaction, cloning, serialization,
 * and deserialization) is compiled for G17G/M5 with valid launch metadata and
 * zero scratch spills.
 */
#include "asahi/compiler/agx_compile.h"
#include "libagx.h"
#include "libagx_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

static void
check_kernel(const uint32_t *bin, const char *name, uint32_t wg_x)
{
   const struct agx_precompiled_kernel_info *info = (const void *)bin;
   assert(info && name);
   assert(info->main_size && info->nr_gprs);
   assert(info->main_offset <= info->binary_size);
   assert(info->main_size <= info->binary_size - info->main_offset);
   assert(info->agx3_staging_known);
   assert(info->nr_preamble_gprs == 0 && info->preamble_size == 0);
   assert(info->workgroup_size[0] == wg_x);
   assert(info->workgroup_size[1] == 1 && info->workgroup_size[2] == 1);
   assert(info->printf_uniform == 0);
   assert(info->scratch_size == 0);
}

int
main(void)
{
   static const struct {
      enum libagx_program prog;
      const char *name;
      uint32_t wg_x;
   } kernels[] = {
      {LIBAGX_AGX3_AS_PROPERTY, "libagx_agx3_as_property", 1},
      {LIBAGX_AGX3_AS_COPY_INDIRECT_SETUP, "libagx_agx3_as_copy_indirect_setup", 1},
      {LIBAGX_AGX3_AS_SERIALIZE_INDIRECT_SETUP, "libagx_agx3_as_serialize_indirect_setup", 1},
      {LIBAGX_AGX3_AS_DESERIALIZE_INDIRECT_SETUP, "libagx_agx3_as_deserialize_indirect_setup", 1},
      {LIBAGX_AGX3_AS_COPY, "libagx_agx3_as_copy", 128},
      {LIBAGX_AGX3_AS_SERIALIZE, "libagx_agx3_as_serialize", 128},
      {LIBAGX_AGX3_AS_DESERIALIZE, "libagx_agx3_as_deserialize", 128},
      {LIBAGX_AGX3_AS_RELINK, "libagx_agx3_as_relink", 32},
   };

   for (unsigned i = 0; i < sizeof(kernels) / sizeof(kernels[0]); ++i)
      check_kernel(libagx_g17g[kernels[i].prog], kernels[i].name, kernels[i].wg_x);

   printf("hk_m5_as_precomp: ok (%zu kernels x G17G/M5)\n",
          sizeof(kernels) / sizeof(kernels[0]));
   return 0;
}
