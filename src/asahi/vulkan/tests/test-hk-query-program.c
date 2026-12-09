/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "asahi/compiler/agx_compile.h"
#include "asahi/libagx/query.h"
#include "libagx.h"
#include "libagx_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

static void
check_query_program(const struct agx_precompiled_kernel_info *info)
{
   assert(info);
   assert(info->main_size && info->nr_gprs);
   assert(info->main_offset <= info->binary_size);
   assert(info->main_size <= info->binary_size - info->main_offset);
   assert(info->agx3_staging_known);
   assert(info->nr_preamble_gprs == 0 && info->preamble_size == 0);
   assert(info->workgroup_size[0] == 32);
   assert(info->workgroup_size[1] == 1 && info->workgroup_size[2] == 1);
   assert(info->printf_uniform == 0);
}

int
main(void)
{
   for (unsigned layout = LIBAGX_QUERY_LAYOUT_GENERAL;
        layout <= LIBAGX_QUERY_LAYOUT_INDEXED_STAMP; ++layout) {
      unsigned poll = LIBAGX_COPY_QUERY_G17P(layout);
      unsigned copy = LIBAGX_COPY_QUERY(layout);
      check_query_program((const void *)libagx_g15g[poll]);
      check_query_program((const void *)libagx_g15s[poll]);
      check_query_program((const void *)libagx_g16g[poll]);
      check_query_program((const void *)libagx_g17p[poll]);
      check_query_program((const void *)libagx_g17g[copy]);
      assert(libagx_g13g[poll] == NULL && libagx_g13g[copy] != NULL);
      assert(libagx_g13x[poll] == NULL && libagx_g13x[copy] != NULL);
   }
   puts("query range programs: native launch metadata and G13 exclusion passed");
   return 0;
}
