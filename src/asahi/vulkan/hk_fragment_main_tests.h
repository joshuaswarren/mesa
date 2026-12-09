/* SPDX-License-Identifier: MIT */
#pragma once

#include <stdbool.h>

/* A depth-only fragment main may own the tests when alpha-to-coverage is
 * disabled and the read-only early Z/S prolog cannot apply. These depth and
 * stencil states rule it out independently of the rendering attachments and
 * queries.
 */
static inline bool
hk_fragment_main_tests_for_draw(unsigned samples, bool alpha_to_coverage,
                                bool depth_test, bool depth_write,
                                bool depth_compare_always, bool depth_bounds,
                                bool stencil_test, bool stencil_writes,
                                bool stencil_compare_always)
{
   if (samples != 1 || alpha_to_coverage)
      return false;
   if (depth_bounds || (depth_test && depth_write))
      return true;
   const bool depth_no_reject = !depth_test || depth_compare_always;
   const bool stencil_no_reject =
      !stencil_test || stencil_writes || stencil_compare_always;
   return depth_no_reject && stencil_no_reject;
}
