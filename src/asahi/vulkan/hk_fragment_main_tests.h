/* SPDX-License-Identifier: MIT */
#pragma once

#include <stdbool.h>

/* A depth-only fragment main may own the tests when alpha-to-coverage is
 * disabled and the read-only early depth prolog cannot apply. These depth
 * states rule it out independently of the rendering attachments and queries.
 */
static inline bool
hk_fragment_main_tests_for_draw(unsigned samples, bool alpha_to_coverage,
                                bool depth_test, bool depth_write,
                                bool depth_compare_always, bool depth_bounds)
{
   return samples == 1 && !alpha_to_coverage &&
          (!depth_test || depth_write || depth_compare_always || depth_bounds);
}
