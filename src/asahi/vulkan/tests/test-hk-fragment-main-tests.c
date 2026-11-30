/* SPDX-License-Identifier: MIT */
#include <stdlib.h>

#include "hk_fragment_main_tests.h"

int
main(void)
{
   /* Depth writes, a disabled test, ALWAYS and depth bounds each rule out
    * the read-only depth prolog. Alpha-to-coverage and multisampling switch
    * back to the general shader even when depth writes are enabled. */
   if (!hk_fragment_main_tests_for_draw(1, false, true, true, false, false) ||
       !hk_fragment_main_tests_for_draw(1, false, false, false, false, false) ||
       !hk_fragment_main_tests_for_draw(1, false, true, false, true, false) ||
       !hk_fragment_main_tests_for_draw(1, false, true, false, false, true) ||
       hk_fragment_main_tests_for_draw(1, false, true, false, false, false) ||
       hk_fragment_main_tests_for_draw(1, true, true, true, false, false) ||
       hk_fragment_main_tests_for_draw(4, false, true, true, false, false) ||
       hk_fragment_main_tests_for_draw(0, false, true, true, false, false))
      return EXIT_FAILURE;

   return EXIT_SUCCESS;
}
