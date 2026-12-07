/* SPDX-License-Identifier: MIT */
#include <stdlib.h>

#include "hk_fragment_main_tests.h"

int
main(void)
{
   /* Depth writes (with depth test enabled), depth bounds, and states where
    * neither depth nor read-only stencil can reject each rule out the
    * read-only early Z/S prolog. Alpha-to-coverage, multisampling, and any
    * read-only rejecting depth or stencil test keep the general shader. */
   if (!hk_fragment_main_tests_for_draw(1, false, true, true, false, false,
                                        false, false, false) ||
       !hk_fragment_main_tests_for_draw(1, false, false, false, false, false,
                                        false, false, false) ||
       !hk_fragment_main_tests_for_draw(1, false, true, false, true, false,
                                        false, false, false) ||
       !hk_fragment_main_tests_for_draw(1, false, true, false, false, true,
                                        false, false, false) ||
       !hk_fragment_main_tests_for_draw(1, false, false, false, false, false,
                                        true, true, false) ||
       !hk_fragment_main_tests_for_draw(1, false, true, false, true, false,
                                        true, false, true) ||
       hk_fragment_main_tests_for_draw(1, false, true, false, false, false,
                                       false, false, false) ||
       hk_fragment_main_tests_for_draw(1, false, false, false, false, false,
                                       true, false, false) ||
       hk_fragment_main_tests_for_draw(1, false, false, true, false, false,
                                       true, false, false) ||
       hk_fragment_main_tests_for_draw(1, false, true, false, true, false,
                                       true, false, false) ||
       hk_fragment_main_tests_for_draw(1, true, true, true, false, false,
                                       false, false, false) ||
       hk_fragment_main_tests_for_draw(4, false, true, true, false, false,
                                       false, false, false) ||
       hk_fragment_main_tests_for_draw(0, false, true, true, false, false,
                                       false, false, false))
      return EXIT_FAILURE;

   return EXIT_SUCCESS;
}
