/* SPDX-License-Identifier: MIT */
#ifndef HK_NIR_OPT_ORDERED_TILE_REDUCTION_H
#define HK_NIR_OPT_ORDERED_TILE_REDUCTION_H

#include "nir.h"

/* Call before AGX preprocessing and compute system value lowering, on a
 * native 32-lane compute target. A match changes the physical local size.
 */
bool hk_nir_opt_ordered_tile_reduction(nir_shader *nir);

#endif
