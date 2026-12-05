/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* agx_dev_native_compute_preamble(): the chip table's qualified chips, plus G15 whose
 * firmware takes the spill-carrying compute launch, which the kernel reports
 * as DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH. The HAL generation does not
 * decide it. */

#include "agx_device.h"

#include <stdio.h>

static unsigned failures;
static unsigned checks;

#define CHECK(condition)                                                       \
   do {                                                                        \
      checks++;                                                                \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static void
device(struct agx_device *dev, enum agx_chip chip, uint64_t features,
       uint32_t hal)
{
   *dev = (struct agx_device){0};
   dev->chip = chip;
   dev->params.features = features;
   dev->params.gpu_hal_generation = hal;
}

int
main(void)
{
   const uint64_t bit = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   struct agx_device dev;

   /* G15G: legacy firmware has no preamble; the spill-carrying launch
    * turns both compute and graphics preambles on, whatever the HAL generation
    * reports. */
   device(&dev, AGX_CHIP_G15G, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_g15_spill_launch(&dev) && !agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15G, 0, DRM_ASAHI_GPU_HAL_200);
   CHECK(!agx_dev_g15_spill_launch(&dev) && !agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15G, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(agx_dev_g15_spill_launch(&dev) && agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev));

   /* The other G15 parts follow the same firmware fact. */
   device(&dev, AGX_CHIP_G15S, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15S, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev));

   /* Qualified chips keep their preamble without the bit; the bit means
    * nothing off G15. */
   device(&dev, AGX_CHIP_G16G, 0, DRM_ASAHI_GPU_HAL_200);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev) && !agx_dev_g15_spill_launch(&dev));
   device(&dev, AGX_CHIP_G17P, bit, DRM_ASAHI_GPU_HAL_200);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev) && !agx_dev_g15_spill_launch(&dev));
   device(&dev, AGX_CHIP_G14G, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev) && !agx_dev_g15_spill_launch(&dev));

   /* Packers accept a constant program on every native AGX3B chip. */
   CHECK(agx_chip_supports_cprog(AGX_CHIP_G15G) &&
         agx_chip_supports_cprog(AGX_CHIP_G15S) &&
         agx_chip_supports_cprog(AGX_CHIP_G16G) &&
         agx_chip_supports_cprog(AGX_CHIP_G17P) &&
         !agx_chip_supports_cprog(AGX_CHIP_G14G));

   if (failures) {
      fprintf(stderr, "agx_dev_native_compute_preamble: %u of %u checks failed\n",
              failures, checks);
      return 1;
   }
   printf("agx_dev_native_compute_preamble: %u checks passed\n", checks);
   return 0;
}
