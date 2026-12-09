/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include "hk_image.h"

int
main(void)
{
   const VkDepthBiasRepresentationEXT fmt_repr =
      VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
   const VkDepthBiasRepresentationEXT unorm_repr =
      VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
   const VkDepthBiasRepresentationEXT float_repr =
      VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT;

   /* Direct-add (DBIAS_IS_INT) selection across formats and representations */
   assert(hk_depth_bias_is_int(VK_FORMAT_D16_UNORM, fmt_repr));
   assert(hk_depth_bias_is_int(VK_FORMAT_D16_UNORM, unorm_repr));
   assert(hk_depth_bias_is_int(VK_FORMAT_D16_UNORM, float_repr));

   assert(!hk_depth_bias_is_int(VK_FORMAT_D32_SFLOAT, fmt_repr));
   assert(hk_depth_bias_is_int(VK_FORMAT_D32_SFLOAT, unorm_repr));
   assert(hk_depth_bias_is_int(VK_FORMAT_D32_SFLOAT, float_repr));

   assert(!hk_depth_bias_is_int(VK_FORMAT_D32_SFLOAT_S8_UINT, fmt_repr));
   assert(hk_depth_bias_is_int(VK_FORMAT_D32_SFLOAT_S8_UINT, unorm_repr));
   assert(hk_depth_bias_is_int(VK_FORMAT_D32_SFLOAT_S8_UINT, float_repr));

   /* FLOAT_EXT uses r = 1.0f on every depth format, regardless of exactness */
   const VkFormat formats[] = {
      VK_FORMAT_D16_UNORM,
      VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_D32_SFLOAT_S8_UINT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
      assert(hk_depth_bias_factor(formats[i], false, float_repr) == 1.0f);
      assert(hk_depth_bias_factor(formats[i], true, float_repr) == 1.0f);
   }

   /* Existing FORMAT_EXT and FORCE_UNORM_EXT factors remain unchanged */
   assert(hk_depth_bias_factor(VK_FORMAT_D16_UNORM, false, fmt_repr) ==
          (float)(1 << 15));
   assert(hk_depth_bias_factor(VK_FORMAT_D16_UNORM, true, fmt_repr) ==
          (float)(1 << 16));
   assert(hk_depth_bias_factor(VK_FORMAT_D16_UNORM, false, unorm_repr) ==
          (float)(1 << 15));
   assert(hk_depth_bias_factor(VK_FORMAT_D16_UNORM, true, unorm_repr) ==
          (float)(1 << 16));

   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT, false, fmt_repr) == 1.0f);
   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT, true, fmt_repr) == 1.0f);
   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT, false, unorm_repr) ==
          (float)(1ull << 23));
   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT, true, unorm_repr) ==
          (float)(1ull << 24));

   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT_S8_UINT, false, fmt_repr) ==
          1.0f);
   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT_S8_UINT, true, fmt_repr) ==
          1.0f);
   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT_S8_UINT, false,
                               unorm_repr) == (float)(1ull << 23));
   assert(hk_depth_bias_factor(VK_FORMAT_D32_SFLOAT_S8_UINT, true,
                               unorm_repr) == (float)(1ull << 24));

   puts("hk_depth_bias: ok");
   return 0;
}
