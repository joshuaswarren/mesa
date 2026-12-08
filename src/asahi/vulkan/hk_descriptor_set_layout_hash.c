/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set_layout.h"
#include "hk_sampler.h"

void
hk_descriptor_set_layout_hash(struct hk_descriptor_set_layout *layout)
{
   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

#define BLAKE3_UPDATE_VALUE(x) \
   _mesa_blake3_update(&blake3_ctx, &(x), sizeof(x))
   /* Ordinary shader proofs distinguish pushed CPU snapshots from allocated
    * sets. Binding layouts alone cannot identify that proof domain. The
    * Vulkan shader cache consumes this hash, so separate both kinds here. */
   const bool push = layout->vk.flags &
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   BLAKE3_UPDATE_VALUE(push);
   /* Descriptor-buffer sets are never read on the CPU at record time, so
    * shaders compile differently for them (HK_FEAT_DESCRIPTOR_BUFFER). */
   const VkDescriptorSetLayoutCreateFlags buffer_flags = layout->vk.flags &
      (VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT);
   BLAKE3_UPDATE_VALUE(buffer_flags);
   BLAKE3_UPDATE_VALUE(layout->descriptor_generation);
   BLAKE3_UPDATE_VALUE(layout->native_sampler_indices);
   BLAKE3_UPDATE_VALUE(layout->non_variable_descriptor_buffer_size);
   BLAKE3_UPDATE_VALUE(layout->vk.dynamic_descriptor_count);
   BLAKE3_UPDATE_VALUE(layout->binding_count);

   for (uint32_t b = 0; b < layout->binding_count; b++) {
      BLAKE3_UPDATE_VALUE(layout->binding[b].type);
      BLAKE3_UPDATE_VALUE(layout->binding[b].flags);
      BLAKE3_UPDATE_VALUE(layout->binding[b].array_size);
      BLAKE3_UPDATE_VALUE(layout->binding[b].offset);
      BLAKE3_UPDATE_VALUE(layout->binding[b].stride);
      BLAKE3_UPDATE_VALUE(layout->binding[b].dynamic_buffer_index);

      if (layout->binding[b].immutable_samplers != NULL) {
         for (uint32_t i = 0; i < layout->binding[b].array_size; i++) {
            const struct hk_sampler *sampler =
               layout->binding[b].immutable_samplers[i];
            const bool has_sampler = sampler != NULL;
            BLAKE3_UPDATE_VALUE(has_sampler);
            /* These shader-visible values were initialized with the sampler.
             * Explicit and biased samples add an immutable sampler's LOD bias
             * as a shader constant, or drop hk_d3d_nearest_mip's no-op
             * adjustment at explicit level 0 (hk_lower_g17p_sampler_bias()). */
            if (sampler != NULL) {
               BLAKE3_UPDATE_VALUE(sampler->has_border);
               BLAKE3_UPDATE_VALUE(sampler->mip_lod_bias);
               BLAKE3_UPDATE_VALUE(sampler->d3d_nearest_mip_noop_at_zero);
               BLAKE3_UPDATE_VALUE(sampler->min_filter);
               BLAKE3_UPDATE_VALUE(sampler->mag_filter);
               const bool has_ycbcr = sampler->vk.ycbcr_conversion != NULL;
               BLAKE3_UPDATE_VALUE(has_ycbcr);
               if (has_ycbcr)
                  BLAKE3_UPDATE_VALUE(sampler->ycbcr);
            }
         }
      }
   }
#undef BLAKE3_UPDATE_VALUE
   _mesa_blake3_final(&blake3_ctx, layout->vk.blake3);
}
