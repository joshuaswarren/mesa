/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"
#include "hk_private.h"
#include "hk_queue.h"
#include "hk_shader.h"
#include "hk_nir_lower_mesh.h"
#include "vk_graphics_state.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int
main(void)
{
   struct agx_device dev = {0};
   dev.chip = AGX_CHIP_G17P;
   dev.params.features = HK_G17P_RT_KERNEL_FEATURES;
   assert(hk_g17p_rt_enabled(&dev));

   /* A stale environment from an older driver cannot hide an implemented
    * feature. Missing kernel support still must. */
   setenv("ASAHI_G17P_RT_DISABLE", "1", 1);
   assert(hk_g17p_rt_enabled(&dev));
   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   assert(!hk_g17p_rt_enabled(&dev));

   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                         DRM_ASAHI_FEATURE_BOUNDED_AS_BUILD;
   static const uint32_t g17p_ids[] = {0x6040, 0x6041, 0x8140};
   for (unsigned i = 0; i < ARRAY_SIZE(g17p_ids); ++i) {
      dev.params.chip_id = g17p_ids[i];
      assert(hk_gen1_as_only_enabled(&dev));
      assert(!hk_g17p_rt_enabled(&dev));
   }
   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   assert(!hk_gen1_as_only_enabled(&dev));
   dev.chip = AGX_CHIP_G13G;
   dev.params.features = HK_G17P_RT_KERNEL_FEATURES;
   assert(!hk_g17p_rt_enabled(&dev));
   assert(!hk_gen1_as_only_enabled(&dev));
   unsetenv("ASAHI_G17P_RT_DISABLE");

   /* G16G decides GEN1 ray tracing directly from kernel features. */
   dev = (struct agx_device){0};
   dev.chip = AGX_CHIP_G16G;
   dev.params.chip_id = 0x8132;
   dev.params.gpu_generation = 16;
   dev.params.gpu_variant = 'G';
   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   assert(!hk_g17p_rt_enabled(&dev) && !hk_gen1_as_only_enabled(&dev) &&
          !hk_gen1_mesh_exposed(&dev));
   dev.params.features = HK_G17P_RT_KERNEL_FEATURES;
   assert(hk_g17p_rt_enabled(&dev) && !hk_gen1_mesh_exposed(&dev));
   dev.params.features = DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT;
   assert(hk_gen1_mesh_exposed(&dev) && !hk_g17p_rt_enabled(&dev));

   /* G15 parts (G15G, G15S, G15C) expose GEN1 mesh shaders iff the kernel
    * advertises DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT. */
   static const enum agx_chip g15_mesh_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(g15_mesh_chips); ++i) {
      dev = (struct agx_device){0};
      dev.chip = g15_mesh_chips[i];
      dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      assert(!hk_gen1_mesh_exposed(&dev));
      dev.params.features = DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT;
      assert(hk_gen1_mesh_exposed(&dev));
   }

   assert(!hk_m5_task_record(0));
   assert(hk_m5_task_record(DRM_ASAHI_FEATURE_TASK_MESH_STORAGE));

   /* requiredSubgroupSizeStages includes TASK/MESH for both GEN1 mesh chips
    * and M5 when the corresponding feature bit is enabled, and omits TASK on
    * M5 when meshShader is exposed without taskShader. */
   const VkShaderStageFlags task_and_mesh =
      VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
   static const enum agx_chip subgroup_mesh_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(subgroup_mesh_chips); ++i) {
      assert(hk_required_subgroup_size_mesh_stages(subgroup_mesh_chips[i],
                                                   false, false) == 0);
      assert(hk_required_subgroup_size_mesh_stages(subgroup_mesh_chips[i],
                                                   false, true) ==
             VK_SHADER_STAGE_MESH_BIT_EXT);
      assert(hk_required_subgroup_size_mesh_stages(subgroup_mesh_chips[i],
                                                   true, true) ==
             task_and_mesh);
   }
   assert(hk_required_subgroup_size_mesh_stages(AGX_CHIP_G13G, true, true) == 0);
   assert(hk_required_subgroup_size_mesh_stages(AGX_CHIP_G14X, true, true) == 0);
   assert(hk_required_subgroup_size_mesh_stages(AGX_CHIP_G18G, true, true) == 0);

   /* Application compute dispatch barrier elision defaults on for every chip
    * sharing the native AGX3 CDM dispatch paths (G15, G16G/G17P HAL200, and
    * M5 G17G/G17S/G17C HAL300), and off on AGX2 and bring-up G18G. */
   static const enum agx_chip elide_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C,
      AGX_CHIP_G16G, AGX_CHIP_G17P,
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_elide_app_dispatch_barrier(elide_chips[i]));

   assert(!agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G13G));
   assert(!agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G14X));
   assert(!agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G15P));
   assert(!agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G18G));

   /* Dynamic attachment feedback loop state tracks the shared depth/stencil
    * twin and draw-time selection across native AGX3 and M5. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_feedback_loop_dynamic_state(elide_chips[i]));
   assert(!agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G13G));
   assert(!agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G14X));
   assert(!agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G18G));

   /* NIR-lowered VK_EXT_depth_clip_control stays on across AGX2, native AGX3,
    * and AGX3C/HAL300 (M5), and fails closed on AGX3D (G18G). */
   assert(agx_chip_has_depth_clip_control(AGX_CHIP_G13G));
   assert(agx_chip_has_depth_clip_control(AGX_CHIP_G14X));
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_depth_clip_control(elide_chips[i]));
   assert(!agx_chip_has_depth_clip_control(AGX_CHIP_G18G));

   /* Shader-reconstructed packed 4:2:2 YCbCr and 10/12-bit plane UNORM range
    * normalization apply across native AGX3 and M5, keeping AGX2 and AGX3D
    * (G18G) off. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_packed_ycbcr(elide_chips[i]));
   assert(!agx_chip_has_packed_ycbcr(AGX_CHIP_G13G));
   assert(!agx_chip_has_packed_ycbcr(AGX_CHIP_G14X));
   assert(!agx_chip_has_packed_ycbcr(AGX_CHIP_G15P));
   assert(!agx_chip_has_packed_ycbcr(AGX_CHIP_G18G));

   /* VK_KHR_maintenance7 separateDepthStencilAttachmentAccess relies on split
    * depth/stencil planes and per-aspect ZLS store elision across native AGX3
    * and M5, keeping AGX2 (forced ZLS stores) and AGX3D (G18G) off. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_separate_ds_attachment_access(elide_chips[i]));
   assert(!agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G13G));
   assert(!agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G14X));
   assert(!agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G15P));
   assert(!agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G18G));

   /* Descriptor generation 9 (native AGX3: G15/G16/G17P) derives border color
    * swizzling from the VkImageView without requiring a sampler component
    * mapping; AGX2 and HAL300 chips (M5, G18G) stay false. */
   static const enum agx_chip native_border_swizzle_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C,
      AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(native_border_swizzle_chips); ++i)
      assert(agx_chip_has_border_color_swizzle_from_image(
         native_border_swizzle_chips[i]));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G13G));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G14X));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G15P));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G17G));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G17S));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G17C));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G17D));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G18G));

   /* Multisampled storage images use the Gen9 linear buffer PBE and
    * tile-geometry sideband on native AGX3 (G15/G16/G17P), keeping AGX2 and
    * HAL300 chips (M5, G18G) off until qualified on their hardware. */
   static const enum agx_chip native_ms_storage_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C,
      AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(native_ms_storage_chips); ++i)
      assert(agx_chip_has_storage_image_multisample(native_ms_storage_chips[i]));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G13G));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G14X));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G15P));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G17G));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G17S));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G17C));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G17D));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G18G));

   /* Vulkan 1.0 variableMultisampleRate splits attachmentless render control
    * streams when rasterizationSamples changes mid-pass. Exposed on native
    * AGX3 (G15/G16/G17P); AGX2 and HAL300 chips (M5, G18G) stay off until
    * hardware-verified on their boards. */
   static const enum agx_chip native_vmr_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C,
      AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(native_vmr_chips); ++i)
      assert(agx_chip_has_variable_multisample_rate(native_vmr_chips[i]));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G13G));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G14X));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G15P));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G17G));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G17S));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G17C));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G17D));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G18G));

   /* Hardware ASTC HDR decode stays on across AGX2, native AGX3, and
    * AGX3C/HAL300 (M5), and fails closed on AGX3D (G18G). */
   assert(agx_chip_has_astc_hdr(AGX_CHIP_G13G));
   assert(agx_chip_has_astc_hdr(AGX_CHIP_G14X));
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_astc_hdr(elide_chips[i]));
   assert(!agx_chip_has_astc_hdr(AGX_CHIP_G18G));

   /* Kernel-feature-gated cumulative signals and sibling compute queues apply
    * uniformly across G16G, G17P, and M5 (G17G/G17S/G17C/G17D) without chip
    * forks. */
   const uint64_t sib_features = DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                                 DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                                 DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS;
   const enum agx_chip sib_chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S,
      AGX_CHIP_G17C, AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sib_chips); ++i) {
      struct agx_device qdev = {
         .chip = sib_chips[i],
         .params.features = sib_features,
      };
      assert(hk_queue_uses_cumulative_signals(&qdev));
      assert(hk_queue_kernel_cumulative_supported(&qdev, true, false, 1));
      assert(!hk_queue_kernel_cumulative_supported(&qdev, true, true, 1));
      assert(!hk_queue_kernel_cumulative_supported(&qdev, true, false, 0));
      assert(hk_queue_sibling_compute_supported(&qdev, true));
      assert(!hk_queue_sibling_compute_supported(&qdev, false));

      qdev.is_virtio = true;
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
      qdev.is_virtio = false;

      qdev.debug = AGX_DBG_1QUEUE;
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
      qdev.debug = 0;

      /* A kernel that fans compute out itself gets no sibling queues. */
      qdev.params.features =
         sib_features | DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
      assert(hk_queue_uses_cumulative_signals(&qdev));
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
      qdev.params.features = sib_features;

      qdev.params.features = DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                             DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS;
      assert(!hk_queue_kernel_cumulative_supported(&qdev, true, false, 1));
      assert(!hk_queue_sibling_compute_supported(&qdev, true));

      qdev.params.features = DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                             DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS;
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
   }

   /* Serialized AGX2 queues have exact_prior == false and never open siblings;
    * chips without INDEPENDENT_QUEUES (other than legacy G17P) stay off. */
   struct agx_device g16_no_indep = {
      .chip = AGX_CHIP_G16G,
      .params.features = DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                         DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS,
   };
   assert(!hk_queue_uses_cumulative_signals(&g16_no_indep));
   assert(!hk_queue_sibling_compute_supported(&g16_no_indep, true));
   struct agx_device g13_dev = {
      .chip = AGX_CHIP_G13G,
      .params.features = sib_features,
   };
   assert(!hk_queue_sibling_compute_supported(&g13_dev, false));

   /* Memory scope on every compute and transfer dependency: an M5 device of
    * more than one die, where the scoped ordering record is grounded (the M5
    * Ultra). There it holds on a device through which no memory can alias;
    * one-die M5 devices keep the plain flush there. */
   static const struct {
      enum agx_chip chip;
      unsigned dies;
      bool scoped;
   } scope[] = {
      {AGX_CHIP_G17D, 2, true},  {AGX_CHIP_G17D, 1, false},
      {AGX_CHIP_G17G, 1, false}, {AGX_CHIP_G17S, 1, false},
      {AGX_CHIP_G17C, 1, false}, {AGX_CHIP_G17C, 2, false},
      {AGX_CHIP_G17P, 1, false}, {AGX_CHIP_G18G, 1, false},
      {AGX_CHIP_G16G, 1, false}, {AGX_CHIP_G13X, 2, false},
   };
   static struct hk_device hkdev;
   for (unsigned i = 0; i < ARRAY_SIZE(scope); ++i) {
      hkdev.dev.chip = scope[i].chip;
      hkdev.dev.params.num_dies = scope[i].dies;
      assert(agx_cdm_ordering_memory_scope(&hkdev.dev) == scope[i].scoped);
      if (!agx_chip_g17_m5(scope[i].chip))
         continue;
      hkdev.may_alias_memory = false;
      assert(hk_cdm_alias_scope(&hkdev) == scope[i].scoped);
      hkdev.may_alias_memory = true;
      assert(hk_cdm_alias_scope(&hkdev));
   }

   /* On devices without advancedBlendCoherentOperations (the default for
    * non-CTS workloads), static-equation pipelines must not have
    * CB_BLEND_ADVANCED forced dynamic: both pipeline fragment prelinking and
    * static blend_op restoration after a dynamic vkCmdSetColorBlendAdvancedEXT
    * rely on CB_BLEND_ADVANCED staying static unless COLOR_BLEND_ADVANCED_EXT
    * or COLOR_BLEND_EQUATION_EXT was requested dynamic. */
   for (unsigned coherent = 0; coherent < 2; ++coherent) {
      struct vk_device vdev = {0};
      vdev.enabled_features.advancedBlendCoherentOperations = coherent != 0;

      BITSET_DECLARE(dyn_static, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
      vk_get_dynamic_graphics_states(dyn_static, NULL, &vdev);
      assert(!BITSET_TEST(dyn_static, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
      assert(!BITSET_TEST(dyn_static, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS));

      const VkDynamicState full_cb_states[] = {
         VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
         VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
         VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
      };
      const VkPipelineDynamicStateCreateInfo full_cb_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = ARRAY_SIZE(full_cb_states),
         .pDynamicStates = full_cb_states,
      };
      BITSET_DECLARE(dyn_full_cb, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
      vk_get_dynamic_graphics_states(dyn_full_cb, &full_cb_info, &vdev);
      if (!coherent) {
         assert(BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
         assert(BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT));
      } else {
         assert(!BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
         assert(!BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT));
      }

      /* Simulate P0 (dynamic COLOR_BLEND_ADVANCED_EXT, static CB_BLEND_EQUATIONS)
       * -> vkCmdSetColorBlendAdvancedEXT(MULTIPLY) -> bind P0 (preserves
       * MULTIPLY) -> bind P1 (ordinary static ADD pipeline, restores ADD). */
      const VkDynamicState adv_states[] = {
         VK_DYNAMIC_STATE_COLOR_BLEND_ADVANCED_EXT,
      };
      const VkPipelineDynamicStateCreateInfo adv_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = ARRAY_SIZE(adv_states),
         .pDynamicStates = adv_states,
      };
      BITSET_DECLARE(dyn_p0, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
      vk_get_dynamic_graphics_states(dyn_p0, &adv_info, &vdev);
      assert(BITSET_TEST(dyn_p0, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
      assert(!BITSET_TEST(dyn_p0, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS));

      struct vk_dynamic_graphics_state cmd_dyn, p0_dyn, p1_dyn;
      vk_dynamic_graphics_state_init(&cmd_dyn);
      vk_dynamic_graphics_state_init(&p0_dyn);
      vk_dynamic_graphics_state_init(&p1_dyn);

      p0_dyn.cb.attachment_count = 1;
      p0_dyn.cb.attachments[0].color_blend_op = VK_BLEND_OP_ADD;
      p0_dyn.cb.attachments[0].alpha_blend_op = VK_BLEND_OP_ADD;
      BITSET_SET(p0_dyn.set, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT);
      BITSET_SET(p0_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
      /* CB_BLEND_ADVANCED is dynamic in P0, so unset in p0_dyn.set. */

      p1_dyn.cb.attachment_count = 1;
      p1_dyn.cb.attachments[0].color_blend_op = VK_BLEND_OP_ADD;
      p1_dyn.cb.attachments[0].alpha_blend_op = VK_BLEND_OP_ADD;
      BITSET_SET(p1_dyn.set, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT);
      BITSET_SET(p1_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
      if (!BITSET_TEST(dyn_static, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED))
         BITSET_SET(p1_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED);

      cmd_dyn.cb.attachment_count = 1;
      cmd_dyn.cb.attachments[0].color_blend_op = VK_BLEND_OP_MULTIPLY_EXT;
      cmd_dyn.cb.attachments[0].alpha_blend_op = VK_BLEND_OP_MULTIPLY_EXT;
      BITSET_SET(cmd_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED);

      vk_dynamic_graphics_state_copy(&cmd_dyn, &p0_dyn);
      assert(cmd_dyn.cb.attachments[0].color_blend_op == VK_BLEND_OP_MULTIPLY_EXT);
      assert(cmd_dyn.cb.attachments[0].alpha_blend_op == VK_BLEND_OP_MULTIPLY_EXT);

      vk_dynamic_graphics_state_copy(&cmd_dyn, &p1_dyn);
      assert(cmd_dyn.cb.attachments[0].color_blend_op == VK_BLEND_OP_ADD);
      assert(cmd_dyn.cb.attachments[0].alpha_blend_op == VK_BLEND_OP_ADD);
   }

   /* vulkanMemoryModelAvailabilityVisibilityChains is qualified on native
    * AGX3 (G15/G16/G17P) and stays off on AGX2 and HAL300 chips until
    * qualified on their hardware. */
   static const enum agx_chip vmm_chains_on[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(vmm_chains_on); ++i)
      assert(agx_chip_has_vmm_avail_vis_chains(vmm_chains_on[i]));

   static const enum agx_chip vmm_chains_off[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14X, AGX_CHIP_G15P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(vmm_chains_off); ++i)
      assert(!agx_chip_has_vmm_avail_vis_chains(vmm_chains_off[i]));

   /* VK_EXT_shader_atomic_float2 16-bit float atomics are qualified on native
    * AGX3 (G15/G16/G17P) and stay off on AGX2 and HAL300 chips until qualified
    * on their hardware. */
   static const enum agx_chip fp16_atomic_on[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fp16_atomic_on); ++i)
      assert(agx_chip_has_shader_atomic_float16(fp16_atomic_on[i]));

   static const enum agx_chip fp16_atomic_off[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14X, AGX_CHIP_G15P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fp16_atomic_off); ++i)
      assert(!agx_chip_has_shader_atomic_float16(fp16_atomic_off[i]));

   /* dynamicRenderingLocalReadDepthStencilAttachments is qualified on native
    * AGX3 (G15/G16/G17P) and stays off on AGX2 and HAL300 chips until
    * qualified on their hardware. */
   static const enum agx_chip lr_ds_on[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(lr_ds_on); ++i)
      assert(agx_chip_has_local_read_depth_stencil(lr_ds_on[i]));

   static const enum agx_chip lr_ds_off[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14X, AGX_CHIP_G15P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(lr_ds_off); ++i)
      assert(!agx_chip_has_local_read_depth_stencil(lr_ds_off[i]));

   /* cooperativeMatrixRobustBufferAccess is qualified on native AGX3
    * (G15/G16/G17P) and stays off on AGX2 (M1/M2) and HAL300 chips (M5, G18G)
    * until hardware-verified on their boards. */
   for (unsigned i = 0; i < ARRAY_SIZE(lr_ds_on); ++i)
      assert(agx_chip_has_cooperative_matrix_robust_buffer_access(lr_ds_on[i]));
   for (unsigned i = 0; i < ARRAY_SIZE(lr_ds_off); ++i)
      assert(!agx_chip_has_cooperative_matrix_robust_buffer_access(lr_ds_off[i]));

   /* Robust cooperative matrix SSBO lowering must stay off when pipeline
    * storage-buffer robustness (or nullDescriptor) is active without the
    * cooperativeMatrixRobustBufferAccess feature enabled, so ordinary robust
    * workloads keep packed/vectorized matrix loads. */
   const struct vk_pipeline_robustness_state rs_disabled = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .null_storage_buffer_descriptor = false,
   };
   const struct vk_pipeline_robustness_state rs_rba = {
      .storage_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .null_storage_buffer_descriptor = false,
   };
   const struct vk_pipeline_robustness_state rs_rba2 = {
      .storage_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      .null_storage_buffer_descriptor = true,
   };
   const struct vk_pipeline_robustness_state rs_null_only = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .null_storage_buffer_descriptor = true,
   };
   assert(!hk_cmat_robust_ssbo(false, &rs_disabled));
   assert(!hk_cmat_robust_ssbo(false, &rs_rba));
   assert(!hk_cmat_robust_ssbo(false, &rs_rba2));
   assert(!hk_cmat_robust_ssbo(false, &rs_null_only));
   assert(!hk_cmat_robust_ssbo(true, &rs_disabled));
   assert(hk_cmat_robust_ssbo(true, &rs_rba));
   assert(hk_cmat_robust_ssbo(true, &rs_rba2));
   assert(hk_cmat_robust_ssbo(true, &rs_null_only));

   /* VK_EXT_primitive_topology_list_restart::primitiveTopologyPatchListRestart
    * is enabled on native AGX3 (G15/G16/G17P) and stays off on AGX2 and
    * HAL300 chips until qualified on their hardware. */
   static const enum agx_chip patch_restart_on[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(patch_restart_on); ++i)
      assert(agx_chip_has_patch_list_restart(patch_restart_on[i]));

   static const enum agx_chip patch_restart_off[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14X, AGX_CHIP_G15P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(patch_restart_off); ++i)
      assert(!agx_chip_has_patch_list_restart(patch_restart_off[i]));

   puts("native feature defaults: ok");
   return 0;
}
