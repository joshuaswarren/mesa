/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Record-then-update regression test for lazy custom-border and
 * VK_EXT_image_view_min_lod emulation with UPDATE_AFTER_BIND sampled
 * descriptors:
 *
 * 1. Custom border: create pipeline and record a draw against an
 *    UPDATE_AFTER_BIND combined-image-sampler bound to an ordinary
 *    CLAMP_TO_EDGE sampler, before any custom-border sampler exists. Then
 *    create the device's first custom-border sampler, update the descriptor
 *    set, submit the original command buffer without re-recording, and verify
 *    both the interior texture colour and the custom border colour.
 * 2. Image-view minLod: in a fresh instance (with hk_image_view_min_lod=true),
 *    record a draw against an UPDATE_AFTER_BIND combined-image-sampler bound
 *    to a 3-level view with minLod 0, before any minLod > base view exists.
 *    Then create the device's first minLod 1.0 view, update the descriptor
 *    set, submit the original command buffer without re-recording, and verify
 *    level 1 is sampled instead of level 0.
 *
 * Usage: vulkan-uab-emulation   Exit status 0 = pass, 77 = skip.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "vulkan_border_emulation_cache_shaders.h"

#define CHECK(call)                                                            \
  do {                                                                         \
    VkResult r = (call);                                                       \
    if (r != VK_SUCCESS) {                                                     \
      fprintf(stderr, "%s: %d\n", #call, r);                                   \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

#define W 256
#define H 256
#define LEVELS 3

static const float level_colour[LEVELS][3] = {
  {0.2f, 0.6f, 0.3f},
  {0.9f, 0.1f, 0.8f},
  {0.1f, 0.3f, 0.9f},
};

static uint32_t memory_type(VkPhysicalDevice pdev, uint32_t bits,
                            VkMemoryPropertyFlags flags) {
  VkPhysicalDeviceMemoryProperties m;
  vkGetPhysicalDeviceMemoryProperties(pdev, &m);
  for (uint32_t i = 0; i < m.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (m.memoryTypes[i].propertyFlags & flags) == flags)
      return i;
  fprintf(stderr, "no memory type\n");
  exit(2);
}

static VkDeviceMemory bind_image(VkPhysicalDevice pdev, VkDevice dev,
                                 VkImage img) {
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(dev, img, &mr);
  VkDeviceMemory mem;
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(pdev, mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)},
      NULL, &mem));
  CHECK(vkBindImageMemory(dev, img, mem, 0));
  return mem;
}

static VkImageView view_of(VkDevice dev, VkImage img, uint32_t levels,
                           const void *pnext) {
  VkImageView view;
  CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .pNext = pnext,
      .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1}}, NULL,
      &view));
  return view;
}

static VkShaderModule make_module(VkDevice dev, const uint32_t *code,
                                  size_t size) {
  VkShaderModule m;
  CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size,
      .pCode = code}, NULL, &m));
  return m;
}

static void barrier(VkCommandBuffer cb, VkImage img, uint32_t levels,
                    VkImageLayout from, VkImageLayout to,
                    VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
                    VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access) {
  vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &(VkImageMemoryBarrier2){
          .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
          .srcStageMask = src, .srcAccessMask = src_access,
          .dstStageMask = dst, .dstAccessMask = dst_access,
          .oldLayout = from, .newLayout = to, .image = img,
          .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1}}});
}

static bool has_extension(VkPhysicalDevice pdev, const char *name) {
  uint32_t n = 0;
  vkEnumerateDeviceExtensionProperties(pdev, NULL, &n, NULL);
  VkExtensionProperties *props = calloc(n, sizeof(*props));
  if (!props)
    exit(2);
  vkEnumerateDeviceExtensionProperties(pdev, NULL, &n, props);
  bool found = false;
  for (uint32_t i = 0; i < n && !found; i++)
    found = strcmp(props[i].extensionName, name) == 0;
  free(props);
  return found;
}

static bool near_rgb(uint32_t px, float r, float g, float b) {
  const float c[3] = {r, g, b};
  for (int i = 0; i < 3; i++) {
    const int want = (int)(c[i] * 255.0f + 0.5f);
    const int got = (px >> (8 * i)) & 0xff;
    if (abs(got - want) > 2)
      return false;
  }
  return true;
}

static bool run_case(bool test_min_lod, uint32_t *centre, uint32_t *corner) {
  if (test_min_lod)
    setenv("hk_image_view_min_lod", "true", 1);
  else
    unsetenv("hk_image_view_min_lod");

  VkInstance inst;
  CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
          .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
          .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
  uint32_t n = 1;
  VkPhysicalDevice pdev;
  vkEnumeratePhysicalDevices(inst, &n, &pdev);

  VkPhysicalDeviceVulkan12Features feat12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
  };
  VkPhysicalDeviceFeatures2 feat2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &feat12,
  };
  vkGetPhysicalDeviceFeatures2(pdev, &feat2);
  if (!feat12.descriptorBindingSampledImageUpdateAfterBind) {
    vkDestroyInstance(inst, NULL);
    return false;
  }

  const char *exts[2];
  uint32_t ext_count = 0;
  if (test_min_lod) {
    if (!has_extension(pdev, VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME)) {
      vkDestroyInstance(inst, NULL);
      return false;
    }
    exts[ext_count++] = VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME;
  } else {
    if (!has_extension(pdev, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME)) {
      vkDestroyInstance(inst, NULL);
      return false;
    }
    exts[ext_count++] = VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME;
  }

  VkPhysicalDeviceCustomBorderColorFeaturesEXT border_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
      .customBorderColors = VK_TRUE,
      .customBorderColorWithoutFormat = VK_TRUE,
  };
  VkPhysicalDeviceImageViewMinLodFeaturesEXT min_lod_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT,
      .minLod = VK_TRUE,
  };
  VkPhysicalDeviceVulkan12Features en12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = test_min_lod ? (void *)&min_lod_feat : (void *)&border_feat,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
  };
  VkPhysicalDeviceVulkan13Features en13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &en12,
      .dynamicRendering = VK_TRUE,
      .synchronization2 = VK_TRUE,
  };

  VkDevice dev;
  CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &en13,
      .enabledExtensionCount = ext_count,
      .ppEnabledExtensionNames = exts,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
          .pQueuePriorities = (float[]){1}}}, NULL, &dev));
  VkQueue q;
  vkGetDeviceQueue(dev, 0, 0, &q);

  const VkDescriptorBindingFlags bflags =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
  VkDescriptorSetLayout dsl;
  CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &(VkDescriptorSetLayoutBindingFlagsCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
          .bindingCount = 1, .pBindingFlags = &bflags},
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){
          0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL}}, NULL, &dsl));

  VkPipelineLayout pl;
  CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl}, NULL, &pl));
  VkShaderModule vs = make_module(dev, border_emulation_cache_vert,
                                  sizeof(border_emulation_cache_vert));
  VkShaderModule fs = make_module(dev, border_emulation_cache_frag,
                                  sizeof(border_emulation_cache_frag));
  const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
  VkPipeline pipe;
  CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
          .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt},
      .stageCount = 2,
      .pStages = (VkPipelineShaderStageCreateInfo[]){
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", NULL}},
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
          .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
          .viewportCount = 1, .pViewports = &(VkViewport){0, 0, W, H, 0, 1},
          .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {W, H}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
          .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
          .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
          .attachmentCount = 1,
          .pAttachments = &(VkPipelineColorBlendAttachmentState){
              .colorWriteMask = 0xf}},
      .layout = pl}, NULL, &pipe));

  const uint32_t levels = test_min_lod ? LEVELS : 1;
  VkImage tex, target;
  CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt, .extent = {test_min_lod ? 16 : 4, test_min_lod ? 16 : 4, 1},
      .mipLevels = levels, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT},
      NULL, &tex));
  CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &target));
  VkDeviceMemory tex_mem = bind_image(pdev, dev, tex);
  VkDeviceMemory target_mem = bind_image(pdev, dev, target);
  VkImageView init_view = view_of(dev, tex, levels, NULL);
  VkImageView target_view = view_of(dev, target, 1, NULL);

  /* Ordinary initial sampler: no custom border, maxLod covers all levels. */
  VkSampler init_sampler;
  CHECK(vkCreateSampler(dev, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = (float)levels}, NULL, &init_sampler));

  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 1, .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}}, NULL, &pool));
  VkDescriptorSet set;
  CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl},
      &set));
  vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &(VkDescriptorImageInfo){
          init_sampler, init_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
      0, NULL);

  VkBuffer rb;
  CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = W * H * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &rb));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, rb, &mr);
  VkDeviceMemory rmem;
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(pdev, mr.memoryTypeBits,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}, NULL, &rmem));
  CHECK(vkBindBufferMemory(dev, rb, rmem, 0));

  /* Record and finish the command buffer BEFORE creating the first
   * custom-border sampler or minLod > base view. */
  VkCommandPool cp;
  CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &cp));
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .commandBufferCount = 1}, &cb));
  CHECK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
  barrier(cb, tex, levels, VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          VK_PIPELINE_STAGE_2_NONE, 0,
          VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
  for (uint32_t l = 0; l < levels; l++) {
    vkCmdClearColorImage(cb, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        &(VkClearColorValue){.float32 = {
            level_colour[l][0], level_colour[l][1], level_colour[l][2], 1.0f}},
        1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, l, 1, 0, 1});
  }
  barrier(cb, tex, levels, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
          VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
  barrier(cb, target, 1, VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          VK_PIPELINE_STAGE_2_NONE, 0,
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
  vkCmdBeginRendering(cb, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}}, .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
          .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
          .imageView = target_view,
          .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
          .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                          &set, 0, NULL);
  vkCmdDraw(cb, 3, 1, 0, 0);
  vkCmdEndRendering(cb);
  barrier(cb, target, 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
          VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
  vkCmdCopyImageToBuffer(cb, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb,
      1, &(VkBufferImageCopy){
          .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
          .imageExtent = {W, H, 1}});
  CHECK(vkEndCommandBuffer(cb));

  /* Now create the device's first custom-border sampler or minLod=1.0 view
   * and update the already-bound UAB descriptor before submitting cb. */
  VkSampler late_sampler = VK_NULL_HANDLE;
  VkImageView late_view = VK_NULL_HANDLE;
  if (test_min_lod) {
    late_view = view_of(dev, tex, levels, &(VkImageViewMinLodCreateInfoEXT){
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
        .minLod = 1.0f});
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &(VkDescriptorImageInfo){
            init_sampler, late_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        0, NULL);
  } else {
    CHECK(vkCreateSampler(dev, &(VkSamplerCreateInfo){
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = &(VkSamplerCustomBorderColorCreateInfoEXT){
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
            .customBorderColor.float32 = {0.9f, 0.1f, 0.8f, 1.0f},
            .format = fmt},
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, .maxLod = 0}, NULL,
        &late_sampler));
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &(VkDescriptorImageInfo){
            late_sampler, init_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        0, NULL);
  }

  VkFence fence;
  CHECK(vkCreateFence(dev, &(VkFenceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
  CHECK(vkQueueSubmit(q, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
      .pCommandBuffers = &cb}, fence));
  CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

  const uint32_t *px;
  CHECK(vkMapMemory(dev, rmem, 0, VK_WHOLE_SIZE, 0, (void **)&px));
  *centre = px[(H / 2) * W + W / 2];
  *corner = px[4 * W + 4];
  vkUnmapMemory(dev, rmem);

  vkDestroyFence(dev, fence, NULL);
  vkDestroyCommandPool(dev, cp, NULL);
  vkDestroyBuffer(dev, rb, NULL);
  vkFreeMemory(dev, rmem, NULL);
  vkDestroyDescriptorPool(dev, pool, NULL);
  if (late_view)
    vkDestroyImageView(dev, late_view, NULL);
  if (late_sampler)
    vkDestroySampler(dev, late_sampler, NULL);
  vkDestroyImageView(dev, init_view, NULL);
  vkDestroyImageView(dev, target_view, NULL);
  vkDestroyImage(dev, tex, NULL);
  vkDestroyImage(dev, target, NULL);
  vkFreeMemory(dev, tex_mem, NULL);
  vkFreeMemory(dev, target_mem, NULL);
  vkDestroySampler(dev, init_sampler, NULL);
  vkDestroyPipeline(dev, pipe, NULL);
  vkDestroyShaderModule(dev, vs, NULL);
  vkDestroyShaderModule(dev, fs, NULL);
  vkDestroyPipelineLayout(dev, pl, NULL);
  vkDestroyDescriptorSetLayout(dev, dsl, NULL);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
  return true;
}

int main(void) {
  char dir[] = "/tmp/hk-uab-emulation-XXXXXX";
  if (!mkdtemp(dir)) {
    perror("mkdtemp");
    return 2;
  }
  setenv("MESA_SHADER_CACHE_DIR", dir, 1);
  unsetenv("MESA_SHADER_CACHE_DISABLE");

  uint32_t centre = 0, corner = 0;
  bool ran_any = false;

  if (run_case(false, &centre, &corner)) {
    ran_any = true;
    printf("uab custom border: centre=%08x corner=%08x\n", centre, corner);
    if (!near_rgb(centre, 0.2f, 0.6f, 0.3f) ||
        !near_rgb(corner, 0.9f, 0.1f, 0.8f)) {
      fprintf(stderr, "FAIL: UAB custom border not emulated\n");
      return 1;
    }
  }

  if (run_case(true, &centre, &corner)) {
    ran_any = true;
    printf("uab minLod: centre=%08x corner=%08x\n", centre, corner);
    if (!near_rgb(centre, level_colour[1][0], level_colour[1][1],
                  level_colour[1][2])) {
      fprintf(stderr, "FAIL: UAB minLod=1.0 not emulated (got %08x)\n", centre);
      return 1;
    }
  }

  char cmd[96];
  snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
  if (system(cmd) != 0)
    fprintf(stderr, "could not remove %s\n", dir);

  if (!ran_any)
    return 77;
  printf("PASS\n");
  return 0;
}
