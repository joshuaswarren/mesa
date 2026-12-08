/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Pre-warmed VkPipelineCache blobs (offline warmers, Steam Fossilize,
 * DXVK/vkd3d-proton shader caches) are compiled without creating samplers or
 * image views, so border_emulation == 0 and min_lod_emulation == 0.
 *
 * When a subsequent instance enables border_emulation and/or min_lod_emulation
 * and imports that VkPipelineCache blob:
 *  1. Samplerless pipelines must hit the cache with 0 compiles.
 *  2. Sampling pipelines must eagerly promote on vkCreateGraphicsPipelines
 *     (0 draw-time compiles), render the exact custom border / minLod result,
 *     and cache the promoted twin in disk_cache.
 *  3. A later instance importing the exact same border=0 / min_lod=0
 *     VkPipelineCache blob with emulation enabled must hit the promoted twin
 *     in disk_cache with 0 pipeline-creation compiles and 0 draw-time compiles.
 *
 * Covers border_emulation, min_lod_emulation, and their 2x2 composition
 * ((0,0) -> (0,1) -> (1,1)).
 *
 * Usage: vulkan-emulation-pipeline-cache   Exit status 0 = pass.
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
#include "vulkan_compile_count.h"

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

static const float custom_border_rgb[3] = {0.1f, 0.8f, 0.9f};

struct run_cfg {
  bool enable_border_ext;
  bool enable_min_lod_ext;
  bool create_custom_border;
  bool create_min_lod_view;
  const void *cache_in;
  size_t cache_in_size;
  void **cache_out;
  size_t *cache_out_size;
  bool do_draw;
};

struct run_stats {
  unsigned nosamp_compiles;
  unsigned samp_pipe_compiles;
  unsigned draw_compiles;
  uint64_t hash;
  uint32_t centre;
  uint32_t corner;
};

static VkPhysicalDevice g_pdev;
static VkDevice g_dev;

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags flags) {
  VkPhysicalDeviceMemoryProperties m;
  vkGetPhysicalDeviceMemoryProperties(g_pdev, &m);
  for (uint32_t i = 0; i < m.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (m.memoryTypes[i].propertyFlags & flags) == flags)
      return i;
  fprintf(stderr, "no memory type\n");
  exit(2);
}

static VkDeviceMemory bind_image(VkImage img) {
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(g_dev, img, &mr);
  VkDeviceMemory mem;
  CHECK(vkAllocateMemory(g_dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)},
      NULL, &mem));
  CHECK(vkBindImageMemory(g_dev, img, mem, 0));
  return mem;
}

static VkImageView view_of(VkImage img, uint32_t levels, const void *pnext) {
  VkImageView view;
  CHECK(vkCreateImageView(g_dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .pNext = pnext,
      .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1}}, NULL,
      &view));
  return view;
}

static VkShaderModule module(const uint32_t *code, size_t size) {
  VkShaderModule m;
  CHECK(vkCreateShaderModule(g_dev, &(VkShaderModuleCreateInfo){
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

static bool has_extension(const char *name) {
  uint32_t n = 0;
  vkEnumerateDeviceExtensionProperties(g_pdev, NULL, &n, NULL);
  VkExtensionProperties *props = calloc(n, sizeof(*props));
  if (!props)
    exit(2);
  vkEnumerateDeviceExtensionProperties(g_pdev, NULL, &n, props);
  bool found = false;
  for (uint32_t i = 0; i < n; i++)
    found |= !strcmp(props[i].extensionName, name);
  free(props);
  return found;
}

static bool run_instance(const struct run_cfg *cfg, struct run_stats *st) {
  memset(st, 0, sizeof(*st));

  VkInstance inst;
  CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
          .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
          .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
  uint32_t n = 1;
  vkEnumeratePhysicalDevices(inst, &n, &g_pdev);

  if ((cfg->enable_border_ext &&
       !has_extension(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME)) ||
      (cfg->enable_min_lod_ext &&
       !has_extension(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME))) {
    vkDestroyInstance(inst, NULL);
    return false;
  }

  const char *exts[2];
  uint32_t ext_count = 0;
  VkPhysicalDeviceCustomBorderColorFeaturesEXT border_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
      .customBorderColors = VK_TRUE,
      .customBorderColorWithoutFormat = VK_TRUE,
  };
  VkPhysicalDeviceImageViewMinLodFeaturesEXT min_lod_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT,
      .minLod = VK_TRUE,
  };
  VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
      .synchronization2 = VK_TRUE,
  };
  void **pnext_tail = &vk13.pNext;
  if (cfg->enable_border_ext) {
    exts[ext_count++] = VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME;
    *pnext_tail = &border_feat;
    pnext_tail = &border_feat.pNext;
  }
  if (cfg->enable_min_lod_ext) {
    exts[ext_count++] = VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME;
    *pnext_tail = &min_lod_feat;
    pnext_tail = &min_lod_feat.pNext;
  }

  CHECK(vkCreateDevice(g_pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk13,
      .enabledExtensionCount = ext_count,
      .ppEnabledExtensionNames = exts,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
          .pQueuePriorities = (float[]){1}}}, NULL, &g_dev));
  VkQueue q;
  vkGetDeviceQueue(g_dev, 0, 0, &q);

  const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;

  /* Create sampler and/or minLod view BEFORE pipeline creation when requested,
   * so border_emulation / min_lod_emulation are already 1 while importing the
   * pre-warmed (0, 0) pipeline cache. */
  VkSampler sampler = VK_NULL_HANDLE;
  if (cfg->do_draw || cfg->create_custom_border) {
    VkSamplerCustomBorderColorCreateInfoEXT cb_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
        .customBorderColor.float32 = {
            custom_border_rgb[0], custom_border_rgb[1], custom_border_rgb[2],
            1.0f},
        .format = fmt,
    };
    CHECK(vkCreateSampler(g_dev, &(VkSamplerCreateInfo){
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = cfg->create_custom_border ? &cb_info : NULL,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = cfg->create_custom_border
                            ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                            : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = cfg->create_custom_border
                            ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                            : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = cfg->create_custom_border
                            ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                            : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .borderColor = cfg->create_custom_border
                           ? VK_BORDER_COLOR_FLOAT_CUSTOM_EXT
                           : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        .maxLod = cfg->create_min_lod_view ? VK_LOD_CLAMP_NONE : 0.0f},
        NULL, &sampler));
  }

  VkImage tex = VK_NULL_HANDLE, target = VK_NULL_HANDLE;
  VkDeviceMemory tex_mem = VK_NULL_HANDLE, target_mem = VK_NULL_HANDLE;
  VkImageView tex_view = VK_NULL_HANDLE, target_view = VK_NULL_HANDLE;
  const uint32_t tex_levels = cfg->create_min_lod_view ? LEVELS : 1;
  if (cfg->do_draw || cfg->create_min_lod_view) {
    CHECK(vkCreateImage(g_dev, &(VkImageCreateInfo){
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt, .extent = {4, 4, 1}, .mipLevels = tex_levels,
        .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        NULL, &tex));
    tex_mem = bind_image(tex);
    VkImageViewMinLodCreateInfoEXT ml_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
        .minLod = 1.0f,
    };
    tex_view = view_of(tex, tex_levels,
                       cfg->create_min_lod_view ? &ml_info : NULL);
  }

  VkPipelineCache cache;
  CHECK(vkCreatePipelineCache(g_dev, &(VkPipelineCacheCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = cfg->cache_in_size,
      .pInitialData = cfg->cache_in}, NULL, &cache));

  VkDescriptorSetLayout dsl;
  CHECK(vkCreateDescriptorSetLayout(g_dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){
          0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL}}, NULL, &dsl));
  VkPipelineLayout pl;
  CHECK(vkCreatePipelineLayout(g_dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl}, NULL, &pl));
  VkShaderModule vs = module(border_emulation_cache_vert,
                             sizeof(border_emulation_cache_vert));
  VkShaderModule fs = module(border_emulation_cache_frag,
                             sizeof(border_emulation_cache_frag));

  /* 1. Samplerless pipeline (VS-only, rasterizer discard). */
  struct compile_count cc;
  compile_count_begin(&cc);
  VkPipeline nosamp_pipe;
  CHECK(vkCreateGraphicsPipelines(g_dev, cache, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO},
      .stageCount = 1,
      .pStages = &(VkPipelineShaderStageCreateInfo){
          VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
          VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
          .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
          .rasterizerDiscardEnable = VK_TRUE,
          .lineWidth = 1},
      .layout = pl}, NULL, &nosamp_pipe));
  st->nosamp_compiles = compile_count_end(&cc);

  /* 2. Sampling graphics pipeline (VS + FS). */
  compile_count_begin(&cc);
  VkPipeline pipe;
  CHECK(vkCreateGraphicsPipelines(g_dev, cache, 1, &(VkGraphicsPipelineCreateInfo){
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
  st->samp_pipe_compiles = compile_count_end(&cc);

  if (cfg->cache_out && cfg->cache_out_size) {
    size_t sz = 0;
    CHECK(vkGetPipelineCacheData(g_dev, cache, &sz, NULL));
    void *buf = malloc(sz);
    if (!buf)
      exit(2);
    CHECK(vkGetPipelineCacheData(g_dev, cache, &sz, buf));
    *cfg->cache_out = buf;
    *cfg->cache_out_size = sz;
  }

  if (cfg->do_draw) {
    CHECK(vkCreateImage(g_dev, &(VkImageCreateInfo){
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &target));
    target_mem = bind_image(target);
    target_view = view_of(target, 1, NULL);

    VkDescriptorPool pool;
    CHECK(vkCreateDescriptorPool(g_dev, &(VkDescriptorPoolCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &(VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}}, NULL, &pool));
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(g_dev, &(VkDescriptorSetAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl},
        &set));
    vkUpdateDescriptorSets(g_dev, 1, &(VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &(VkDescriptorImageInfo){
            sampler, tex_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        0, NULL);

    VkBuffer rb;
    CHECK(vkCreateBuffer(g_dev, &(VkBufferCreateInfo){
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = W * H * 4,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &rb));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g_dev, rb, &mr);
    VkDeviceMemory rmem;
    CHECK(vkAllocateMemory(g_dev, &(VkMemoryAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
        .memoryTypeIndex = memory_type(mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)},
        NULL, &rmem));
    CHECK(vkBindBufferMemory(g_dev, rb, rmem, 0));

    VkCommandPool cp;
    CHECK(vkCreateCommandPool(g_dev, &(VkCommandPoolCreateInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &cp));
    VkCommandBuffer cb;
    CHECK(vkAllocateCommandBuffers(g_dev, &(VkCommandBufferAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cb));

    compile_count_begin(&cc);
    CHECK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    barrier(cb, tex, tex_levels, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    for (uint32_t l = 0; l < tex_levels; l++) {
      vkCmdClearColorImage(cb, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           &(VkClearColorValue){.float32 = {
                               level_colour[l][0], level_colour[l][1],
                               level_colour[l][2], 1.0f}}, 1,
                           &(VkImageSubresourceRange){
                               VK_IMAGE_ASPECT_COLOR_BIT, l, 1, 0, 1});
    }
    barrier(cb, tex, tex_levels, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    barrier(cb, target, 1, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    vkCmdBeginRendering(cb, &(VkRenderingInfo){
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1, .colorAttachmentCount = 1,
        .pColorAttachments = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = target_view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &set,
                            0, NULL);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    barrier(cb, target, 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    vkCmdCopyImageToBuffer(cb, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                           &(VkBufferImageCopy){
                               .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                               .imageExtent = {W, H, 1}});
    CHECK(vkEndCommandBuffer(cb));
    st->draw_compiles = compile_count_end(&cc);

    VkFence fence;
    CHECK(vkCreateFence(g_dev, &(VkFenceCreateInfo){
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
    CHECK(vkQueueSubmit(q, 1, &(VkSubmitInfo){
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
        .pCommandBuffers = &cb}, fence));
    CHECK(vkWaitForFences(g_dev, 1, &fence, VK_TRUE, UINT64_MAX));

    const uint32_t *px;
    CHECK(vkMapMemory(g_dev, rmem, 0, VK_WHOLE_SIZE, 0, (void **)&px));
    uint64_t h = 1469598103934665603ull;
    for (unsigned i = 0; i < W * H; i++)
      h = (h ^ px[i]) * 1099511628211ull;
    st->hash = h;
    st->centre = px[(H / 2) * W + W / 2];
    st->corner = px[4 * W + 4];
    vkUnmapMemory(g_dev, rmem);

    vkDestroyFence(g_dev, fence, NULL);
    vkDestroyCommandPool(g_dev, cp, NULL);
    vkDestroyBuffer(g_dev, rb, NULL);
    vkFreeMemory(g_dev, rmem, NULL);
    vkDestroyDescriptorPool(g_dev, pool, NULL);
    vkDestroyImageView(g_dev, target_view, NULL);
    vkDestroyImage(g_dev, target, NULL);
    vkFreeMemory(g_dev, target_mem, NULL);
  }

  if (tex_view)
    vkDestroyImageView(g_dev, tex_view, NULL);
  if (tex)
    vkDestroyImage(g_dev, tex, NULL);
  if (tex_mem)
    vkFreeMemory(g_dev, tex_mem, NULL);
  if (sampler)
    vkDestroySampler(g_dev, sampler, NULL);
  vkDestroyPipeline(g_dev, pipe, NULL);
  vkDestroyPipeline(g_dev, nosamp_pipe, NULL);
  vkDestroyPipelineCache(g_dev, cache, NULL);
  vkDestroyShaderModule(g_dev, vs, NULL);
  vkDestroyShaderModule(g_dev, fs, NULL);
  vkDestroyPipelineLayout(g_dev, pl, NULL);
  vkDestroyDescriptorSetLayout(g_dev, dsl, NULL);
  vkDestroyDevice(g_dev, NULL);
  vkDestroyInstance(inst, NULL);
  return true;
}

static bool near_rgb(uint32_t px, const float c[3]) {
  for (int i = 0; i < 3; i++) {
    const int want = (int)(c[i] * 255.0f + 0.5f);
    const int got = (px >> (8 * i)) & 0xff;
    if (abs(got - want) > 2)
      return false;
  }
  return true;
}

static void rm_rf(const char *dir) {
  char cmd[128];
  snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
  if (system(cmd) != 0)
    fprintf(stderr, "could not remove %s\n", dir);
}

static int test_border_scenario(void) {
  char dir[] = "/tmp/hk-emu-pcache-border-XXXXXX";
  if (!mkdtemp(dir)) {
    perror("mkdtemp");
    return 2;
  }

  /* Instance 1: offline warm with border_emulation == 0 and no disk cache. */
  setenv("MESA_SHADER_CACHE_DISABLE", "1", 1);
  void *warm_blob = NULL;
  size_t warm_size = 0;
  struct run_stats s1;
  if (!run_instance(&(struct run_cfg){
          .enable_border_ext = true,
          .cache_out = &warm_blob,
          .cache_out_size = &warm_size,
      }, &s1)) {
    rm_rf(dir);
    return 77;
  }

  /* Instance 2: empty disk cache, border_emulation == 1, imports border=0 blob. */
  unsetenv("MESA_SHADER_CACHE_DISABLE");
  setenv("MESA_SHADER_CACHE_DIR", dir, 1);
  struct run_stats s2;
  run_instance(&(struct run_cfg){
      .enable_border_ext = true,
      .create_custom_border = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s2);

  /* Instance 3: same disk cache, same border=0 blob, border_emulation == 1. */
  struct run_stats s3;
  run_instance(&(struct run_cfg){
      .enable_border_ext = true,
      .create_custom_border = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s3);

  free(warm_blob);
  rm_rf(dir);

  printf("border: warm=(nosamp %u, samp %u) run2=(nosamp %u, samp %u, draw %u) "
         "run3=(nosamp %u, samp %u, draw %u)\n",
         s1.nosamp_compiles, s1.samp_pipe_compiles,
         s2.nosamp_compiles, s2.samp_pipe_compiles, s2.draw_compiles,
         s3.nosamp_compiles, s3.samp_pipe_compiles, s3.draw_compiles);

  if (s2.nosamp_compiles != 0 || s3.nosamp_compiles != 0) {
    fprintf(stderr, "FAIL[border]: samplerless pipeline missed cache (%u, %u)\n",
            s2.nosamp_compiles, s3.nosamp_compiles);
    return 1;
  }
  if (s2.samp_pipe_compiles == 0) {
    fprintf(stderr, "FAIL[border]: run2 did not promote sampling pipeline\n");
    return 1;
  }
  if (s2.draw_compiles != 0 || s3.draw_compiles != 0) {
    fprintf(stderr, "FAIL[border]: draw-time compiles (%u, %u)\n",
            s2.draw_compiles, s3.draw_compiles);
    return 1;
  }
  if (s3.samp_pipe_compiles != 0) {
    fprintf(stderr, "FAIL[border]: run3 recompiled promoted twin (%u)\n",
            s3.samp_pipe_compiles);
    return 1;
  }
  if (!near_rgb(s2.centre, level_colour[0]) ||
      !near_rgb(s2.corner, custom_border_rgb) || s2.hash != s3.hash) {
    fprintf(stderr, "FAIL[border]: wrong pixels centre=%08x corner=%08x\n",
            s2.centre, s2.corner);
    return 1;
  }
  return 0;
}

static int test_min_lod_scenario(void) {
  char dir[] = "/tmp/hk-emu-pcache-minlod-XXXXXX";
  if (!mkdtemp(dir)) {
    perror("mkdtemp");
    return 2;
  }

  setenv("MESA_SHADER_CACHE_DISABLE", "1", 1);
  void *warm_blob = NULL;
  size_t warm_size = 0;
  struct run_stats s1;
  if (!run_instance(&(struct run_cfg){
          .enable_min_lod_ext = true,
          .cache_out = &warm_blob,
          .cache_out_size = &warm_size,
      }, &s1)) {
    rm_rf(dir);
    return 77;
  }

  unsetenv("MESA_SHADER_CACHE_DISABLE");
  setenv("MESA_SHADER_CACHE_DIR", dir, 1);
  struct run_stats s2;
  run_instance(&(struct run_cfg){
      .enable_min_lod_ext = true,
      .create_min_lod_view = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s2);

  struct run_stats s3;
  run_instance(&(struct run_cfg){
      .enable_min_lod_ext = true,
      .create_min_lod_view = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s3);

  free(warm_blob);
  rm_rf(dir);

  printf("min_lod: warm=(nosamp %u, samp %u) run2=(nosamp %u, samp %u, draw %u) "
         "run3=(nosamp %u, samp %u, draw %u)\n",
         s1.nosamp_compiles, s1.samp_pipe_compiles,
         s2.nosamp_compiles, s2.samp_pipe_compiles, s2.draw_compiles,
         s3.nosamp_compiles, s3.samp_pipe_compiles, s3.draw_compiles);

  if (s2.nosamp_compiles != 0 || s3.nosamp_compiles != 0) {
    fprintf(stderr, "FAIL[min_lod]: samplerless pipeline missed cache (%u, %u)\n",
            s2.nosamp_compiles, s3.nosamp_compiles);
    return 1;
  }
  if (s2.samp_pipe_compiles == 0) {
    fprintf(stderr, "FAIL[min_lod]: run2 did not promote sampling pipeline\n");
    return 1;
  }
  if (s2.draw_compiles != 0 || s3.draw_compiles != 0) {
    fprintf(stderr, "FAIL[min_lod]: draw-time compiles (%u, %u)\n",
            s2.draw_compiles, s3.draw_compiles);
    return 1;
  }
  if (s3.samp_pipe_compiles != 0) {
    fprintf(stderr, "FAIL[min_lod]: run3 recompiled promoted twin (%u)\n",
            s3.samp_pipe_compiles);
    return 1;
  }
  if (!near_rgb(s2.centre, level_colour[1]) ||
      !near_rgb(s2.corner, level_colour[1]) || s2.hash != s3.hash) {
    fprintf(stderr, "FAIL[min_lod]: wrong pixels centre=%08x corner=%08x\n",
            s2.centre, s2.corner);
    return 1;
  }
  return 0;
}

static int test_both_2x2_scenario(void) {
  char dir[] = "/tmp/hk-emu-pcache-both-XXXXXX";
  if (!mkdtemp(dir)) {
    perror("mkdtemp");
    return 2;
  }

  /* Instance 1: warm (border=0, min_lod=0) with both extensions enabled. */
  setenv("MESA_SHADER_CACHE_DISABLE", "1", 1);
  void *warm_blob = NULL;
  size_t warm_size = 0;
  struct run_stats s1;
  if (!run_instance(&(struct run_cfg){
          .enable_border_ext = true,
          .enable_min_lod_ext = true,
          .cache_out = &warm_blob,
          .cache_out_size = &warm_size,
      }, &s1)) {
    rm_rf(dir);
    return 77;
  }

  /* Instance 2 & 3: (border=0, min_lod=1) — promotes minLod only and hits
   * disk_cache on run 3 without border emulation mismatch. */
  unsetenv("MESA_SHADER_CACHE_DISABLE");
  setenv("MESA_SHADER_CACHE_DIR", dir, 1);
  struct run_stats s2, s3;
  run_instance(&(struct run_cfg){
      .enable_border_ext = true,
      .enable_min_lod_ext = true,
      .create_min_lod_view = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s2);
  run_instance(&(struct run_cfg){
      .enable_border_ext = true,
      .enable_min_lod_ext = true,
      .create_min_lod_view = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s3);

  /* Instance 4 & 5: (border=1, min_lod=1) — promotes both and hits disk_cache
   * on run 5 from the exact same (0, 0) warm blob. */
  struct run_stats s4, s5;
  run_instance(&(struct run_cfg){
      .enable_border_ext = true,
      .enable_min_lod_ext = true,
      .create_custom_border = true,
      .create_min_lod_view = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s4);
  run_instance(&(struct run_cfg){
      .enable_border_ext = true,
      .enable_min_lod_ext = true,
      .create_custom_border = true,
      .create_min_lod_view = true,
      .cache_in = warm_blob,
      .cache_in_size = warm_size,
      .do_draw = true,
  }, &s5);

  free(warm_blob);
  rm_rf(dir);

  printf("2x2: (0,1) r2=(ns %u, s %u, d %u) r3=(ns %u, s %u, d %u); "
         "(1,1) r4=(ns %u, s %u, d %u) r5=(ns %u, s %u, d %u)\n",
         s2.nosamp_compiles, s2.samp_pipe_compiles, s2.draw_compiles,
         s3.nosamp_compiles, s3.samp_pipe_compiles, s3.draw_compiles,
         s4.nosamp_compiles, s4.samp_pipe_compiles, s4.draw_compiles,
         s5.nosamp_compiles, s5.samp_pipe_compiles, s5.draw_compiles);

  if (s2.nosamp_compiles || s3.nosamp_compiles ||
      s4.nosamp_compiles || s5.nosamp_compiles) {
    fprintf(stderr, "FAIL[2x2]: samplerless pipeline missed cache\n");
    return 1;
  }
  if (s2.samp_pipe_compiles == 0 || s4.samp_pipe_compiles == 0) {
    fprintf(stderr, "FAIL[2x2]: expected eager promotion on r2/r4\n");
    return 1;
  }
  if (s3.samp_pipe_compiles != 0 || s5.samp_pipe_compiles != 0) {
    fprintf(stderr, "FAIL[2x2]: promoted twin missed disk_cache on r3=%u r5=%u\n",
            s3.samp_pipe_compiles, s5.samp_pipe_compiles);
    return 1;
  }
  if (s2.draw_compiles || s3.draw_compiles ||
      s4.draw_compiles || s5.draw_compiles) {
    fprintf(stderr, "FAIL[2x2]: unexpected draw-time compiles\n");
    return 1;
  }
  if (!near_rgb(s2.centre, level_colour[1]) || s2.hash != s3.hash) {
    fprintf(stderr, "FAIL[2x2]: (0,1) wrong pixels centre=%08x\n", s2.centre);
    return 1;
  }
  if (!near_rgb(s4.centre, level_colour[1]) ||
      !near_rgb(s4.corner, custom_border_rgb) || s4.hash != s5.hash) {
    fprintf(stderr, "FAIL[2x2]: (1,1) wrong pixels centre=%08x corner=%08x\n",
            s4.centre, s4.corner);
    return 1;
  }
  return 0;
}

int main(void) {
  setenv("hk_image_view_min_lod", "true", 1);
  compile_count_enable();

  int rc = test_border_scenario();
  if (rc != 0)
    return rc;

  rc = test_min_lod_scenario();
  if (rc != 0 && rc != 77)
    return rc;

  if (rc == 0) {
    rc = test_both_2x2_scenario();
    if (rc != 0)
      return rc;
  } else {
    printf("SKIP: no %s for min_lod/2x2 scenarios\n",
           VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME);
  }

  printf("PASS\n");
  return 0;
}
