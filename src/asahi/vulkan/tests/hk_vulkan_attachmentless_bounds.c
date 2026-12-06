/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A pass without attachments at the device's largest framebuffer, as
 * vkd3d-proton records a D3D12 pass without render targets: render area
 * maxFramebufferWidth x maxFramebufferHeight, maxFramebufferLayers layers,
 * draws inside a 64x64 viewport that write no Layer. Borealis sizes such a
 * pass from its draws (hk_attachmentless_vdm_bounds()); a draw that is not
 * counted keeps the whole size, which on G17P is more than the kernel's
 * render target limits, and the device is lost.
 *
 * Cases, one pass each: one vertex draw; four identical vertex draws (the
 * repeats take the AGX3 fast direct draw); one mesh draw (when the device
 * has VK_EXT_mesh_shader). Every fragment adds one to a counter, which must
 * end at 64 * 64 per draw.
 *
 * Exit status 0 pass, 1 fail (wrong count or lost device), 2 setup error.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_attachmentless_bounds_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(r_ == VK_ERROR_DEVICE_LOST ? 1 : 2);                             \
      }                                                                        \
   } while (0)

#define SIZE 64

static VkDevice dev;
static VkShaderModule
module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   CHECK(vkCreateShaderModule(dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size, .pCode = code},
      NULL, &m));
   return m;
}

int
main(void)
{
   VkInstance inst;
   CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3}},
      NULL, &inst));
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   if (vkEnumeratePhysicalDevices(inst, &n, &pdev) < 0 || n == 0)
      return 2;
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   const VkPhysicalDeviceLimits *lim = &props.limits;

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &mesh_features};
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   const bool mesh = mesh_features.meshShader;
   printf("%s: %ux%ux%u framebuffer, mesh shaders %s\n", props.deviceName,
          lim->maxFramebufferWidth, lim->maxFramebufferHeight,
          lim->maxFramebufferLayers, mesh ? "yes" : "no");

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_enable = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .meshShader = true};
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = mesh ? &mesh_enable : NULL, .dynamicRendering = true};
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &v13, .bufferDeviceAddress = true};
   const char *ext = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   const float prio = 1;
   CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &v12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1, .pQueuePriorities = &prio},
      .enabledExtensionCount = mesh, .ppEnabledExtensionNames = &ext,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
         .fragmentStoresAndAtomics = true}},
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   /* The fragment shader adds to this counter through its address. */
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 64,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
      NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & host) != host))
      type++;
   if (type == mp.memoryTypeCount)
      return 2;
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &(VkMemoryAllocateFlagsInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT},
      .allocationSize = req.size, .memoryTypeIndex = type}, NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   volatile uint32_t *counter;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&counter));
   const VkDeviceAddress addr = vkGetBufferDeviceAddress(dev,
      &(VkBufferDeviceAddressInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf});

   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .size = 8}},
      NULL, &layout));
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &pool));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1}, &cmd));
   PFN_vkCmdDrawMeshTasksEXT draw_mesh = (PFN_vkCmdDrawMeshTasksEXT)
      vkGetDeviceProcAddr(dev, "vkCmdDrawMeshTasksEXT");

   const VkShaderModule frag = module(alb_frag, sizeof(alb_frag));
   const struct {
      const char *name;
      bool mesh;
      unsigned draws;
   } cases[] = {
      {"vertex", false, 1},
      {"vertex x4", false, 4},
      {"mesh", true, 1},
   };
   int result = 0;

   for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
      if (cases[c].mesh && !mesh) {
         printf("%-10s skipped\n", cases[c].name);
         continue;
      }

      VkPipelineShaderStageCreateInfo stages[2] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = cases[c].mesh ? VK_SHADER_STAGE_MESH_BIT_EXT
                                 : VK_SHADER_STAGE_VERTEX_BIT,
          .module = cases[c].mesh ? module(alb_mesh, sizeof(alb_mesh))
                                  : module(alb_vert, sizeof(alb_vert)),
          .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag,
          .pName = "main"},
      };
      const VkViewport vp = {0, 0, SIZE, SIZE, 0, 1};
      const VkRect2D sc = {{0, 0}, {SIZE, SIZE}};
      VkPipeline pipe;
      CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1,
         &(VkGraphicsPipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &(VkPipelineRenderingCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO},
            .stageCount = 2, .pStages = stages,
            .pVertexInputState = cases[c].mesh ? NULL :
               &(VkPipelineVertexInputStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
            .pInputAssemblyState = cases[c].mesh ? NULL :
               &(VkPipelineInputAssemblyStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                  .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
            .pViewportState = &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1, .pViewports = &vp,
               .scissorCount = 1, .pScissors = &sc},
            .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1},
            .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
            .layout = layout},
         NULL, &pipe));

      *counter = 0;
      CHECK(vkResetCommandBuffer(cmd, 0));
      CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      vkCmdBeginRendering(cmd, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0},
                        {lim->maxFramebufferWidth, lim->maxFramebufferHeight}},
         .layerCount = lim->maxFramebufferLayers});
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8, &addr);
      for (unsigned i = 0; i < cases[c].draws; ++i) {
         if (cases[c].mesh)
            draw_mesh(cmd, 1, 1, 1);
         else
            vkCmdDraw(cmd, 3, 1, 0, 0);
      }
      vkCmdEndRendering(cmd);
      CHECK(vkEndCommandBuffer(cmd));
      CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
         .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      const uint32_t expect = SIZE * SIZE * cases[c].draws;
      const bool ok = *counter == expect;
      printf("%-10s %u of %u fragments: %s\n", cases[c].name, *counter, expect,
             ok ? "PASS" : "FAIL");
      result |= !ok;
      vkDestroyPipeline(dev, pipe, NULL);
      vkDestroyShaderModule(dev, stages[0].module, NULL);
   }

   printf("%s\n", result ? "FAIL" : "PASS");
   return result;
}
