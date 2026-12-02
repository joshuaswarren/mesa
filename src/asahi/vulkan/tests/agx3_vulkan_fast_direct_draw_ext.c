/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * End-to-end Vulkan drm-shim stream validation for AGX3 direct-draw fast path
 * extensions:
 *  1. Static depth_bias.enable shadow-style repeated draws (direct & indexed)
 *  2. Non-ordered merged/continued dynamic rendering passes (m5_continued_pass)
 *     and ordered continued passes (m5_ordered)
 *  3. Dynamic UBO offset updates (HK_ROOT_DIRTY_DYNBUF) with VS-only dynbuf,
 *     FS-disjoint dynbuf slot, and FS-dirty dynbuf/push fallback
 *  4. Combined VS push-constant + VS dynamic-UBO updates (simultaneous,
 *     dynbuf-after-push, push-after-dynbuf)
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "vulkan_dynamic_offset_draws_shaders.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      VkResult _r = (expr);                                                    \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s failed (%d) at line %d\n", #expr, (int)_r,        \
                 __LINE__);                                                    \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* GLSL 450 VS reading BOTH set=0 binding=0 dynamic UBO AND vec4 push_constant. */
static const uint32_t combo_rec_vert[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x0000004b, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000000,
   0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x00000036, 0x00000046,
   0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d,
   0x00000000, 0x00030005, 0x00000009, 0x00000070, 0x00060005, 0x0000000c,
   0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00030005, 0x00000015,
   0x00007978, 0x00030005, 0x0000001b, 0x00636552, 0x00050006, 0x0000001b,
   0x00000000, 0x74636572, 0x00000000, 0x00040006, 0x0000001b, 0x00000001,
   0x00006963, 0x00040006, 0x0000001b, 0x00000002, 0x00646170, 0x00030005,
   0x0000001c, 0x00000052, 0x00040006, 0x0000001c, 0x00000000, 0x00000072,
   0x00030005, 0x0000001e, 0x00000075, 0x00030005, 0x00000024, 0x00004350,
   0x00070006, 0x00000024, 0x00000000, 0x7366666f, 0x735f7465, 0x656c6163,
   0x00000000, 0x00030005, 0x00000026, 0x00006370, 0x00060005, 0x00000034,
   0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x00000034,
   0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x00000034,
   0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006,
   0x00000034, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e,
   0x00070006, 0x00000034, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369,
   0x0065636e, 0x00030005, 0x00000036, 0x00000000, 0x00030005, 0x00000046,
   0x00006963, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00040047,
   0x0000001a, 0x00000006, 0x00000010, 0x00050048, 0x0000001b, 0x00000000,
   0x00000023, 0x00000000, 0x00050048, 0x0000001b, 0x00000001, 0x00000023,
   0x00000010, 0x00050048, 0x0000001b, 0x00000002, 0x00000023, 0x00000020,
   0x00030047, 0x0000001c, 0x00000002, 0x00050048, 0x0000001c, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x0000001e, 0x00000021, 0x00000000,
   0x00040047, 0x0000001e, 0x00000022, 0x00000000, 0x00030047, 0x00000024,
   0x00000002, 0x00050048, 0x00000024, 0x00000000, 0x00000023, 0x00000000,
   0x00030047, 0x00000034, 0x00000002, 0x00050048, 0x00000034, 0x00000000,
   0x0000000b, 0x00000000, 0x00050048, 0x00000034, 0x00000001, 0x0000000b,
   0x00000001, 0x00050048, 0x00000034, 0x00000002, 0x0000000b, 0x00000003,
   0x00050048, 0x00000034, 0x00000003, 0x0000000b, 0x00000004, 0x00030047,
   0x00000046, 0x0000000e, 0x00040047, 0x00000046, 0x0000001e, 0x00000000,
   0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
   0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002,
   0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a,
   0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
   0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a,
   0x0000000e, 0x00000001, 0x00040017, 0x00000016, 0x00000006, 0x00000004,
   0x00040015, 0x00000017, 0x00000020, 0x00000000, 0x00040017, 0x00000018,
   0x00000017, 0x00000004, 0x0004002b, 0x00000017, 0x00000019, 0x00000002,
   0x0004001c, 0x0000001a, 0x00000016, 0x00000019, 0x0005001e, 0x0000001b,
   0x00000016, 0x00000018, 0x0000001a, 0x0003001e, 0x0000001c, 0x0000001b,
   0x00040020, 0x0000001d, 0x00000002, 0x0000001c, 0x0004003b, 0x0000001d,
   0x0000001e, 0x00000002, 0x0004002b, 0x0000000a, 0x0000001f, 0x00000000,
   0x00040020, 0x00000020, 0x00000002, 0x00000016, 0x0003001e, 0x00000024,
   0x00000016, 0x00040020, 0x00000025, 0x00000009, 0x00000024, 0x0004003b,
   0x00000025, 0x00000026, 0x00000009, 0x00040020, 0x00000027, 0x00000009,
   0x00000016, 0x0004002b, 0x00000017, 0x00000032, 0x00000001, 0x0004001c,
   0x00000033, 0x00000006, 0x00000032, 0x0006001e, 0x00000034, 0x00000016,
   0x00000006, 0x00000033, 0x00000033, 0x00040020, 0x00000035, 0x00000003,
   0x00000034, 0x0004003b, 0x00000035, 0x00000036, 0x00000003, 0x0004002b,
   0x00000006, 0x00000038, 0x40000000, 0x0004002b, 0x00000006, 0x0000003a,
   0x3f800000, 0x00040020, 0x0000003d, 0x00000009, 0x00000006, 0x00040020,
   0x00000043, 0x00000003, 0x00000016, 0x00040020, 0x00000045, 0x00000003,
   0x00000017, 0x0004003b, 0x00000045, 0x00000046, 0x00000003, 0x0004002b,
   0x00000017, 0x00000047, 0x00000000, 0x00040020, 0x00000048, 0x00000002,
   0x00000017, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
   0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007,
   0x0004003b, 0x00000008, 0x00000015, 0x00000007, 0x0004003d, 0x0000000a,
   0x0000000d, 0x0000000c, 0x000500c7, 0x0000000a, 0x0000000f, 0x0000000d,
   0x0000000e, 0x0004006f, 0x00000006, 0x00000010, 0x0000000f, 0x0004003d,
   0x0000000a, 0x00000011, 0x0000000c, 0x000500c3, 0x0000000a, 0x00000012,
   0x00000011, 0x0000000e, 0x0004006f, 0x00000006, 0x00000013, 0x00000012,
   0x00050050, 0x00000007, 0x00000014, 0x00000010, 0x00000013, 0x0003003e,
   0x00000009, 0x00000014, 0x00060041, 0x00000020, 0x00000021, 0x0000001e,
   0x0000001f, 0x0000001f, 0x0004003d, 0x00000016, 0x00000022, 0x00000021,
   0x0007004f, 0x00000007, 0x00000023, 0x00000022, 0x00000022, 0x00000000,
   0x00000001, 0x00050041, 0x00000027, 0x00000028, 0x00000026, 0x0000001f,
   0x0004003d, 0x00000016, 0x00000029, 0x00000028, 0x0007004f, 0x00000007,
   0x0000002a, 0x00000029, 0x00000029, 0x00000000, 0x00000001, 0x00050081,
   0x00000007, 0x0000002b, 0x00000023, 0x0000002a, 0x0004003d, 0x00000007,
   0x0000002c, 0x00000009, 0x00060041, 0x00000020, 0x0000002d, 0x0000001e,
   0x0000001f, 0x0000001f, 0x0004003d, 0x00000016, 0x0000002e, 0x0000002d,
   0x0007004f, 0x00000007, 0x0000002f, 0x0000002e, 0x0000002e, 0x00000002,
   0x00000003, 0x00050085, 0x00000007, 0x00000030, 0x0000002c, 0x0000002f,
   0x00050081, 0x00000007, 0x00000031, 0x0000002b, 0x00000030, 0x0003003e,
   0x00000015, 0x00000031, 0x0004003d, 0x00000007, 0x00000037, 0x00000015,
   0x0005008e, 0x00000007, 0x00000039, 0x00000037, 0x00000038, 0x00050050,
   0x00000007, 0x0000003b, 0x0000003a, 0x0000003a, 0x00050083, 0x00000007,
   0x0000003c, 0x00000039, 0x0000003b, 0x00060041, 0x0000003d, 0x0000003e,
   0x00000026, 0x0000001f, 0x00000019, 0x0004003d, 0x00000006, 0x0000003f,
   0x0000003e, 0x00050051, 0x00000006, 0x00000040, 0x0000003c, 0x00000000,
   0x00050051, 0x00000006, 0x00000041, 0x0000003c, 0x00000001, 0x00070050,
   0x00000016, 0x00000042, 0x00000040, 0x00000041, 0x0000003f, 0x0000003a,
   0x00050041, 0x00000043, 0x00000044, 0x00000036, 0x0000001f, 0x0003003e,
   0x00000044, 0x00000042, 0x00070041, 0x00000048, 0x00000049, 0x0000001e,
   0x0000001f, 0x0000000e, 0x00000047, 0x0004003d, 0x00000017, 0x0000004a,
   0x00000049, 0x0003003e, 0x00000046, 0x0000004a, 0x000100fd, 0x00010038,
};

static uint32_t
find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
              VkMemoryPropertyFlags req)
{
   for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
      if ((bits & (1u << i)) &&
          (mp->memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   fprintf(stderr, "No matching memory type (bits=0x%x req=0x%x)\n", bits, req);
   exit(1);
}

static VkShaderModule
make_shader(VkDevice dev, const uint32_t *code, size_t size)
{
   VkShaderModule mod;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &mod));
   return mod;
}

static VkPipeline
make_pipeline(VkDevice dev, VkPipelineLayout pl, VkShaderModule vsm,
              VkShaderModule fsm, VkFormat color_fmt, VkFormat depth_fmt,
              bool depth_bias_enable, bool depth_only)
{
   VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vsm,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fsm,
         .pName = "main",
      },
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .depthBiasEnable = depth_bias_enable ? VK_TRUE : VK_FALSE,
      .depthBiasConstantFactor = depth_bias_enable ? 1.5f : 0.0f,
      .depthBiasSlopeFactor = depth_bias_enable ? 2.0f : 0.0f,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
   };
   VkPipelineColorBlendAttachmentState att = {
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = depth_only ? 0 : 1,
      .pAttachments = depth_only ? NULL : &att,
   };
   VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
   };
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dyn_states,
   };
   VkPipelineRenderingCreateInfo rend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = depth_only ? 0 : 1,
      .pColorAttachmentFormats = depth_only ? NULL : &color_fmt,
      .depthAttachmentFormat = depth_fmt,
   };
   VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend,
      .stageCount = depth_only ? 1 : 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = pl,
   };
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe));
   return pipe;
}

static void
create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
           VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *buf_out,
           VkDeviceMemory *mem_out, void **map_out)
{
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = size,
         .usage = usage,
      },
      NULL, buf_out));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, *buf_out, &mr);
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex = find_mem_type(
            mp, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
      },
      NULL, mem_out));
   CHECK(vkBindBufferMemory(dev, *buf_out, *mem_out, 0));
   if (map_out)
      CHECK(vkMapMemory(dev, *mem_out, 0, size, 0, map_out));
}

int
main(void)
{
   VkInstance inst;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo = &(VkApplicationInfo){
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .apiVersion = VK_API_VERSION_1_3,
         },
      },
      NULL, &inst));

   uint32_t ndev = 1;
   VkPhysicalDevice pdev;
   CHECK(vkEnumeratePhysicalDevices(inst, &ndev, &pdev));
   if (!ndev) {
      fprintf(stderr, "No Vulkan physical device\n");
      return 1;
   }

   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);

   float prio = 1.0f;
   VkDevice dev;
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &(VkPhysicalDeviceVulkan13Features){
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .dynamicRendering = VK_TRUE,
            .synchronization2 = VK_TRUE,
         },
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = 0,
            .queueCount = 1,
            .pQueuePriorities = &prio,
         },
      },
      NULL, &dev));

   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const uint32_t W = 64, H = 64, STRIDE = 64;
   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT;

   VkImage color_img, depth_img;
   VkDeviceMemory color_mem, depth_mem;
   VkImageView color_view, depth_view;
   CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = color_fmt,
         .extent = {W, H, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      },
      NULL, &color_img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, color_img, &mr);
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex =
            find_mem_type(&mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
      },
      NULL, &color_mem));
   CHECK(vkBindImageMemory(dev, color_img, color_mem, 0));
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = color_img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = color_fmt,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      NULL, &color_view));

   CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = depth_fmt,
         .extent = {W, H, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      },
      NULL, &depth_img));
   vkGetImageMemoryRequirements(dev, depth_img, &mr);
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex =
            find_mem_type(&mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
      },
      NULL, &depth_mem));
   CHECK(vkBindImageMemory(dev, depth_img, depth_mem, 0));
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = depth_img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = depth_fmt,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
      },
      NULL, &depth_view));

   VkBuffer rec_buf, col_buf, idx_buf;
   VkDeviceMemory rec_mem, col_mem, idx_mem;
   void *rec_map = NULL, *col_map = NULL, *idx_map = NULL;
   create_buf(dev, &mp, 64 * STRIDE, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
              &rec_buf, &rec_mem, &rec_map);
   create_buf(dev, &mp, 64 * 16 + 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
              &col_buf, &col_mem, &col_map);
   create_buf(dev, &mp, 256, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
              &idx_buf, &idx_mem, &idx_map);
   memset(rec_map, 0, 64 * STRIDE);
   memset(col_map, 0, 64 * 16 + 256);
   static const uint16_t indices[6] = {0, 1, 2, 2, 1, 3};
   memcpy(idx_map, indices, sizeof(indices));

   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 3,
         .pBindings = (VkDescriptorSetLayoutBinding[]){
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
             VK_SHADER_STAGE_VERTEX_BIT},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
             VK_SHADER_STAGE_FRAGMENT_BIT},
            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
             VK_SHADER_STAGE_FRAGMENT_BIT},
         },
      },
      NULL, &dsl));
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = (VkDescriptorPoolSize[]){
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
         },
      },
      NULL, &dpool));
   VkDescriptorSet dset;
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &dset));
   vkUpdateDescriptorSets(
      dev, 3,
      (VkWriteDescriptorSet[]){
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .pBufferInfo = &(VkDescriptorBufferInfo){rec_buf, 0, STRIDE},
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &(VkDescriptorBufferInfo){col_buf, 0, 64 * 16},
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = 2,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .pBufferInfo = &(VkDescriptorBufferInfo){col_buf, 0, 64 * 16},
         },
      },
      0, NULL);

   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &(VkPushConstantRange){
            .stageFlags =
               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            .offset = 0,
            .size = 16,
         },
      },
      NULL, &pl));

   VkShaderModule v_dyn = make_shader(dev, dod_rec_vert, sizeof(dod_rec_vert));
   VkShaderModule v_combo =
      make_shader(dev, combo_rec_vert, sizeof(combo_rec_vert));
   VkShaderModule f_static =
      make_shader(dev, dod_static_frag, sizeof(dod_static_frag));
   VkShaderModule f_dyn = make_shader(dev, dod_dyn_frag, sizeof(dod_dyn_frag));
   VkShaderModule f_push =
      make_shader(dev, dod_push_frag, sizeof(dod_push_frag));

   VkPipeline p_dyn = make_pipeline(dev, pl, v_dyn, f_static, color_fmt,
                                    depth_fmt, false, false);
   VkPipeline p_shadow = make_pipeline(dev, pl, v_combo, f_static, color_fmt,
                                       depth_fmt, true, true);
   VkPipeline p_combo_bias = make_pipeline(dev, pl, v_combo, f_static,
                                           color_fmt, depth_fmt, true, false);
   VkPipeline p_fsdyn = make_pipeline(dev, pl, v_dyn, f_dyn, color_fmt,
                                      depth_fmt, false, false);
   VkPipeline p_fspush = make_pipeline(dev, pl, v_dyn, f_push, color_fmt,
                                       depth_fmt, false, false);

   VkCommandPool cp;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .queueFamilyIndex = 0,
      },
      NULL, &cp));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = cp,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      },
      &cmd));

   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
              .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
           }));

   VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
   VkRect2D sc = {{0, 0}, {W, H}};

   /* Pass 1: Depth-only shadow pass with static depth_bias.enable + combined
    * push constants and dynamic UBO offsets (both direct and indexed). */
   vkCmdBeginRendering(
      cmd,
      &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {W, H}},
         .layerCount = 1,
         .pDepthAttachment = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = depth_view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.depthStencil = {1.0f, 0}},
         },
      });
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_shadow);
   vkCmdSetViewport(cmd, 0, 1, &vp);
   vkCmdSetScissor(cmd, 0, 1, &sc);
   vkCmdBindIndexBuffer(cmd, idx_buf, 0, VK_INDEX_TYPE_UINT16);
   for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t offs[2] = {i * STRIDE, 0};
      const float pc[4] = {(float)i * 0.01f, 0.0f, 0.25f, 1.0f};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &dset, 2, offs);
      if (i % 2 == 0)
         vkCmdPushConstants(
            cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(pc), pc);
      if (i < 4)
         vkCmdDraw(cmd, 3, 1, 0, 0);
      else
         vkCmdDrawIndexed(cmd, 6, 1, 0, 0, 0);
   }
   vkCmdEndRendering(cmd);

   /* Pass 2: Main color+depth pass with dynamic UBO updates + combined
    * push/dynbuf with static depth_bias.enable. */
   const VkRenderingInfo color_depth_clear = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = color_view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      .pDepthAttachment = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = depth_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.depthStencil = {1.0f, 0}},
      },
   };
   const VkRenderingInfo color_depth_load = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = color_view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      .pDepthAttachment = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = depth_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };

   vkCmdBeginRendering(cmd, &color_depth_clear);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
   vkCmdSetViewport(cmd, 0, 1, &vp);
   vkCmdSetScissor(cmd, 0, 1, &sc);
   for (uint32_t i = 0; i < 6; ++i) {
      const uint32_t offs[2] = {i * STRIDE, 0};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &dset, 2, offs);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   /* Alternating single-sided updates on the same pipeline (dynbuf-only ->
    * push-only -> dynbuf-only -> push-only) to verify fast->ioto_bytes stays
    * synchronized across partial reloc patches. */
   for (uint32_t i = 0; i < 4; ++i) {
      if ((i & 1u) == 0) {
         const uint32_t offs[2] = {(i + 14) * STRIDE, 0};
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                                 &dset, 2, offs);
      } else {
         const float pc[4] = {(float)(i + 10) * 0.02f, 0.03f, 0.75f, 1.0f};
         vkCmdPushConstants(
            cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(pc), pc);
      }
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdEndRendering(cmd);

   /* Pass 3: Non-ordered continued render pass (m5_continued_pass = true,
    * m5_ordered = false): repeated draws with combined push + dynbuf + bias. */
   vkCmdBeginRendering(cmd, &color_depth_load);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_combo_bias);
   vkCmdSetViewport(cmd, 0, 1, &vp);
   vkCmdSetScissor(cmd, 0, 1, &sc);
   for (uint32_t i = 0; i < 6; ++i) {
      const uint32_t offs[2] = {(i + 8) * STRIDE, 0};
      const float pc[4] = {(float)i * 0.02f, 0.01f, 0.5f, 1.0f};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &dset, 2, offs);
      vkCmdPushConstants(
         cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
         sizeof(pc), pc);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   /* Alternating single-sided updates on the same pipeline (dynbuf-only ->
    * push-only -> dynbuf-only -> push-only) to verify fast->ioto_bytes stays
    * synchronized across partial reloc patches. */
   for (uint32_t i = 0; i < 4; ++i) {
      if ((i & 1u) == 0) {
         const uint32_t offs[2] = {(i + 14) * STRIDE, 0};
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                                 &dset, 2, offs);
      } else {
         const float pc[4] = {(float)(i + 10) * 0.02f, 0.03f, 0.75f, 1.0f};
         vkCmdPushConstants(
            cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(pc), pc);
      }
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdEndRendering(cmd);

   /* Pass 4: Ordered continued pass (m5_ordered = true) via ALL_GRAPHICS
    * barrier; exercises fallback out of fast path and FS-dynbuf / FS-push
    * interactions cleanly. */
   vkCmdPipelineBarrier2(
      cmd,
      &(VkDependencyInfo){
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &(VkMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
            .dstAccessMask =
               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         },
      });
   vkCmdBeginRendering(cmd, &color_depth_load);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_fsdyn);
   vkCmdSetViewport(cmd, 0, 1, &vp);
   vkCmdSetScissor(cmd, 0, 1, &sc);
   for (uint32_t i = 0; i < 4; ++i) {
      /* Alternate fixed slot-1 (disjoint) and moving slot-1 (FS-dirty). */
      const uint32_t offs[2] = {i * STRIDE, (i >= 2 ? 64u : 0u)};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &dset, 2, offs);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_fspush);
   for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t offs[2] = {(i + 16) * STRIDE, 0};
      const uint32_t pc[4] = {i, 0, 0, 0};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &dset, 2, offs);
      vkCmdPushConstants(
         cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
         sizeof(pc), pc);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   /* Alternating single-sided updates on the same pipeline (dynbuf-only ->
    * push-only -> dynbuf-only -> push-only) to verify fast->ioto_bytes stays
    * synchronized across partial reloc patches. */
   for (uint32_t i = 0; i < 4; ++i) {
      if ((i & 1u) == 0) {
         const uint32_t offs[2] = {(i + 14) * STRIDE, 0};
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                                 &dset, 2, offs);
      } else {
         const float pc[4] = {(float)(i + 10) * 0.02f, 0.03f, 0.75f, 1.0f};
         vkCmdPushConstants(
            cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(pc), pc);
      }
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdEndRendering(cmd);

   CHECK(vkEndCommandBuffer(cmd));
   CHECK(vkQueueSubmit(
      queue, 1,
      &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      },
      VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   vkDestroyCommandPool(dev, cp, NULL);
   vkDestroyPipeline(dev, p_fspush, NULL);
   vkDestroyPipeline(dev, p_fsdyn, NULL);
   vkDestroyPipeline(dev, p_combo_bias, NULL);
   vkDestroyPipeline(dev, p_shadow, NULL);
   vkDestroyPipeline(dev, p_dyn, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyShaderModule(dev, f_push, NULL);
   vkDestroyShaderModule(dev, f_dyn, NULL);
   vkDestroyShaderModule(dev, f_static, NULL);
   vkDestroyShaderModule(dev, v_combo, NULL);
   vkDestroyShaderModule(dev, v_dyn, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyDescriptorSetLayout(dev, dsl, NULL);
   vkDestroyBuffer(dev, idx_buf, NULL);
   vkFreeMemory(dev, idx_mem, NULL);
   vkDestroyBuffer(dev, col_buf, NULL);
   vkFreeMemory(dev, col_mem, NULL);
   vkDestroyBuffer(dev, rec_buf, NULL);
   vkFreeMemory(dev, rec_mem, NULL);
   vkDestroyImageView(dev, depth_view, NULL);
   vkDestroyImage(dev, depth_img, NULL);
   vkFreeMemory(dev, depth_mem, NULL);
   vkDestroyImageView(dev, color_view, NULL);
   vkDestroyImage(dev, color_img, NULL);
   vkFreeMemory(dev, color_mem, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   return 0;
}
