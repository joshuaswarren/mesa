/* SPDX-License-Identifier: MIT
 * A geometry pass that needs more geometry heap than a slot holds must lose
 * the device, not drop its draws without a word (hk_queue_reset_heap(),
 * hk_check_status()).
 *
 * An indirect draw of points through a pass-through geometry shader: the GS
 * setup allocates the vertex shader's outputs for every point from the heap
 * (poly_heap_try_alloc_offs()). 1024 points fit and must render; 32M points
 * keep at least 16 bytes each, 512 MiB, more than a 128 MiB slot (and far
 * from wrapping the 32-bit size), and the fence wait must then report
 * VK_ERROR_DEVICE_LOST. The overflowing draw writes nothing, so the
 * GPU never runs on unallocated memory. Needs the GPU.
 *
 * --tess runs the same check through the tessellator's per-patch reservations
 * (poly_heap_alloc_points(), the single-add path of poly_heap_try_alloc_offs()):
 * triangle patches at level 20 in point mode each reserve 331 domain points
 * (2648 bytes) but only 331 indices (1324 bytes). 341 patches fit; 65536
 * patches keep their indices and setup within a 128 MiB slot (about 95 MB)
 * while their points (about 174 MB) do not, so the points overflow it.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_heap_overflow_shaders.h"

#define CK(x)                                                                  \
   do {                                                                        \
      VkResult r_ = (x);                                                       \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "line %d: %s = %d\n", __LINE__, #x, r_);              \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

static VkDevice dev;
static VkPhysicalDevice pd;

static uint32_t
mem_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   fprintf(stderr, "no memory type\n");
   exit(2);
}

static VkDeviceMemory
bind(VkMemoryRequirements mr, VkMemoryPropertyFlags flags)
{
   VkDeviceMemory mem;
   CK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mem_type(mr.memoryTypeBits, flags)}, NULL, &mem));
   return mem;
}

static VkShaderModule
module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   CK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size, .pCode = code}, NULL, &m));
   return m;
}

int
main(int argc, char **argv)
{
   bool fit_only = argc == 2 && !strcmp(argv[1], "--fit-only");
   bool tess = argc == 2 && !strcmp(argv[1], "--tess");
   if (argc != 1 && !fit_only && !tess)
      return 2;
   VkInstance inst;
   CK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
   uint32_t n = 1;
   VkResult enumerate = vkEnumeratePhysicalDevices(inst, &n, &pd);
   if (!n || (enumerate != VK_SUCCESS && enumerate != VK_INCOMPLETE))
      return 2;
   float prio = 1;
   CK(vkCreateDevice(pd, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan13Features){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
         .dynamicRendering = VK_TRUE},
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1, .pQueuePriorities = &prio},
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
         .geometryShader = VK_TRUE, .tessellationShader = VK_TRUE,
         .shaderTessellationAndGeometryPointSize = VK_TRUE}},
      NULL, &dev));
   VkQueue q;
   vkGetDeviceQueue(dev, 0, 0, &q);

   /* 1x1 colour target. */
   VkImage img;
   CK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {1, 1, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, img, &mr);
   CK(vkBindImageMemory(dev, img, bind(mr, 0), 0));
   VkImageView view;
   CK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, &view));

   /* Indirect commands: [0] 1024 points or 341 patches, [1] 32M points or
    * 65536 patches. */
   VkBuffer ind;
   CK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 2 * sizeof(VkDrawIndirectCommand) + 4,
      .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &ind));
   vkGetBufferMemoryRequirements(dev, ind, &mr);
   VkDeviceMemory ind_mem = bind(mr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CK(vkBindBufferMemory(dev, ind, ind_mem, 0));
   VkDrawIndirectCommand *cmds;
   CK(vkMapMemory(dev, ind_mem, 0, VK_WHOLE_SIZE, 0, (void **)&cmds));
   cmds[0] = (VkDrawIndirectCommand){.vertexCount = tess ? 341 * 3 : 1024,
                                     .instanceCount = 1, .firstVertex = 1};
   cmds[1] = (VkDrawIndirectCommand){.vertexCount = tess ? 65536 * 3 : 32u << 20,
                                     .instanceCount = 1};

   uint32_t *pixel = (uint32_t *)&cmds[2];
   *pixel = 0;

   VkPipelineLayout layout;
   CK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}, NULL, &layout));
   const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineShaderStageCreateInfo gs_stages[] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
       VK_SHADER_STAGE_VERTEX_BIT, module(ho_vert, sizeof(ho_vert)), "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
       VK_SHADER_STAGE_GEOMETRY_BIT, module(ho_geom, sizeof(ho_geom)), "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
       VK_SHADER_STAGE_FRAGMENT_BIT, module(ho_frag, sizeof(ho_frag)), "main"},
   };
   const VkPipelineShaderStageCreateInfo tess_stages[] = {
      gs_stages[0],
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
       VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, module(ho_tesc, sizeof(ho_tesc)), "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
       VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, module(ho_tese, sizeof(ho_tese)), "main"},
      gs_stages[2],
   };
   VkPipeline pipe;
   CK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt},
      .stageCount = tess ? 4 : 3, .pStages = tess ? tess_stages : gs_stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = tess ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
                          : VK_PRIMITIVE_TOPOLOGY_POINT_LIST},
      .pTessellationState = &(VkPipelineTessellationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
         .patchControlPoints = 3},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .pViewports = &(VkViewport){0, 0, 1, 1, 0, 1},
         .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {1, 1}}},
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
      .layout = layout}, NULL, &pipe));

   VkCommandPool pool;
   CK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

   VkResult results[2];
   for (unsigned i = 0; i < 2; ++i) {
      VkCommandBuffer cb;
      CK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool, .commandBufferCount = 1}, &cb));
      CK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      VkImageMemoryBarrier image_barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .image = img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1, &image_barrier);
      vkCmdBeginRendering(cb, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {1, 1}}, .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdDrawIndirect(cb, ind, i * sizeof(VkDrawIndirectCommand), 1, 0);
      vkCmdEndRendering(cb);
      if (i == 0) {
         image_barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
         image_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
         image_barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
         image_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
         vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &image_barrier);
         vkCmdCopyImageToBuffer(cb, img, image_barrier.newLayout, ind, 1,
            &(VkBufferImageCopy){.bufferOffset = 2 * sizeof(*cmds),
               .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
               .imageExtent = {1, 1, 1}});
         VkMemoryBarrier host = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
         vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 1, &host, 0, NULL, 0, NULL);
      }
      CK(vkEndCommandBuffer(cb));
      VkFence fence;
      CK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
                       NULL, &fence));
      VkResult r = vkQueueSubmit(q, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
         .pCommandBuffers = &cb}, fence);
      results[i] = r == VK_SUCCESS ? vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ull) : r;
      if (i == 0 && (results[0] != VK_SUCCESS || *pixel != UINT32_MAX)) {
         fprintf(stderr, "fitting draw returned %d, pixel %#x (expected white)\n",
                 results[0], *pixel);
         return 1;
      }
      if (fit_only) {
         puts("fitting draw: white RGBA8 pixel");
         return 0;
      }
      printf("%s draw (%u %s): %d\n", i ? "overflowing" : "fitting",
             tess ? cmds[i].vertexCount / 3 : cmds[i].vertexCount,
             tess ? "patches" : "points", results[i]);
   }

   const bool ok = results[0] == VK_SUCCESS &&
                   results[1] == VK_ERROR_DEVICE_LOST;
   printf("hk_vulkan_heap_overflow: %s\n", ok ? "OK" : "FAIL");
   return !ok;
}
