/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * One blended full-screen triangle with several viewports bound. Each case
 * blends (1, 1, 1, 0.25) with SRC_ALPHA / ONE_MINUS_SRC_ALPHA over a target
 * cleared to (0, 0, 1, 1), so a pixel the triangle covers once reads
 * (0.25, 0.25, 1) and one it was rasterized into N times reads
 * (1 - 0.75^N, 1 - 0.75^N, 1). The viewport the triangle may reach covers
 * the target; every other one is 1x1 at the origin with a 65535x65535
 * scissor, as Lichii sets the 16 viewports for Mario Kart World.
 *
 *   one        1 viewport, no viewport index
 *   two        2 viewports, no viewport index
 *   sixteen    16 viewports, no viewport index
 *   index      16 viewports, the shader writes index 1, viewport 1 covers
 *              the target
 *   elsewhere  16 viewports, the shader writes index 1, viewport 0 covers the
 *              target: nothing may change outside viewport 1's pixel
 *
 * each into B10G11R11_UFLOAT (no alpha) and R16G16B16A16_SFLOAT. Every pixel
 * is checked.
 *
 *   hk-vulkan-multi-viewport-blend
 *
 * Exit 0 = PASS, 1 = FAIL. */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_multi_viewport_blend_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      VkResult r_ = (x);                                                       \
      if (r_ != VK_SUCCESS) {                                                  \
         printf("FAIL: %s = %d (line %d)\n", #x, r_, __LINE__);                \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define W             64
#define H             64
#define MAX_VIEWPORTS 16

struct push {
   float color[4];
   int32_t viewport;
};

struct test_case {
   const char *name;
   unsigned viewports;
   bool index;      /* the shader writes viewport index 1 */
   unsigned covers; /* the viewport that covers the target */
   bool drawn;      /* whether the triangle reaches the target */
};

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static uint32_t qfam;

static uint32_t
mem_type(uint32_t bits, VkMemoryPropertyFlags want)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(phys, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & want) == want)
         return i;
   }
   printf("FAIL: no memory type\n");
   exit(1);
}

static float
half_to_float(uint16_t h)
{
   const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
   const float v =
      e ? ldexpf(1.0f + m / 1024.0f, e - 15) : ldexpf(m / 1024.0f, -14);
   return (h & 0x8000) ? -v : v;
}

/* An unsigned float field with `mbits` mantissa bits and a 5-bit exponent. */
static float
ufloat(uint32_t v, unsigned mbits)
{
   const uint32_t e = v >> mbits, m = v & ((1u << mbits) - 1);
   if (!e)
      return ldexpf((float)m / (1u << mbits), -14);
   return ldexpf(1.0f + (float)m / (1u << mbits), (int)e - 15);
}

static void
read_pixel(VkFormat format, const void *data, unsigned x, unsigned y,
           float rgb[3])
{
   if (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
      const uint32_t v = ((const uint32_t *)data)[y * W + x];
      rgb[0] = ufloat(v & 0x7ff, 6);
      rgb[1] = ufloat((v >> 11) & 0x7ff, 6);
      rgb[2] = ufloat(v >> 22, 5);
   } else {
      const uint16_t *h = (const uint16_t *)data + (y * W + x) * 4;
      for (unsigned c = 0; c < 3; c++)
         rgb[c] = half_to_float(h[c]);
   }
}

static bool
run(VkFormat format, const char *format_name, const struct test_case *tc)
{
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImage img;
   CHECK(vkCreateImage(dev, &ici, NULL, &img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, img, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mem_type(mr.memoryTypeBits, 0),
   };
   VkDeviceMemory imem;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &imem));
   CHECK(vkBindImageMemory(dev, img, imem, 0));

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &ivci, NULL, &view));

   const VkDeviceSize texel =
      format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ? 4 : 8;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = W * H * texel,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &buf));
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   mai.allocationSize = mr.size;
   mai.memoryTypeIndex =
      mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VkDeviceMemory bmem;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &bmem));
   CHECK(vkBindBufferMemory(dev, buf, bmem, 0));

   VkAttachmentDescription att = {
      .format = format,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
   };
   VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ref,
   };
   /* The copy after the pass reads what the pass stored. */
   VkSubpassDependency dep = {
      .srcSubpass = 0,
      .dstSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
      .subpassCount = 1,
      .pSubpasses = &sub,
      .dependencyCount = 1,
      .pDependencies = &dep,
   };
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp,
      .attachmentCount = 1,
      .pAttachments = &view,
      .width = W,
      .height = H,
      .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));

   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = tc->index ? sizeof(mvb_index_vert) : sizeof(mvb_vert),
      .pCode = tc->index ? mvb_index_vert : mvb_vert,
   };
   VkShaderModule vs, fs;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &vs));
   smci.codeSize = sizeof(mvb_frag);
   smci.pCode = mvb_frag;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &fs));

   VkPushConstantRange range = {
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
      sizeof(struct push)};
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

   VkViewport vps[MAX_VIEWPORTS];
   VkRect2D scs[MAX_VIEWPORTS];
   for (unsigned i = 0; i < MAX_VIEWPORTS; i++) {
      vps[i] = (VkViewport){0, 1, 1, -1, 0, 1};
      scs[i] = (VkRect2D){{0, 0}, {65535, 65535}};
   }
   vps[tc->covers] = (VkViewport){0, H, W, -(float)H, 0, 1};
   scs[tc->covers] = (VkRect2D){{0, 0}, {W, H}};

   VkPipelineShaderStageCreateInfo stages[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
       VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
       VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", NULL},
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = tc->viewports,
      .pViewports = vps,
      .scissorCount = tc->viewports,
      .pScissors = scs,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = {
      .blendEnable = VK_TRUE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = 0xf,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cba,
   };
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = pl,
      .renderPass = rp,
   };
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = qfam,
   };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));
   VkClearValue clear = {.color = {.float32 = {0, 0, 1, 1}}};
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp,
      .framebuffer = fb,
      .renderArea = {{0, 0}, {W, H}},
      .clearValueCount = 1,
      .pClearValues = &clear,
   };
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   const struct push pc = {{1, 1, 1, 0.25f}, 1};
   vkCmdPushConstants(cmd, pl, range.stageFlags, 0, sizeof(pc), &pc);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);
   VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1},
   };
   vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf,
                          1, &copy);
   VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0,
                        NULL);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   void *data;
   CHECK(vkMapMemory(dev, bmem, 0, VK_WHOLE_SIZE, 0, &data));
   /* Pixel (0, 0) is viewport 1's when it does not cover the target. */
   const float want_drawn[3] = {0.25f, 0.25f, 1.0f};
   const float want_clear[3] = {0.0f, 0.0f, 1.0f};
   const float *want = tc->drawn ? want_drawn : want_clear;
   unsigned bad = 0;
   float first[3] = {0};
   unsigned fx = 0, fy = 0;
   for (unsigned y = 0; y < H; y++) {
      for (unsigned x = 0; x < W; x++) {
         if (!tc->drawn && x == 0 && y == 0)
            continue;
         float rgb[3];
         read_pixel(format, data, x, y, rgb);
         bool ok = true;
         for (unsigned c = 0; c < 3; c++)
            ok &= fabsf(rgb[c] - want[c]) < 0.01f;
         if (!ok) {
            if (!bad) {
               memcpy(first, rgb, sizeof(first));
               fx = x;
               fy = y;
            }
            bad++;
         }
      }
   }
   vkUnmapMemory(dev, bmem);
   if (bad) {
      printf("FAIL: %-24s %-10s %u of %u pixels wrong, (%u, %u) = "
             "(%.4f, %.4f, %.4f), want (%.2f, %.2f, %.2f)\n",
             format_name, tc->name, bad, W * H - (tc->drawn ? 0 : 1), fx, fy,
             first[0], first[1], first[2], want[0], want[1], want[2]);
   } else {
      printf("ok:   %-24s %s\n", format_name, tc->name);
   }

   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs, NULL);
   vkDestroyFramebuffer(dev, fb, NULL);
   vkDestroyRenderPass(dev, rp, NULL);
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, bmem, NULL);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, imem, NULL);
   return bad == 0;
}

int
main(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   VkInstanceCreateInfo ii = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance inst;
   CHECK(vkCreateInstance(&ii, NULL, &inst));
   uint32_t n = 1;
   vkEnumeratePhysicalDevices(inst, &n, &phys);
   if (!n) {
      printf("FAIL: no device\n");
      return 1;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(phys, &props);
   printf("device: %s\n", props.deviceName);

   VkPhysicalDeviceVulkan12Features have12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
   VkPhysicalDeviceFeatures2 have = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &have12,
   };
   vkGetPhysicalDeviceFeatures2(phys, &have);
   if (!have.features.multiViewport || !have12.shaderOutputViewportIndex ||
       props.limits.maxViewports < MAX_VIEWPORTS) {
      printf("SKIP: needs multiViewport, shaderOutputViewportIndex and %u "
             "viewports\n",
             MAX_VIEWPORTS);
      return 0;
   }

   uint32_t qn = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, NULL);
   VkQueueFamilyProperties qf[16];
   if (qn > 16)
      qn = 16;
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qf);
   for (qfam = 0; qfam < qn; qfam++) {
      if (qf[qfam].queueFlags & VK_QUEUE_GRAPHICS_BIT)
         break;
   }
   const float prio = 1;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qfam,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .shaderOutputViewportIndex = VK_TRUE,
   };
   VkPhysicalDeviceFeatures feats = {.multiViewport = VK_TRUE};
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .pEnabledFeatures = &feats,
   };
   CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, qfam, 0, &queue);

   static const struct test_case cases[] = {
      {"one", 1, false, 0, true},        {"two", 2, false, 0, true},
      {"sixteen", 16, false, 0, true},   {"index", 16, true, 1, true},
      {"elsewhere", 16, true, 0, false},
   };
   static const struct {
      VkFormat format;
      const char *name;
   } formats[] = {
      {VK_FORMAT_B10G11R11_UFLOAT_PACK32, "B10G11R11_UFLOAT_PACK32"},
      {VK_FORMAT_R16G16B16A16_SFLOAT, "R16G16B16A16_SFLOAT"},
   };
   bool pass = true;
   for (unsigned f = 0; f < sizeof(formats) / sizeof(formats[0]); f++) {
      for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); c++)
         pass &= run(formats[f].format, formats[f].name, &cases[c]);
   }
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   printf("%s\n", pass ? "PASS" : "FAIL");
   return pass ? 0 : 1;
}
