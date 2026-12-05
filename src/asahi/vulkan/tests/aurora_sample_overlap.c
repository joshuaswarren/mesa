/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Texture samples in flight together must each return their own texel.
 *
 * A fragment shader issues 24 texture samples back to back and only then
 * reads the results. Each sample reads one texel, chosen by a hash of the
 * pixel, whose value the shader recomputes, so every result is checked on its
 * own. Some bindings hold a large texture read at random texels (slow: cache
 * misses, optionally a 16x anisotropic filter), the others a 4x4 texture
 * (fast), so results of very different latency are outstanding together, in
 * both orders.
 *
 * On AGX3 the compiler returns such a run on fewer scoreboard slots than it
 * has samples: two results share a slot, a consumer of either waits for the
 * slot, and that wait must cover both. A sample past the last free slot waits
 * for an earlier pair and reuses its staging. A wait that covers only one of
 * the pair reads the other's register early, and reusing staging early gives
 * a sample another one's coordinates; both show here as wrong texels. (A
 * binding read through the anisotropic filter holds one colour, so there
 * only the binding is checked, not the coordinate.)
 *
 * The Asahi compiler's scheduler moves each sample next to its consumer, and
 * then no two overlap, so the test adds nosched to AGX_MESA_DEBUG unless
 * the variable already names it. Other drivers ignore the variable.
 *
 * Six shader variants (explicit level 0, implicit level, explicit gradients;
 * results checked in issue order or reversed) times nine texture layouts.
 *
 *   aurora-sample-overlap [--frames N] [--size N] [--big N] [--inject]
 *
 * --frames N  frames per variant and layout (default 40)
 * --size N    render target width and height (default 1024)
 * --big N     large texture width and height, a power of two up to 4096
 *             (default 2048)
 * --inject    the shader reports pixel (7,5) as wrong; the test must fail
 *
 * Exit status 0 = every sample of every pixel correct, 1 = wrong results,
 * 2 = setup failure.
 */
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "aurora_sample_overlap_shaders.h"

#define CHECK(call)                                                           \
   do {                                                                       \
      VkResult r_ = (call);                                                   \
      if (r_ != VK_SUCCESS) {                                                 \
         fprintf(stderr, "%s: %d\n", #call, (int)r_);                         \
         exit(2);                                                             \
      }                                                                       \
   } while (0)

#define NTEX     16
#define NSAMPLES 24
#define SMALL    4

/* Which bindings hold the large texture, and which of those the plain one
 * read through the anisotropic sampler. In a run, sample i shares a slot with
 * sample i + 7 on AGX3C, so 007f and 3f80 put a slow and a fast sample on
 * every shared slot, in either order. */
static const struct layout {
   uint16_t slow, plain;
} layouts[] = {
   {0xffff, 0},      {0x007f, 0},      {0x3f80, 0},
   {0x5555, 0},      {0xaaaa, 0},      {0x0000, 0},
   {0xffff, 0xffff}, {0x007f, 0x007f}, {0x3f80, 0x3f80},
};
#define NLAYOUTS (sizeof(layouts) / sizeof(layouts[0]))

static const char *const kind_names[] = {
   "level 0", "implicit level", "gradients",
};
#define NKINDS 3

struct push {
   uint32_t seed, slow, plain, bigm, smallm, inject;
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cmd;

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties m;
   vkGetPhysicalDeviceMemoryProperties(pdev, &m);
   for (uint32_t i = 0; i < m.memoryTypeCount; i++)
      if ((bits & (1u << i)) &&
          (m.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   fprintf(stderr, "no memory type\n");
   exit(2);
}

static VkBuffer
host_buffer(VkDeviceSize size, VkBufferUsageFlags usage, void **map)
{
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = size,
                           .usage = usage},
                        NULL, &buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex =
            memory_type(mr.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)},
      NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, map));
   return buf;
}

static VkImageView
image(uint32_t size, VkFormat format, VkImageUsageFlags usage, VkImage *img)
{
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = format,
                          .extent = {size, size, 1},
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = usage},
                       NULL, img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, *img, &mr);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex = memory_type(mr.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)},
      NULL, &mem));
   CHECK(vkBindImageMemory(dev, *img, mem, 0));
   VkImageView view;
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = *img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = format,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
      NULL, &view));
   return view;
}

static void
begin(void)
{
   CHECK(vkResetCommandBuffer(cmd, 0));
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
              .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}));
}

static void
submit_and_wait(void)
{
   CHECK(vkEndCommandBuffer(cmd));
   CHECK(vkQueueSubmit(queue, 1,
                       &(VkSubmitInfo){
                          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cmd},
                       VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
}

/* A size x size RGBA8 texture holding the texels in `staging`. */
static VkImageView
texture(uint32_t size, VkBuffer staging)
{
   VkImage img;
   VkImageView view =
      image(size, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &img);
   VkImageMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   begin();
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &barrier);
   vkCmdCopyBufferToImage(
      cmd, staging, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
      &(VkBufferImageCopy){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {size, size, 1}});
   barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
   barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0,
                        NULL, 1, &barrier);
   submit_and_wait();
   return view;
}

/* Texel (x, y) of binding `bind` holds its own position and the binding;
 * a plain texture holds one colour and the binding. The fragment shader's
 * check() expects exactly this. */
static void
fill(uint8_t *p, uint32_t size, unsigned bind, bool plain)
{
   for (uint32_t y = 0; y < size; y++) {
      for (uint32_t x = 0; x < size; x++, p += 4) {
         p[0] = plain ? 37 : x & 255;
         p[1] = plain ? 91 : ((x >> 8) & 15) | (((y >> 8) & 15) << 4);
         p[2] = plain ? 173 : y & 255;
         p[3] = 4 + 8 * bind;
      }
   }
}

static VkShaderModule
shader(const uint32_t *code, size_t size)
{
   VkShaderModule module;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code},
      NULL, &module));
   return module;
}

static VkPipeline
pipeline(VkShaderModule vert, VkShaderModule frag, VkPipelineLayout layout,
         VkRenderPass pass, uint32_t size, uint32_t kind, VkBool32 rev)
{
   const struct {
      uint32_t kind;
      VkBool32 rev;
   } spec = {kind, rev};
   const VkSpecializationMapEntry entries[] = {
      {0, 0, sizeof(uint32_t)},
      {1, sizeof(uint32_t), sizeof(VkBool32)},
   };
   const VkSpecializationInfo spec_info = {
      .mapEntryCount = 2,
      .pMapEntries = entries,
      .dataSize = sizeof(spec),
      .pData = &spec,
   };
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 2,
         .pStages =
            (VkPipelineShaderStageCreateInfo[]){
               {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = vert,
                .pName = "main"},
               {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = frag,
                .pName = "main",
                .pSpecializationInfo = &spec_info}},
         .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
         .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
         .pViewportState =
            &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .pViewports =
                  &(VkViewport){0, 0, (float)size, (float)size, 0, 1},
               .scissorCount = 1,
               .pScissors = &(VkRect2D){{0, 0}, {size, size}}},
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .polygonMode = VK_POLYGON_MODE_FILL,
               .cullMode = VK_CULL_MODE_NONE,
               .lineWidth = 1.0f},
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments =
                  &(VkPipelineColorBlendAttachmentState){
                     .colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                       VK_COLOR_COMPONENT_G_BIT}},
         .layout = layout,
         .renderPass = pass},
      NULL, &pipe));
   return pipe;
}

static uint32_t
number(const char *arg, const char *value)
{
   char *end;
   errno = 0;
   const unsigned long long n = value ? strtoull(value, &end, 0) : 0;
   if (!value || value[0] < '0' || value[0] > '9' || *end || errno || !n ||
       n > (1u << 20)) {
      fprintf(stderr, "%s needs a number from 1 to %u\n", arg, 1u << 20);
      exit(2);
   }
   return n;
}

/* Whether a debug variable names `flag`, as Mesa splits it. */
static bool
has_debug_flag(const char *debug, const char *flag)
{
   const size_t len = strlen(flag);
   while (debug && *debug) {
      const size_t n = strcspn(debug, ", \n");
      if (n == len && !strncmp(debug, flag, len))
         return true;
      debug += n + (debug[n] ? 1 : 0);
   }
   return false;
}

int
main(int argc, char **argv)
{
   uint32_t frames = 40, size = 1024, big = 2048, inject = 0;
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--frames"))
         frames = number(argv[i], argv[i + 1]), i++;
      else if (!strcmp(argv[i], "--size"))
         size = number(argv[i], argv[i + 1]), i++;
      else if (!strcmp(argv[i], "--big"))
         big = number(argv[i], argv[i + 1]), i++;
      else if (!strcmp(argv[i], "--inject"))
         inject = 1;
      else {
         fprintf(stderr,
                 "usage: %s [--frames N] [--size N] [--big N] [--inject]\n",
                 argv[0]);
         return 2;
      }
   }
   /* The texel code holds 12 bits of x and of y, the pixel hash 13 of x. */
   if (big < SMALL || big > 4096 || (big & (big - 1)) || size < 16 ||
       size > 8192) {
      fprintf(stderr, "--big: a power of two, %d to 4096; --size: 16 to 8192\n",
              SMALL);
      return 2;
   }

   /* See the top of the file. Before the driver is loaded. */
   const char *debug = getenv("AGX_MESA_DEBUG");
   if (!has_debug_flag(debug, "nosched")) {
      const size_t len = (debug ? strlen(debug) : 0) + sizeof(",nosched");
      char *value = malloc(len);
      if (!value) {
         fprintf(stderr, "out of memory\n");
         return 2;
      }
      snprintf(value, len, "%s%snosched", debug ? debug : "",
               debug && debug[0] ? "," : "");
      if (setenv("AGX_MESA_DEBUG", value, 1)) {
         perror("setenv AGX_MESA_DEBUG");
         return 2;
      }
      free(value);
   }

   VkInstance inst;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .pApplicationName = "aurora-sample-overlap",
               .apiVersion = VK_API_VERSION_1_1}},
      NULL, &inst));
   uint32_t count = 1;
   VkResult r = vkEnumeratePhysicalDevices(inst, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !count) {
      fprintf(stderr, "no Vulkan device\n");
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   VkPhysicalDeviceFeatures feats;
   vkGetPhysicalDeviceFeatures(pdev, &feats);
   printf("device: %s\n", props.deviceName);
   if (size > props.limits.maxFramebufferWidth ||
       size > props.limits.maxFramebufferHeight ||
       size > props.limits.maxViewportDimensions[0] ||
       size > props.limits.maxViewportDimensions[1] ||
       big > props.limits.maxImageDimension2D) {
      fprintf(stderr, "--size or --big is past this device's limits\n");
      return 2;
   }

   uint32_t nfam = 16, fam = UINT32_MAX;
   VkQueueFamilyProperties fams[16];
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nfam, fams);
   for (uint32_t i = 0; i < nfam && fam == UINT32_MAX; i++)
      if (fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
         fam = i;
   if (fam == UINT32_MAX) {
      fprintf(stderr, "no graphics queue\n");
      return 2;
   }
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = fam,
               .queueCount = 1,
               .pQueuePriorities = &(float){1.0f}},
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .samplerAnisotropy = feats.samplerAnisotropy}},
      NULL, &dev));
   vkGetDeviceQueue(dev, fam, 0, &queue);
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = fam},
      NULL, &pool));
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1},
      &cmd));

   /* Per binding: a large and a 4x4 position-coded texture and a large
    * plain one. */
   void *staging_map;
   VkBuffer staging = host_buffer((VkDeviceSize)big * big * 4,
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  &staging_map);
   VkImageView tex_big[NTEX], tex_small[NTEX], tex_plain[NTEX];
   for (unsigned i = 0; i < NTEX; i++) {
      fill(staging_map, big, i, false);
      tex_big[i] = texture(big, staging);
      fill(staging_map, SMALL, i, false);
      tex_small[i] = texture(SMALL, staging);
      fill(staging_map, big, i, true);
      tex_plain[i] = texture(big, staging);
   }

   VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = VK_LOD_CLAMP_NONE,
   };
   VkSampler nearest, aniso;
   CHECK(vkCreateSampler(dev, &sampler_info, NULL, &nearest));
   sampler_info.magFilter = sampler_info.minFilter = VK_FILTER_LINEAR;
   sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
   sampler_info.anisotropyEnable = feats.samplerAnisotropy;
   sampler_info.maxAnisotropy = feats.samplerAnisotropy ? 16.0f : 1.0f;
   CHECK(vkCreateSampler(dev, &sampler_info, NULL, &aniso));

   /* x = one bit per wrong sample, y = what the first wrong one returned. */
   const VkFormat target_format = VK_FORMAT_R32G32_UINT;
   VkImage target;
   VkImageView target_view =
      image(size, target_format,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            &target);
   void *readback_map;
   VkBuffer readback = host_buffer((VkDeviceSize)size * size * 8,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   &readback_map);
   VkRenderPass pass;
   CHECK(vkCreateRenderPass(
      dev,
      &(VkRenderPassCreateInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 1,
         .pAttachments =
            &(VkAttachmentDescription){
               .format = target_format,
               .samples = VK_SAMPLE_COUNT_1_BIT,
               .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
               .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
               .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
               .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
               .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
         .subpassCount = 1,
         .pSubpasses =
            &(VkSubpassDescription){
               .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
               .colorAttachmentCount = 1,
               .pColorAttachments =
                  &(VkAttachmentReference){
                     0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}},
         /* The copy to the readback buffer follows the pass. */
         .dependencyCount = 1,
         .pDependencies =
            &(VkSubpassDependency){
               .srcSubpass = 0,
               .dstSubpass = VK_SUBPASS_EXTERNAL,
               .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
               .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT}},
      NULL, &pass));
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(
      dev,
      &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass,
         .attachmentCount = 1,
         .pAttachments = &target_view,
         .width = size,
         .height = size,
         .layers = 1},
      NULL, &fb));

   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings =
            &(VkDescriptorSetLayoutBinding){
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .descriptorCount = NTEX,
               .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT}},
      NULL, &set_layout));
   VkDescriptorPool desc_pool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = NLAYOUTS,
         .poolSizeCount = 1,
         .pPoolSizes =
            &(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                    NTEX * NLAYOUTS}},
      NULL, &desc_pool));
   VkDescriptorSet sets[NLAYOUTS];
   for (unsigned l = 0; l < NLAYOUTS; l++) {
      CHECK(vkAllocateDescriptorSets(
         dev,
         &(VkDescriptorSetAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = desc_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &set_layout},
         &sets[l]));
      VkDescriptorImageInfo infos[NTEX];
      for (unsigned i = 0; i < NTEX; i++) {
         const bool slow = (layouts[l].slow >> i) & 1;
         const bool plain = slow && ((layouts[l].plain >> i) & 1);
         infos[i] = (VkDescriptorImageInfo){
            .sampler = plain ? aniso : nearest,
            .imageView = plain  ? tex_plain[i]
                         : slow ? tex_big[i]
                                : tex_small[i],
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         };
      }
      vkUpdateDescriptorSets(
         dev, 1,
         &(VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = sets[l],
            .dstBinding = 0,
            .descriptorCount = NTEX,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = infos},
         0, NULL);
   }

   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(struct push)}},
      NULL, &layout));
   VkShaderModule vert =
      shader(sample_overlap_vert, sizeof(sample_overlap_vert));
   VkShaderModule frag =
      shader(sample_overlap_frag, sizeof(sample_overlap_frag));

   uint64_t total_wrong = 0;
   uint32_t seed = 1;
   for (unsigned kind = 0; kind < NKINDS; kind++) {
      for (unsigned rev = 0; rev < 2; rev++) {
         VkPipeline pipe = pipeline(vert, frag, layout, pass, size, kind, rev);
         uint64_t wrong = 0, per_sample[NSAMPLES] = {0};
         unsigned shown = 0;
         for (unsigned l = 0; l < NLAYOUTS; l++) {
            for (uint32_t f = 0; f < frames; f++, seed++) {
               begin();
               /* A pixel the shader did not write reads as wrong. */
               vkCmdBeginRenderPass(
                  cmd,
                  &(VkRenderPassBeginInfo){
                     .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                     .renderPass = pass,
                     .framebuffer = fb,
                     .renderArea = {{0, 0}, {size, size}},
                     .clearValueCount = 1,
                     .pClearValues =
                        &(VkClearValue){
                           .color = {.uint32 = {UINT32_MAX, 0, 0, 0}}}},
                  VK_SUBPASS_CONTENTS_INLINE);
               vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
               vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                       layout, 0, 1, &sets[l], 0, NULL);
               const struct push push = {
                  .seed = seed,
                  .slow = layouts[l].slow,
                  .plain = layouts[l].plain,
                  .bigm = big - 1,
                  .smallm = SMALL - 1,
                  .inject = inject,
               };
               vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                                  0, sizeof(push), &push);
               vkCmdDraw(cmd, 3, 1, 0, 0);
               vkCmdEndRenderPass(cmd);
               vkCmdCopyImageToBuffer(
                  cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback,
                  1,
                  &(VkBufferImageCopy){
                     .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .imageExtent = {size, size, 1}});
               vkCmdPipelineBarrier(
                  cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1,
                  &(VkBufferMemoryBarrier){
                     .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                     .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                     .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                     .buffer = readback,
                     .size = VK_WHOLE_SIZE},
                  0, NULL);
               submit_and_wait();

               const uint32_t *px = readback_map;
               for (uint64_t i = 0; i < (uint64_t)size * size; i++) {
                  const uint32_t err = px[2 * i];
                  if (!err)
                     continue;
                  wrong++;
                  /* The clear value: the shader did not write the pixel. */
                  if (err == UINT32_MAX) {
                     if (shown++ < 8)
                        printf("  layout %04x:%04x frame %u pixel (%u,%u): "
                               "not written\n",
                               layouts[l].slow, layouts[l].plain, f,
                               (unsigned)(i % size), (unsigned)(i / size));
                     continue;
                  }
                  for (unsigned s = 0; s < NSAMPLES; s++)
                     per_sample[s] += (err >> s) & 1;
                  if (shown++ < 8)
                     printf("  layout %04x:%04x frame %u pixel (%u,%u): "
                            "wrong samples %08x, first returned %08x\n",
                            layouts[l].slow, layouts[l].plain, f,
                            (unsigned)(i % size), (unsigned)(i / size), err,
                            px[2 * i + 1]);
               }
            }
         }
         printf("%s, %s: %" PRIu64 " wrong pixels in %u frames\n",
                kind_names[kind], rev ? "reverse order" : "issue order", wrong,
                (unsigned)(NLAYOUTS * frames));
         if (wrong) {
            printf("  wrong results per sample:");
            for (unsigned s = 0; s < NSAMPLES; s++)
               if (per_sample[s])
                  printf(" %u:%" PRIu64, s, per_sample[s]);
            printf("\n");
         }
         total_wrong += wrong;
         vkDestroyPipeline(dev, pipe, NULL);
      }
   }
   printf("%s\n", total_wrong ? "FAIL" : "PASS");
   return total_wrong ? 1 : 0;
}
