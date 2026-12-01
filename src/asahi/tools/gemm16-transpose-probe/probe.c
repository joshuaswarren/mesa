/*
 * Check of the 16x16 cooperative matrix operand layouts, and of the 16x16
 * GEMM's transpose_b register layout they rely on.
 *
 * Runs one 16x16x16 f16 cooperative matrix product (probe.comp) in six
 * shader variants (B row- or column-major, from the storage buffer or from
 * shared memory; A and B both from padded shared memory; A column-major) on
 * three inputs, and prints the result:
 *
 *   ident_x_index  A = I, B[k][n] = 16 k + n: D is the B the GEMM used
 *   index_x_ident  A[m][k] = 16 m + k, B = I: D is the A the GEMM used
 *   random         small random integers: D against A*B, A*B^T, A^T*B, A^T*B^T
 *
 * For the first two it decodes which input element each result element came
 * from. Run it with and without AGX_MESA_DEBUG=nocmatk; README.md says what
 * each outcome means.
 *
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "probe_spv.h"

#define N 16

#define CHECK(x)                                                              \
   do {                                                                       \
      VkResult r_ = (x);                                                      \
      if (r_ != VK_SUCCESS) {                                                 \
         fprintf(stderr, "FAIL %s: %d (line %d)\n", #x, r_, __LINE__);        \
         exit(2);                                                             \
      }                                                                       \
   } while (0)

static uint16_t
f32_to_f16(float f)
{
   /* Exact for the small integers this probe uses */
   _Float16 h = (_Float16)f;
   uint16_t u;
   memcpy(&u, &h, 2);
   return u;
}

struct buf {
   VkBuffer buffer;
   VkDeviceMemory memory;
   void *map;
};

static VkDevice dev;
static VkPhysicalDevice phys;

static struct buf
make_buf(VkDeviceSize size)
{
   struct buf b;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   CHECK(vkCreateBuffer(dev, &bci, NULL, &b.buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, b.buffer, &req);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(phys, &mp);
   uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = UINT32_MAX;
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & want) == want) {
         type = i;
         break;
      }
   }
   if (type == UINT32_MAX) {
      fprintf(stderr, "FAIL no host-visible coherent memory\n");
      exit(2);
   }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   CHECK(vkAllocateMemory(dev, &mai, NULL, &b.memory));
   CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
   CHECK(vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
   return b;
}

/* Row-major 16x16 matrices of floats; t: transposed */
static float
at(const float *m, bool t, int r, int c)
{
   return t ? m[c * N + r] : m[r * N + c];
}

static void
matmul(const float *a, bool ta, const float *b, bool tb, float *out)
{
   for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) {
         float s = 0;
         for (int k = 0; k < N; ++k)
            s += at(a, ta, i, k) * at(b, tb, k, j);
         out[i * N + j] = s;
      }
}

static void
print_matrix(const char *tag, const float *m)
{
   for (int i = 0; i < N; ++i) {
      printf("%s row %2d:", tag, i);
      for (int j = 0; j < N; ++j)
         printf(" %6g", m[i * N + j]);
      printf("\n");
   }
}

/* Which element of the index matrix (16 r + c) each element of d is. */
static void
decode_index(const char *tag, const float *d)
{
   bool same = true, transposed = true, perm = true;
   for (int i = 0; i < N * N; ++i) {
      float v = d[i];
      int r = i / N, c = i % N;
      if (v != floorf(v) || v < 0 || v > 255) {
         perm = false;
         continue;
      }
      int src = (int)v;
      same &= src == r * N + c;
      transposed &= src == c * N + r;
   }
   const char *verdict = !perm         ? "not-a-permutation"
                         : same        ? "same"
                         : transposed  ? "transposed"
                                       : "other-permutation";
   printf("RESULT %s %s\n", tag, verdict);
   if (perm && !same && !transposed) {
      /* used[i][j] = (r,c): the element in place (i,j) is input (r,c) */
      for (int i = 0; i < N; ++i) {
         printf("%s map row %2d:", tag, i);
         for (int j = 0; j < N; ++j) {
            int v = (int)d[i * N + j];
            printf(" %x%x", v / N, v % N);
         }
         printf("\n");
      }
   }
}

int
main(void)
{
   const char *only = getenv("PROBE_DEVICE");
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "gemm16-transpose-probe",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t n = 0;
   CHECK(vkEnumeratePhysicalDevices(inst, &n, NULL));
   VkPhysicalDevice devs[8];
   n = n > 8 ? 8 : n;
   CHECK(vkEnumeratePhysicalDevices(inst, &n, devs));
   phys = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < n; ++i) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(devs[i], &p);
      if (!only || strstr(p.deviceName, only)) {
         phys = devs[i];
         printf("device: %s (driver version 0x%x)\n", p.deviceName,
                p.driverVersion);
         break;
      }
   }
   if (!phys) {
      fprintf(stderr, "FAIL no device\n");
      return 2;
   }

   PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get_props =
      (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
         vkGetInstanceProcAddr(inst,
                               "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
   if (!get_props) {
      fprintf(stderr, "FAIL no VK_KHR_cooperative_matrix\n");
      return 2;
   }
   uint32_t np = 0;
   CHECK(get_props(phys, &np, NULL));
   VkCooperativeMatrixPropertiesKHR *props = calloc(np, sizeof(*props));
   for (uint32_t i = 0; i < np; ++i)
      props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
   CHECK(get_props(phys, &np, props));
   bool have = false;
   for (uint32_t i = 0; i < np; ++i) {
      VkCooperativeMatrixPropertiesKHR *p = &props[i];
      have |= p->MSize == 16 && p->NSize == 16 && p->KSize == 16 &&
              p->AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
              p->BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
              p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
              p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
              p->scope == VK_SCOPE_SUBGROUP_KHR;
   }
   free(props);
   if (!have) {
      fprintf(stderr, "FAIL no 16x16x16 f16*f16+f32 subgroup cooperative matrix\n");
      return 2;
   }

   float prio = 1;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
      .cooperativeMatrix = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &cm,
      .shaderFloat16 = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   const char *exts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = exts,
   };
   CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   struct buf ba = make_buf(N * N * 2), bb = make_buf(N * N * 2),
              bd = make_buf(N * N * 4);

   VkDescriptorSetLayoutBinding bind[3];
   for (int i = 0; i < 3; ++i)
      bind[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 3,
      .pBindings = bind,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
   VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &ps,
   };
   VkDescriptorPool pool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &pool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));
   VkDescriptorBufferInfo dbi[3] = {
      {ba.buffer, 0, VK_WHOLE_SIZE},
      {bb.buffer, 0, VK_WHOLE_SIZE},
      {bd.buffer, 0, VK_WHOLE_SIZE},
   };
   VkWriteDescriptorSet w[3];
   for (int i = 0; i < 3; ++i)
      w[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &dbi[i],
      };
   vkUpdateDescriptorSets(dev, 3, w, 0, NULL);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   VkCommandPool cpool;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   CHECK(vkCreateFence(dev, &fci, NULL, &fence));

   float ident[N * N], index[N * N], ra[N * N], rb[N * N];
   srand(1);
   for (int i = 0; i < N * N; ++i) {
      ident[i] = (i / N) == (i % N);
      index[i] = i;
      ra[i] = (rand() % 7) - 3;
      rb[i] = (rand() % 7) - 3;
   }
   struct {
      const char *name;
      const float *a, *b;
   } cases[] = {
      {"ident_x_index", ident, index},
      {"index_x_ident", index, ident},
      {"random", ra, rb},
   };

   int failures = 0;
   for (unsigned v = 0; v < PROBE_VARIANT_COUNT; ++v) {
      const struct probe_variant *pv = &probe_variants[v];
      VkShaderModuleCreateInfo smci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = pv->size,
         .pCode = pv->code,
      };
      VkShaderModule sm;
      CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
      VkComputePipelineCreateInfo cci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage =
            {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = sm,
               .pName = "main",
            },
         .layout = pl,
      };
      VkPipeline pipe;
      CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cci, NULL, &pipe));

      for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
         uint16_t *ha = ba.map, *hb = bb.map;
         for (int i = 0; i < N * N; ++i) {
            /* Column-major memory holds the transpose row-major */
            ha[i] = f32_to_f16(at(cases[c].a, pv->a_col_major, i / N, i % N));
            hb[i] = f32_to_f16(at(cases[c].b, pv->b_col_major, i / N, i % N));
         }
         memset(bd.map, 0xff, N * N * 4);

         CHECK(vkResetCommandBuffer(cmd, 0));
         VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
         };
         CHECK(vkBeginCommandBuffer(cmd, &cbbi));
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                                 &set, 0, NULL);
         vkCmdDispatch(cmd, 1, 1, 1);
         VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
         };
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL,
                              0, NULL);
         CHECK(vkEndCommandBuffer(cmd));
         VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
         };
         CHECK(vkResetFences(dev, 1, &fence));
         CHECK(vkQueueSubmit(queue, 1, &si, fence));
         CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));

         float d[N * N];
         memcpy(d, bd.map, sizeof(d));
         char tag[96];
         snprintf(tag, sizeof(tag), "%s %s", pv->name, cases[c].name);
         print_matrix(tag, d);

         if (c < 2) {
            decode_index(tag, d);
         } else {
            static const char *cand[4] = {"A*B", "A*B^T", "A^T*B", "A^T*B^T"};
            const char *match = "none";
            printf("%s max-abs-error:", tag);
            for (int k = 0; k < 4; ++k) {
               float ref[N * N], err = 0;
               matmul(cases[c].a, k & 2, cases[c].b, k & 1, ref);
               for (int i = 0; i < N * N; ++i)
                  err = fmaxf(err, isnan(d[i]) ? INFINITY : fabsf(d[i] - ref[i]));
               printf(" %s=%g", cand[k], err);
               if (err == 0 && !strcmp(match, "none"))
                  match = cand[k];
            }
            printf("\nRESULT %s %s\n", tag, match);
            failures += strcmp(match, "A*B") != 0;
         }
      }
      vkDestroyPipeline(dev, pipe, NULL);
      vkDestroyShaderModule(dev, sm, NULL);
   }
   printf("SUMMARY random cases not equal to A*B: %d of %u\n", failures,
          (unsigned)PROBE_VARIANT_COUNT);
   vkDeviceWaitIdle(dev);
   return 0;
}
