/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU control of the production RT creation entry point.  Translation and
 * megakernel construction are real; only GPU shader compilation/upload is
 * replaced.  These checks do not execute shaders or establish conformance.
 */
#include "spirv/spirv.h"
#include "util/blob.h"
#include "util/set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"
#include "nir.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_instance.h"
#include "vk_nir.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_shader_module.h"

#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)
#define FAIL  VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT
#define LIB   VK_PIPELINE_CREATE_LIBRARY_BIT_KHR
#define EARLY VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT

static unsigned translations, backends, shader_destroys, live_nir;
static nir_shader *tracked_nir[64];
static VkResult backend_result = VK_SUCCESS;
static unsigned fail_translation;

VkResult __real_vk_pipeline_shader_stage_to_nir(
   struct vk_device *, VkPipelineCreateFlags2KHR,
   const VkPipelineShaderStageCreateInfo *, const struct spirv_to_nir_options *,
   const nir_shader_compiler_options *, void *, nir_shader **);

VkResult __wrap_vk_pipeline_shader_stage_to_nir(
   struct vk_device *dev, VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *stage,
   const struct spirv_to_nir_options *spirv_options,
   const nir_shader_compiler_options *nir_options, void *ctx, nir_shader **out);

VkResult
__wrap_vk_pipeline_shader_stage_to_nir(
   struct vk_device *dev, VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *stage,
   const struct spirv_to_nir_options *spirv_options,
   const nir_shader_compiler_options *nir_options, void *ctx, nir_shader **out)
{
   translations++;
   if (fail_translation == translations)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult result = __real_vk_pipeline_shader_stage_to_nir(
      dev, flags, stage, spirv_options, nir_options, ctx, out);
   if (result == VK_SUCCESS) {
      unsigned i;
      for (i = 0; i < ARRAY_SIZE(tracked_nir); i++) {
         if (!tracked_nir[i]) {
            tracked_nir[i] = *out;
            live_nir++;
            break;
         }
      }
      CHECK(i < ARRAY_SIZE(tracked_nir));
   }
   return result;
}

void __real_ralloc_free(void *);
void __wrap_ralloc_free(void *ptr);

void
__wrap_ralloc_free(void *ptr)
{
   if (ptr) {
      for (unsigned i = 0; i < ARRAY_SIZE(tracked_nir); i++) {
         if (tracked_nir[i] == ptr) {
            tracked_nir[i] = NULL;
            live_nir--;
         }
      }
   }
   __real_ralloc_free(ptr);
}

static const struct vk_shader_ops fixture_shader_ops;

VkResult __wrap_hk_compile_shader(
   struct hk_device *dev, struct vk_shader_compile_info *info,
   const struct vk_graphics_pipeline_state *state,
   const struct vk_features *features, const VkAllocationCallbacks *alloc,
   struct hk_api_shader **out);

VkResult
__wrap_hk_compile_shader(struct hk_device *dev,
                         struct vk_shader_compile_info *info,
                         const struct vk_graphics_pipeline_state *state,
                         const struct vk_features *features,
                         const VkAllocationCallbacks *alloc,
                         struct hk_api_shader **out)
{
   backends++;
   ralloc_free(info->nir);
   if (backend_result != VK_SUCCESS)
      return backend_result;
   *out = calloc(1, sizeof(**out));
   CHECK(*out);
   (*out)->vk.ops = &fixture_shader_ops;
   return VK_SUCCESS;
}

void __wrap_hk_api_shader_destroy(struct vk_device *dev,
                                  struct vk_shader *shader,
                                  const VkAllocationCallbacks *alloc);

void
__wrap_hk_api_shader_destroy(struct vk_device *dev, struct vk_shader *shader,
                             const VkAllocationCallbacks *alloc)
{
   shader_destroys++;
   free(container_of(shader, struct hk_api_shader, vk));
}

/* Empty raygen SPIR-V, assembled from the public SPIR-V opcodes. */
static const uint32_t raygen[] = {
   SpvMagicNumber,
   0x00010400,
   0,
   5,
   0,
   (2 << 16) | SpvOpCapability,
   SpvCapabilityShader,
   (2 << 16) | SpvOpCapability,
   SpvCapabilityRayTracingKHR,
   (6 << 16) | SpvOpExtension,
   0x5f565053,
   0x5f52484b,
   0x5f796172,
   0x63617274,
   0x00676e69,
   (3 << 16) | SpvOpMemoryModel,
   SpvAddressingModelLogical,
   SpvMemoryModelGLSL450,
   (5 << 16) | SpvOpEntryPoint,
   SpvExecutionModelRayGenerationKHR,
   3,
   0x6e69616d,
   0,
   (2 << 16) | SpvOpTypeVoid,
   1,
   (3 << 16) | SpvOpTypeFunction,
   2,
   1,
   (5 << 16) | SpvOpFunction,
   1,
   3,
   SpvFunctionControlMaskNone,
   2,
   (2 << 16) | SpvOpLabel,
   4,
   (1 << 16) | SpvOpReturn,
   (1 << 16) | SpvOpFunctionEnd,
};

static struct vk_instance instance;
static struct hk_device dev;
static struct hk_physical_device pdev;
static VkDevice device;
static struct vk_pipeline_layout *layout;
static VkShaderModule module;
static VkPipelineShaderStageCreateInfo stage;
static VkRayTracingShaderGroupCreateInfoKHR group = {
   .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
   .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
   .generalShader = 0,
   .closestHitShader = VK_SHADER_UNUSED_KHR,
   .anyHitShader = VK_SHADER_UNUSED_KHR,
   .intersectionShader = VK_SHADER_UNUSED_KHR,
};
static unsigned pipeline_allocs, pipeline_frees;

static void *VKAPI_CALL
alloc_pipeline(void *data, size_t size, size_t alignment,
               VkSystemAllocationScope scope)
{
   void *ptr = NULL;
   if (posix_memalign(&ptr, MAX2(alignment, sizeof(void *)), size) != 0)
      return NULL;
   pipeline_allocs++;
   return ptr;
}
static void VKAPI_CALL
free_pipeline(void *data, void *ptr)
{
   if (ptr)
      pipeline_frees++;
   free(ptr);
}
static const VkAllocationCallbacks alloc = {
   .pfnAllocation = alloc_pipeline,
   .pfnFree = free_pipeline,
};

static void VKAPI_CALL
get_properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties *props)
{
   memset(props, 0, sizeof(*props));
}

static VkRayTracingPipelineCreateInfoKHR
info(VkPipelineCreateFlags flags)
{
   return (VkRayTracingPipelineCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .flags = flags,
      .stageCount = 1,
      .pStages = &stage,
      .groupCount = 1,
      .pGroups = &group,
      .maxPipelineRayRecursionDepth = 1,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
}

static void
destroy(VkPipeline pipeline)
{
   if (pipeline) {
      struct hk_ray_tracing_pipeline *p =
         hk_ray_tracing_pipeline_from_handle(pipeline);
      p->base.ops->destroy(&dev.vk, &p->base, &alloc);
   }
}

static VkResult
create(VkPipelineCache cache, const VkRayTracingPipelineCreateInfoKHR *ci,
       VkPipeline *pipeline)
{
   *pipeline = (VkPipeline)(uintptr_t)0xbad;
   return hk_CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, cache, 1, ci,
                                          &alloc, pipeline);
}
static unsigned serialized, restored;
static bool
fixture_serialize(struct vk_device *device, const struct vk_shader *shader,
                  struct blob *blob)
{
   ++serialized;
   blob_write_uint32(blob, 0x1234abcd);
   return !blob->out_of_memory;
}
static const struct vk_shader_ops fixture_shader_ops = {.serialize =
                                                           fixture_serialize};
static VkResult
fixture_deserialize(struct vk_device *device, struct blob_reader *blob,
                    uint32_t version, const VkAllocationCallbacks *alloc,
                    struct vk_shader **out)
{
   CHECK(blob_read_uint32(blob) == 0x1234abcd);
   ++restored;
   struct hk_api_shader *shader = calloc(1, sizeof(*shader));
   CHECK(shader);
   shader->vk.ops = &fixture_shader_ops;
   *out = &shader->vk;
   return VK_SUCCESS;
}
static const struct vk_device_shader_ops fixture_device_ops = {
   .deserialize = fixture_deserialize};

static VkPipelineBinaryKHR
capture(VkPipeline pipeline)
{
   VkPipelineBinaryCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
      .pipeline = pipeline};
   VkPipelineBinaryHandlesInfoKHR out = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
   CHECK(hk_CreatePipelineBinariesKHR(device, &ci, &alloc, &out) == VK_SUCCESS);
   CHECK(out.pipelineBinaryCount == 1);
   VkPipelineBinaryKHR binary = VK_NULL_HANDLE;
   out.pPipelineBinaries = &binary;
   out.pipelineBinaryCount = 0;
   CHECK(hk_CreatePipelineBinariesKHR(device, &ci, &alloc, &out) ==
         VK_INCOMPLETE);
   out.pipelineBinaryCount = 1;
   CHECK(hk_CreatePipelineBinariesKHR(device, &ci, &alloc, &out) == VK_SUCCESS);
   CHECK(out.pipelineBinaryCount == 1 && binary);
   return binary;
}

/* Intercept the common entrypoints for negative-chip controls. A sentinel
 * proves delegation without asking the common runtime to consume an HK RT
 * object (the very object-layout bug this G17P port repairs). */
static unsigned classic_delegations;
VkResult __real_vk_common_CreatePipelineBinariesKHR(
   VkDevice, const VkPipelineBinaryCreateInfoKHR *,
   const VkAllocationCallbacks *, VkPipelineBinaryHandlesInfoKHR *);
VkResult __wrap_vk_common_CreatePipelineBinariesKHR(
   VkDevice d, const VkPipelineBinaryCreateInfoKHR *ci,
   const VkAllocationCallbacks *a, VkPipelineBinaryHandlesInfoKHR *out);
VkResult
__wrap_vk_common_CreatePipelineBinariesKHR(
   VkDevice d, const VkPipelineBinaryCreateInfoKHR *ci,
   const VkAllocationCallbacks *a, VkPipelineBinaryHandlesInfoKHR *out)
{
   if (dev.dev.chip != AGX_CHIP_G17P && !agx_chip_g17_m5(dev.dev.chip)) {
      classic_delegations++;
      return VK_NOT_READY;
   }
   return __real_vk_common_CreatePipelineBinariesKHR(d, ci, a, out);
}

VkResult __real_vk_common_GetPipelineKeyKHR(
   VkDevice, const VkPipelineCreateInfoKHR *, VkPipelineBinaryKeyKHR *);
VkResult __wrap_vk_common_GetPipelineKeyKHR(
   VkDevice d, const VkPipelineCreateInfoKHR *ci, VkPipelineBinaryKeyKHR *key);
VkResult
__wrap_vk_common_GetPipelineKeyKHR(
   VkDevice d, const VkPipelineCreateInfoKHR *ci, VkPipelineBinaryKeyKHR *key)
{
   if (dev.dev.chip != AGX_CHIP_G17P && !agx_chip_g17_m5(dev.dev.chip)) {
      classic_delegations++;
      return VK_NOT_READY;
   }
   return __real_vk_common_GetPipelineKeyKHR(d, ci, key);
}

static void
check_rt_replay_handle_overread_and_zeropage(void)
{
   /* Allocate 2 pages: page 0 RW, page 1 PROT_NONE guard page. Place a valid
    * 4-byte capture/replay handle at the exact last 4 bytes of page 0 so any
    * read past sizeof(uint32_t) (e.g. 32 bytes) faults immediately (SIGSEGV). */
   const size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
   uint8_t *region = mmap(NULL, 2 * page_sz, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   CHECK(region != MAP_FAILED);
   CHECK(mprotect(region + page_sz, page_sz, PROT_NONE) == 0);

   uint32_t *guard_handle = (uint32_t *)(region + page_sz - sizeof(uint32_t));
   *guard_handle = 7;

   VkRayTracingShaderGroupCreateInfoKHR g = group;
   g.pShaderGroupCaptureReplayHandle = guard_handle;

   VkRayTracingPipelineCreateInfoKHR ci =
      info(VK_PIPELINE_CREATE_RAY_TRACING_SHADER_GROUP_HANDLE_CAPTURE_REPLAY_BIT_KHR);
   ci.pGroups = &g;

   VkPipelineCreateInfoKHR wrapper = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
      .pNext = &ci,
   };
   VkPipelineBinaryKeyKHR key_guard = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
   };
   CHECK(hk_GetPipelineKeyKHR(device, &wrapper, &key_guard) == VK_SUCCESS);
   CHECK(key_guard.keySize == 32);

   /* Positive control: pipeline creation with valid 4-byte replay handle at
    * page end succeeds and installs the requested handle index. */
   VkPipeline pipe = VK_NULL_HANDLE;
   CHECK(create(VK_NULL_HANDLE, &ci, &pipe) == VK_SUCCESS);
   struct hk_ray_tracing_pipeline *p = hk_ray_tracing_pipeline_from_handle(pipe);
   CHECK(p->group_count == 1 && p->groups[0].handle.index == 7);
   destroy(pipe);

   /* Negative control B: trailing bytes after the 4-byte replay handle must
    * not affect the pipeline key, while changing the 4-byte handle must. */
   uint8_t buf_a[32], buf_b[32];
   memset(buf_a, 0xaa, sizeof(buf_a));
   memset(buf_b, 0xbb, sizeof(buf_b));
   const uint32_t h7 = 7, h8 = 8;
   memcpy(buf_a, &h7, sizeof(h7));
   memcpy(buf_b, &h7, sizeof(h7));

   VkPipelineBinaryKeyKHR key_a = {.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
   VkPipelineBinaryKeyKHR key_b = {.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
   g.pShaderGroupCaptureReplayHandle = buf_a;
   CHECK(hk_GetPipelineKeyKHR(device, &wrapper, &key_a) == VK_SUCCESS);
   g.pShaderGroupCaptureReplayHandle = buf_b;
   CHECK(hk_GetPipelineKeyKHR(device, &wrapper, &key_b) == VK_SUCCESS);
   if (memcmp(key_a.key, key_b.key, sizeof(key_a.key)) != 0 ||
       memcmp(key_a.key, key_guard.key, sizeof(key_a.key)) != 0) {
      fprintf(stderr, "FAIL: pipeline key depended on trailing bytes past 4-byte replay handle\n");
      exit(1);
   }

   memcpy(buf_b, &h8, sizeof(h8));
   CHECK(hk_GetPipelineKeyKHR(device, &wrapper, &key_b) == VK_SUCCESS);
   CHECK(memcmp(key_a.key, key_b.key, sizeof(key_a.key)) != 0);

   /* Negative control C: zero-page replay handle pointer must be rejected
    * cleanly instead of crashing in hk_rt_pipeline_key(). */
   g.pShaderGroupCaptureReplayHandle = (void *)(uintptr_t)4;
   CHECK(hk_GetPipelineKeyKHR(device, &wrapper, &key_b) ==
         VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   CHECK(create(VK_NULL_HANDLE, &ci, &pipe) ==
         VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   CHECK(pipe == VK_NULL_HANDLE);

   /* Zero handle value must also be rejected cleanly. */
   const uint32_t h0 = 0;
   g.pShaderGroupCaptureReplayHandle = &h0;
   CHECK(create(VK_NULL_HANDLE, &ci, &pipe) ==
         VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   CHECK(pipe == VK_NULL_HANDLE);

   /* Negative control D: when CAPTURE_REPLAY_BIT is not set,
    * pShaderGroupCaptureReplayHandle must be ignored (no deref, same key). */
   VkRayTracingPipelineCreateInfoKHR ci_no_flag = info(0);
   VkRayTracingShaderGroupCreateInfoKHR g_no_flag = group;
   g_no_flag.pShaderGroupCaptureReplayHandle = NULL;
   ci_no_flag.pGroups = &g_no_flag;
   VkPipelineCreateInfoKHR w_no_flag = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
      .pNext = &ci_no_flag,
   };
   CHECK(hk_GetPipelineKeyKHR(device, &w_no_flag, &key_a) == VK_SUCCESS);
   g_no_flag.pShaderGroupCaptureReplayHandle = (void *)(uintptr_t)4;
   CHECK(hk_GetPipelineKeyKHR(device, &w_no_flag, &key_b) == VK_SUCCESS);
   CHECK(memcmp(key_a.key, key_b.key, sizeof(key_a.key)) == 0);
   CHECK(create(VK_NULL_HANDLE, &ci_no_flag, &pipe) == VK_SUCCESS);
   destroy(pipe);

   CHECK(munmap(region, 2 * page_sz) == 0);
}

static void
check_rt_group_handle_bounds_and_stack_size(void)
{
   VkRayTracingPipelineCreateInfoKHR ci = info(0);
   VkPipeline pipe = VK_NULL_HANDLE;
   CHECK(create(VK_NULL_HANDLE, &ci, &pipe) == VK_SUCCESS);
   struct hk_ray_tracing_pipeline *p = hk_ray_tracing_pipeline_from_handle(pipe);
   const uint32_t expected_idx = p->groups[0].handle.index;
   CHECK(expected_idx != 0);

   /* Positive controls: exact buffer size and zero-count calls succeed. */
   uint8_t handle_buf[HK_RAY_TRACING_GROUP_HANDLE_SIZE];
   memset(handle_buf, 0xcc, sizeof(handle_buf));
   CHECK(hk_GetRayTracingShaderGroupHandlesKHR(
            device, pipe, 0, 1, sizeof(handle_buf), handle_buf) == VK_SUCCESS);
   uint32_t got_idx = 0;
   memcpy(&got_idx, handle_buf, sizeof(got_idx));
   CHECK(got_idx == expected_idx);
   for (unsigned i = 4; i < sizeof(handle_buf); ++i)
      CHECK(handle_buf[i] == 0);

   uint32_t cr_idx = 0;
   CHECK(hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
            device, pipe, 0, 1, sizeof(cr_idx), &cr_idx) == VK_SUCCESS);
   CHECK(cr_idx == expected_idx);

   CHECK(hk_GetRayTracingShaderGroupHandlesKHR(device, pipe, 1, 0, 0, NULL) ==
         VK_SUCCESS);
   CHECK(hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
            device, pipe, 1, 0, 0, NULL) == VK_SUCCESS);
   CHECK(hk_GetRayTracingShaderGroupStackSizeKHR(
            device, pipe, 0, VK_SHADER_GROUP_SHADER_GENERAL_KHR) ==
         p->stack_sizes.raygen);
   CHECK(hk_GetRayTracingShaderGroupStackSizeKHR(
            device, pipe, 1, VK_SHADER_GROUP_SHADER_GENERAL_KHR) == 0);

   /* Negative controls: undersized dataSize, OOB firstGroup/groupCount,
    * 32-bit firstGroup + groupCount wraparound, and NULL pointers must return
    * errors cleanly without aborting, crashing, or modifying pData. */
   uint8_t sentinel[32];
   memset(sentinel, 0x5a, sizeof(sentinel));
   uint8_t out_buf[32];
   memcpy(out_buf, sentinel, sizeof(out_buf));

   if (hk_GetRayTracingShaderGroupHandlesKHR(device, pipe, 0, 1, 16, out_buf) ==
       VK_SUCCESS) {
      fprintf(stderr, "FAIL: undersized group handle buffer succeeded\n");
      exit(1);
   }
   CHECK(memcmp(out_buf, sentinel, sizeof(out_buf)) == 0);

   if (hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(device, pipe, 0, 1, 2,
                                                          out_buf) ==
       VK_SUCCESS) {
      fprintf(stderr, "FAIL: undersized capture/replay handle buffer succeeded\n");
      exit(1);
   }
   CHECK(memcmp(out_buf, sentinel, sizeof(out_buf)) == 0);

   CHECK(hk_GetRayTracingShaderGroupHandlesKHR(device, pipe, 1, 1, 32,
                                               out_buf) != VK_SUCCESS);
   CHECK(hk_GetRayTracingShaderGroupHandlesKHR(device, pipe, UINT32_MAX, 2, 64,
                                               out_buf) != VK_SUCCESS);
   CHECK(hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
            device, pipe, 1, 1, 4, out_buf) != VK_SUCCESS);
   CHECK(hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
            device, pipe, UINT32_MAX, 2, 8, out_buf) != VK_SUCCESS);
   CHECK(hk_GetRayTracingShaderGroupHandlesKHR(device, pipe, 0, 1, 32, NULL) !=
         VK_SUCCESS);
   CHECK(hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
            device, pipe, 0, 1, 4, NULL) != VK_SUCCESS);
   CHECK(hk_GetRayTracingShaderGroupHandlesKHR(
            device, VK_NULL_HANDLE, 0, 1, 32, out_buf) != VK_SUCCESS);
   CHECK(hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
            device, VK_NULL_HANDLE, 0, 1, 4, out_buf) != VK_SUCCESS);
   CHECK(hk_GetRayTracingShaderGroupStackSizeKHR(
            device, VK_NULL_HANDLE, 0, VK_SHADER_GROUP_SHADER_GENERAL_KHR) ==
         0);
   CHECK(memcmp(out_buf, sentinel, sizeof(out_buf)) == 0);

   destroy(pipe);
}

static void
check_rt_library_overflow_and_nulls(void)
{
   /* Positive control: valid library creation and linking succeed. */
   VkRayTracingPipelineCreateInfoKHR lib_ci = info(LIB);
   VkPipeline real_lib = VK_NULL_HANDLE;
   CHECK(create(VK_NULL_HANDLE, &lib_ci, &real_lib) == VK_SUCCESS);

   VkPipelineLibraryCreateInfoKHR valid_libs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1,
      .pLibraries = &real_lib,
   };
   VkRayTracingPipelineCreateInfoKHR link_ci = info(0);
   link_ci.stageCount = 0;
   link_ci.pStages = NULL;
   link_ci.groupCount = 0;
   link_ci.pGroups = NULL;
   link_ci.pLibraryInfo = &valid_libs;

   VkPipeline linked = VK_NULL_HANDLE;
   CHECK(create(VK_NULL_HANDLE, &link_ci, &linked) == VK_SUCCESS);
   destroy(linked);

   /* Negative control A: 32-bit stage_count / group_count overflow across
    * linked libraries must fail cleanly instead of wrapping calloc to 0 and
    * faulting / overflowing the heap. */
   struct hk_ray_tracing_pipeline *lib_obj =
      hk_ray_tracing_pipeline_from_handle(real_lib);
   const uint32_t saved_stages = lib_obj->stage_count;
   const uint32_t saved_groups = lib_obj->group_count;

   lib_obj->stage_count = UINT32_MAX;
   VkRayTracingPipelineCreateInfoKHR overflow_ci = info(0);
   overflow_ci.pLibraryInfo = &valid_libs;
   VkPipeline bad = VK_NULL_HANDLE;
   VkResult res = create(VK_NULL_HANDLE, &overflow_ci, &bad);
   lib_obj->stage_count = saved_stages;
   if (res == VK_SUCCESS || bad != VK_NULL_HANDLE) {
      fprintf(stderr, "FAIL: stage_count overflow across libraries succeeded\n");
      exit(1);
   }

   lib_obj->group_count = UINT32_MAX;
   res = create(VK_NULL_HANDLE, &overflow_ci, &bad);
   lib_obj->group_count = saved_groups;
   if (res == VK_SUCCESS || bad != VK_NULL_HANDLE) {
      fprintf(stderr, "FAIL: group_count overflow across libraries succeeded\n");
      exit(1);
   }

   /* Negative control B: NULL pLibraries, VK_NULL_HANDLE library entry,
    * non-RT vk_pipeline handle, NULL pStages/pGroups, and NULL binary array /
    * handle must fail cleanly instead of segfaulting. */
   VkPipelineLibraryCreateInfoKHR null_arr_libs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1,
      .pLibraries = NULL,
   };
   VkRayTracingPipelineCreateInfoKHR bad_ci = info(0);
   bad_ci.pLibraryInfo = &null_arr_libs;
   CHECK(create(VK_NULL_HANDLE, &bad_ci, &bad) != VK_SUCCESS);
   CHECK(bad == VK_NULL_HANDLE);

   VkPipeline null_entry = VK_NULL_HANDLE;
   VkPipelineLibraryCreateInfoKHR null_entry_libs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1,
      .pLibraries = &null_entry,
   };
   bad_ci.pLibraryInfo = &null_entry_libs;
   CHECK(create(VK_NULL_HANDLE, &bad_ci, &bad) != VK_SUCCESS);
   CHECK(bad == VK_NULL_HANDLE);

   struct vk_pipeline_ops other_ops = {0};
   struct vk_pipeline fake_gfx = {0};
   vk_object_base_init(&dev.vk, &fake_gfx.base, VK_OBJECT_TYPE_PIPELINE);
   fake_gfx.ops = &other_ops;
   VkPipeline fake_handle = vk_pipeline_to_handle(&fake_gfx);
   VkPipelineLibraryCreateInfoKHR wrong_type_libs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1,
      .pLibraries = &fake_handle,
   };
   bad_ci.pLibraryInfo = &wrong_type_libs;
   CHECK(create(VK_NULL_HANDLE, &bad_ci, &bad) != VK_SUCCESS);
   CHECK(bad == VK_NULL_HANDLE);
   vk_object_base_finish(&fake_gfx.base);

   bad_ci = info(0);
   bad_ci.pStages = NULL;
   CHECK(create(VK_NULL_HANDLE, &bad_ci, &bad) != VK_SUCCESS);
   bad_ci = info(0);
   bad_ci.pGroups = NULL;
   CHECK(create(VK_NULL_HANDLE, &bad_ci, &bad) != VK_SUCCESS);

   VkPipelineBinaryInfoKHR null_bin_arr = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
      .binaryCount = 1,
      .pPipelineBinaries = NULL,
   };
   bad_ci = info(0);
   bad_ci.pNext = &null_bin_arr;
   CHECK(create(VK_NULL_HANDLE, &bad_ci, &bad) != VK_SUCCESS);

   VkPipelineBinaryKHR null_bin = VK_NULL_HANDLE;
   VkPipelineBinaryInfoKHR null_bin_entry = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
      .binaryCount = 1,
      .pPipelineBinaries = &null_bin,
   };
   bad_ci.pNext = &null_bin_entry;
   CHECK(create(VK_NULL_HANDLE, &bad_ci, &bad) != VK_SUCCESS);

   destroy(real_lib);
}

static void
check_rt_binary_load_and_api_null_guards(void)
{
   /* Negative control A: NULL pointers on public entrypoints must fail
    * cleanly instead of segfaulting. */
   VkRayTracingPipelineCreateInfoKHR ci = info(0);
   VkPipelineCreateInfoKHR wrapper = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
      .pNext = &ci,
   };
   VkPipelineBinaryCreateInfoKHR bci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
      .pPipelineCreateInfo = &wrapper,
   };
   VkPipelineBinaryHandlesInfoKHR handles = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
   };
   VkPipeline pipe = VK_NULL_HANDLE;

   CHECK(hk_CreatePipelineBinariesKHR(device, NULL, &alloc, &handles) !=
         VK_SUCCESS);
   CHECK(hk_CreatePipelineBinariesKHR(device, &bci, &alloc, NULL) !=
         VK_SUCCESS);
   CHECK(hk_GetPipelineKeyKHR(device, &wrapper, NULL) != VK_SUCCESS);
   CHECK(hk_CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                         1, NULL, &alloc, &pipe) != VK_SUCCESS);
   CHECK(hk_CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                         1, &ci, &alloc, NULL) != VK_SUCCESS);
   /* Positive control: createInfoCount == 0 with NULL arrays succeeds. */
   CHECK(hk_CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                         0, NULL, &alloc, NULL) == VK_SUCCESS);

   /* Capture a valid 1-raygen executable pipeline binary, then tamper with
    * kernel_count = 0 (truncating the serialized kernel) and verify
    * hk_rt_binary_load() rejects an executable whose raygen group has no
    * kernel instead of returning VK_SUCCESS for an un-dispatchable pipeline. */
   CHECK(create(VK_NULL_HANDLE, &ci, &pipe) == VK_SUCCESS);
   struct hk_ray_tracing_pipeline *p = hk_ray_tracing_pipeline_from_handle(pipe);
   for (uint32_t k = 0; k < p->kernel_count; ++k)
      p->kernels[k].shader->vk.ops = &fixture_shader_ops;
   VkPipelineBinaryKHR bin = capture(pipe);

   VkPipelineBinaryDataInfoKHR data_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
      .pipelineBinary = bin,
   };
   VkPipelineBinaryKeyKHR orig_key = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
   };
   size_t orig_size = 0;
   CHECK(vk_common_GetPipelineBinaryDataKHR(device, &data_info, &orig_key,
                                            &orig_size, NULL) == VK_SUCCESS);
   uint8_t *raw = malloc(orig_size);
   CHECK(raw && orig_size > 16);
   CHECK(vk_common_GetPipelineBinaryDataKHR(device, &data_info, &orig_key,
                                            &orig_size, raw) == VK_SUCCESS);

   /* Negative control B: deserializing an executable binary when shader_ops is
    * NULL must fail cleanly instead of dereferencing NULL. */
   const struct vk_device_shader_ops *saved_ops = dev.vk.shader_ops;
   dev.vk.shader_ops = NULL;
   VkPipelineBinaryInfoKHR binfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
      .binaryCount = 1,
      .pPipelineBinaries = &bin,
   };
   VkRayTracingPipelineCreateInfoKHR load_ci = info(0);
   load_ci.pNext = &binfo;
   load_ci.pStages = NULL;
   VkPipeline loaded = VK_NULL_HANDLE;
   VkResult res = create(VK_NULL_HANDLE, &load_ci, &loaded);
   dev.vk.shader_ops = saved_ops;
   CHECK(res != VK_SUCCESS && loaded == VK_NULL_HANDLE);

   /* Negative control C: tampered executable binary with kernel_count == 0
    * despite having 1 raygen group. Layout at tail of 1-kernel fixture binary:
    * [kernel_count=1 (u32), handle (u32), fixture_magic=0x1234abcd (u32)]. */
   CHECK(orig_size >= 12);
   uint32_t tail[3];
   memcpy(tail, raw + orig_size - 12, sizeof(tail));
   CHECK(tail[0] == 1 && tail[2] == 0x1234abcd);

   size_t bad_size = orig_size - 8;
   uint8_t *bad_raw = malloc(bad_size);
   CHECK(bad_raw);
   memcpy(bad_raw, raw, bad_size);
   uint32_t zero_kernels = 0;
   memcpy(bad_raw + bad_size - 4, &zero_kernels, sizeof(zero_kernels));

   VkPipelineBinaryKeyKHR bad_key = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
      .keySize = BLAKE3_OUT_LEN,
   };
   _mesa_blake3_compute(bad_raw, bad_size, bad_key.key);
   VkPipelineBinaryDataKHR bad_data = {.dataSize = bad_size, .pData = bad_raw};
   VkPipelineBinaryKeysAndDataKHR bad_knd = {
      .binaryCount = 1,
      .pPipelineBinaryKeys = &bad_key,
      .pPipelineBinaryData = &bad_data,
   };
   VkPipelineBinaryCreateInfoKHR bad_import = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
      .pKeysAndDataInfo = &bad_knd,
   };
   VkPipelineBinaryKHR bad_bin = VK_NULL_HANDLE;
   VkPipelineBinaryHandlesInfoKHR bad_out = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
      .pipelineBinaryCount = 1,
      .pPipelineBinaries = &bad_bin,
   };
   CHECK(hk_CreatePipelineBinariesKHR(device, &bad_import, &alloc, &bad_out) ==
         VK_SUCCESS);
   binfo.pPipelineBinaries = &bad_bin;
   if (create(VK_NULL_HANDLE, &load_ci, &loaded) == VK_SUCCESS) {
      fprintf(stderr, "FAIL: accepted raygen executable binary with kernel_count=0\n");
      destroy(loaded);
      exit(1);
   }
   CHECK(loaded == VK_NULL_HANDLE);

   vk_common_DestroyPipelineBinaryKHR(device, bad_bin, &alloc);
   free(bad_raw);
   free(raw);
   vk_common_DestroyPipelineBinaryKHR(device, bin, &alloc);
   destroy(pipe);
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   vk_object_base_init(NULL, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   instance.base.client_visible = true;
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_report.callbacks);
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   instance.app_info.api_version = VK_API_VERSION_1_4;
   pdev.vk.instance = &instance;
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   dev.vk.alloc = *vk_default_allocator();
   dev.vk.robustness_state = (struct vk_pipeline_robustness_state){
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
   };
   dev.vk.enabled_features.rayTracingPipeline = true;
   dev.vk.enabled_features.shaderModuleIdentifier = true;
   dev.vk.enabled_features.shaderInt64 = true;
   pdev.vk.supported_features = dev.vk.enabled_features;
   pdev.vk.dispatch_table.GetPhysicalDeviceProperties = get_properties;
   pdev.vk.properties.subgroupSize = 32;
   pdev.vk.properties.minSubgroupSize = 32;
   pdev.vk.properties.maxSubgroupSize = 32;
   device = hk_device_to_handle(&dev);
   for (enum agx_chip chip = AGX_CHIP_G13G; chip < AGX_CHIP_UNKNOWN; ++chip) {
      if (chip == AGX_CHIP_G17P || agx_chip_g17_m5(chip))
         continue;
      dev.dev.chip = chip;
      VkRayTracingPipelineCreateInfoKHR rt = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
      VkPipelineCreateInfoKHR ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR, .pNext = &rt};
      VkPipelineBinaryCreateInfoKHR bi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
         .pPipelineCreateInfo = &ci};
      VkPipelineBinaryHandlesInfoKHR out = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
      VkPipelineBinaryKeyKHR key = {.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
      unsigned before = classic_delegations;
      CHECK(hk_CreatePipelineBinariesKHR(device, &bi, NULL, &out) == VK_NOT_READY);
      CHECK(hk_GetPipelineKeyKHR(device, &ci, &key) == VK_NOT_READY);
      CHECK(classic_delegations == before + 2);
   }
   dev.dev.chip = AGX_CHIP_G17P;
   layout = vk_pipeline_layout_zalloc(
      &dev.vk, sizeof(*layout),
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      });
   CHECK(layout);
   VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(raygen),
      .pCode = raygen,
   };
   CHECK(vk_common_CreateShaderModule(device, &module_info, NULL, &module) ==
         VK_SUCCESS);
   stage = (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
      .module = module,
      .pName = "main",
   };

   dev.vk.shader_ops = &fixture_device_ops;
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-rt-replay-handle-overread-and-zeropage")) {
         check_rt_replay_handle_overread_and_zeropage();
      } else if (!strcmp(argv[1], "--check-rt-group-handle-bounds-and-stack-size")) {
         check_rt_group_handle_bounds_and_stack_size();
      } else if (!strcmp(argv[1], "--check-rt-library-overflow-and-nulls")) {
         check_rt_library_overflow_and_nulls();
      } else if (!strcmp(argv[1], "--check-rt-binary-load-and-api-null-guards")) {
         check_rt_binary_load_and_api_null_guards();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      hk_rt_device_finish(&dev);
      CHECK(live_nir == 0 && layout->ref_cnt == 1);
      vk_common_DestroyShaderModule(device, module, NULL);
      vk_pipeline_layout_unref(&dev.vk, layout);
      CHECK(pipeline_allocs == pipeline_frees);
      vk_object_base_finish(&dev.vk.base);
      vk_object_base_finish(&pdev.vk.base);
      glsl_type_singleton_decref();
      printf("%s: passed\n", argv[1]);
      return 0;
   }

   check_rt_replay_handle_overread_and_zeropage();
   check_rt_group_handle_bounds_and_stack_size();
   check_rt_library_overflow_and_nulls();
   check_rt_binary_load_and_api_null_guards();
   serialized = 0;
   restored = 0;

   VkPipelineBinaryKHR binaries[2];
   const VkShaderStageFlagBits stages[] = {
      VK_SHADER_STAGE_RAYGEN_BIT_KHR,       VK_SHADER_STAGE_MISS_BIT_KHR,
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,  VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
      VK_SHADER_STAGE_INTERSECTION_BIT_KHR, VK_SHADER_STAGE_CALLABLE_BIT_KHR,
   };
   const SpvExecutionModel models[] = {
      SpvExecutionModelRayGenerationKHR, SpvExecutionModelMissKHR,
      SpvExecutionModelClosestHitKHR,    SpvExecutionModelAnyHitKHR,
      SpvExecutionModelIntersectionKHR,  SpvExecutionModelCallableKHR,
   };
   for (unsigned st = 0; st < ARRAY_SIZE(stages); ++st) {
      uint32_t code[ARRAY_SIZE(raygen)];
      memcpy(code, raygen, sizeof(code));
      for (unsigned i = 5; i < ARRAY_SIZE(code); i += code[i] >> 16)
         if ((code[i] & 0xffff) == SpvOpEntryPoint)
            code[i + 1] = models[st];
      vk_common_DestroyShaderModule(device, module, NULL);
      module_info.pCode = code;
      CHECK(vk_common_CreateShaderModule(device, &module_info, NULL, &module) ==
            VK_SUCCESS);
      stage.module = module;
      stage.stage = stages[st];
      group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
      group.generalShader = 0;
      group.closestHitShader = group.anyHitShader = group.intersectionShader =
         VK_SHADER_UNUSED_KHR;
      if (st >= 2 && st <= 4) {
         group.type =
            st == 4 ? VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR
                    : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
         group.generalShader = VK_SHADER_UNUSED_KHR;
         if (st == 2)
            group.closestHitShader = 0;
         if (st == 3)
            group.anyHitShader = 0;
         if (st == 4)
            group.intersectionShader = 0;
      }
      for (unsigned library = 0; library < 2; ++library) {
         VkRayTracingPipelineCreateInfoKHR ci = info(library ? LIB : 0);
         VkPipeline pipeline;
         CHECK(create(VK_NULL_HANDLE, &ci, &pipeline) == VK_SUCCESS);
         struct hk_ray_tracing_pipeline *p =
            hk_ray_tracing_pipeline_from_handle(pipeline);
         if (p->shader)
            p->shader->vk.ops = &fixture_shader_ops;
         for (uint32_t k = 0; k < p->kernel_count; ++k)
            p->kernels[k].shader->vk.ops = &fixture_shader_ops;
         VkPipelineBinaryKeyKHR key = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
         VkPipelineCreateInfoKHR wrapper = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
            .pNext = &ci};
         CHECK(hk_GetPipelineKeyKHR(device, &wrapper, &key) == VK_SUCCESS);
         CHECK(key.keySize == 32 && !memcmp(key.key, p->binary_key, 32));
         binaries[library] = capture(pipeline);
         VkPipelineBinaryDataInfoKHR data_info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
            .pipelineBinary = binaries[library]};
         size_t size = 0;
         CHECK(vk_common_GetPipelineBinaryDataKHR(device, &data_info, &key,
                                                  &size, NULL) == VK_SUCCESS);
         void *bytes = malloc(size);
         CHECK(bytes && size > 32);
         CHECK(vk_common_GetPipelineBinaryDataKHR(device, &data_info, &key,
                                                  &size, bytes) == VK_SUCCESS);
         VkPipelineBinaryDataKHR data = {.dataSize = size, .pData = bytes};
         VkPipelineBinaryKeysAndDataKHR keys = {.binaryCount = 1,
                                                .pPipelineBinaryKeys = &key,
                                                .pPipelineBinaryData = &data};
         VkPipelineBinaryCreateInfoKHR imported = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
            .pKeysAndDataInfo = &keys};
         VkPipelineBinaryKHR copy;
         VkPipelineBinaryHandlesInfoKHR out = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
            .pipelineBinaryCount = 1,
            .pPipelineBinaries = &copy};
         CHECK(hk_CreatePipelineBinariesKHR(device, &imported, &alloc, &out) ==
               VK_SUCCESS);
         free(bytes);
         unsigned old_backends = backends, old_translations = translations;
         VkPipelineBinaryInfoKHR binary_info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
            .binaryCount = 1,
            .pPipelineBinaries = &copy};
         ci.pNext = &binary_info;
         ci.pStages = NULL; /* Binaries restore stage NIR without touching
                               module inputs. */
         VkPipeline roundtrip;
         CHECK(create(VK_NULL_HANDLE, &ci, &roundtrip) == VK_SUCCESS);
         CHECK(backends == old_backends && translations == old_translations);
         struct hk_ray_tracing_pipeline *r =
            hk_ray_tracing_pipeline_from_handle(roundtrip);
         CHECK(r->stage_count == p->stage_count &&
               r->group_count == p->group_count);
         CHECK(r->shader == NULL && r->kernel_count == (!library && st == 0 ? 1 : 0) &&
               r->base.stages == p->base.stages);
         if (r->kernel_count)
            CHECK(r->kernels[0].raygen_handle_index ==
                  p->kernels[0].raygen_handle_index);
         CHECK(!memcmp(r->groups, p->groups,
                       p->group_count * sizeof(p->groups[0])));
         CHECK(r->stages[0]->nir->info.stage ==
               vk_to_mesa_shader_stage(stages[st]));
         /* A restored library can still supply NIR to a subsequent executable. */
         if (library) {
            VkPipelineLibraryCreateInfoKHR libs = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
               .libraryCount = 1,
               .pLibraries = &roundtrip};
            VkRayTracingPipelineCreateInfoKHR link = info(0);
            link.pLibraryInfo = &libs;
            link.stageCount = link.groupCount = 0;
            VkPipeline linked;
            CHECK(create(VK_NULL_HANDLE, &link, &linked) == VK_SUCCESS);
            destroy(linked);
            VkPipelineCreateInfoKHR w = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
               .pNext = &link};
            CHECK(hk_GetPipelineKeyKHR(device, &w, &key) == VK_SUCCESS);
            VkPipelineBinaryCreateInfoKHR miss = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
               .pPipelineCreateInfo = &w};
            out.pipelineBinaryCount = 99;
            CHECK(hk_CreatePipelineBinariesKHR(device, &miss, &alloc, &out) ==
                  VK_PIPELINE_BINARY_MISSING_KHR);
            CHECK(out.pipelineBinaryCount == 0);
         }
         destroy(roundtrip);
         destroy(pipeline);
         vk_common_DestroyPipelineBinaryKHR(device, copy, &alloc);
         vk_common_DestroyPipelineBinaryKHR(device, binaries[library], &alloc);
      }
   }
   CHECK(serialized == 1 && restored == 1);

   /* Multi-raygen pipeline on G17P: serialize and restore two specialized
    * raygen kernels along with their distinct group handle indices. */
   {
      VkShaderModule rgen_mod;
      VkShaderModuleCreateInfo rgen_mi = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(raygen),
         .pCode = raygen,
      };
      CHECK(vk_common_CreateShaderModule(device, &rgen_mi, NULL, &rgen_mod) ==
            VK_SUCCESS);
      VkPipelineShaderStageCreateInfo multi_stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
            .module = rgen_mod,
            .pName = "main",
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
            .module = rgen_mod,
            .pName = "main",
         },
      };
      VkRayTracingShaderGroupCreateInfoKHR multi_groups[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            .generalShader = 0,
            .closestHitShader = VK_SHADER_UNUSED_KHR,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
         },
         {
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            .generalShader = 1,
            .closestHitShader = VK_SHADER_UNUSED_KHR,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
         },
      };
      VkRayTracingPipelineCreateInfoKHR mci = info(0);
      mci.stageCount = 2;
      mci.pStages = multi_stages;
      mci.groupCount = 2;
      mci.pGroups = multi_groups;

      VkPipeline mp;
      CHECK(create(VK_NULL_HANDLE, &mci, &mp) == VK_SUCCESS);
      struct hk_ray_tracing_pipeline *p =
         hk_ray_tracing_pipeline_from_handle(mp);
      CHECK(p->shader == NULL && p->kernel_count == 2);
      CHECK(p->kernels[0].raygen_handle_index == p->groups[0].handle.index);
      CHECK(p->kernels[1].raygen_handle_index == p->groups[1].handle.index);
      CHECK(p->kernels[0].raygen_handle_index !=
            p->kernels[1].raygen_handle_index);

      unsigned prev_ser = serialized, prev_res = restored;
      VkPipelineBinaryKHR bin = capture(mp);
      CHECK(serialized == prev_ser + 2);

      VkPipelineBinaryInfoKHR binfo = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
         .binaryCount = 1,
         .pPipelineBinaries = &bin,
      };
      mci.pNext = &binfo;
      mci.pStages = NULL;
      unsigned prev_b = backends, prev_t = translations;
      VkPipeline mr;
      CHECK(create(VK_NULL_HANDLE, &mci, &mr) == VK_SUCCESS);
      CHECK(backends == prev_b && translations == prev_t);
      CHECK(restored == prev_res + 2);
      struct hk_ray_tracing_pipeline *r =
         hk_ray_tracing_pipeline_from_handle(mr);
      CHECK(r->shader == NULL && r->kernel_count == 2);
      CHECK(r->kernels[0].raygen_handle_index ==
            p->kernels[0].raygen_handle_index);
      CHECK(r->kernels[1].raygen_handle_index ==
            p->kernels[1].raygen_handle_index);

      destroy(mr);
      destroy(mp);
      vk_common_DestroyPipelineBinaryKHR(device, bin, &alloc);
      vk_common_DestroyShaderModule(device, rgen_mod, NULL);
   }

   /* The internal cache is the device's memory cache, weak as hk creates it:
    * a pipeline built without a pipeline cache is available as a binary while
    * it exists. */
   dev.vk.mem_cache = vk_pipeline_cache_create(
      &dev.vk,
      &(struct vk_pipeline_cache_create_info){.force_enable = true,
                                              .skip_disk_cache = true,
                                              .weak_ref = true},
      NULL);
   CHECK(dev.vk.mem_cache);
   pdev.vk.properties.pipelineBinaryInternalCache = true;
   /* The last stage above (callable, one general group). */
   for (unsigned library = 0; library < 2; ++library) {
      VkRayTracingPipelineCreateInfoKHR ci = info(library ? LIB : 0);
      VkPipelineCreateInfoKHR w = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR, .pNext = &ci};
      VkPipelineBinaryCreateInfoKHR from_cache = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
         .pPipelineCreateInfo = &w};
      VkPipelineBinaryHandlesInfoKHR out = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
      CHECK(hk_CreatePipelineBinariesKHR(device, &from_cache, &alloc, &out) ==
            VK_PIPELINE_BINARY_MISSING_KHR);
      VkPipeline pipeline;
      CHECK(create(VK_NULL_HANDLE, &ci, &pipeline) == VK_SUCCESS);
      CHECK(hk_CreatePipelineBinariesKHR(device, &from_cache, &alloc, &out) ==
            VK_SUCCESS);
      CHECK(out.pipelineBinaryCount == 1);
      VkPipelineBinaryKHR binary = VK_NULL_HANDLE;
      out.pPipelineBinaries = &binary;
      CHECK(hk_CreatePipelineBinariesKHR(device, &from_cache, &alloc, &out) ==
            VK_SUCCESS);
      CHECK(binary);
      destroy(pipeline);
      /* The weak entry left with the last pipeline holding it. */
      VkPipelineBinaryHandlesInfoKHR gone = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
      CHECK(hk_CreatePipelineBinariesKHR(device, &from_cache, &alloc, &gone) ==
            VK_PIPELINE_BINARY_MISSING_KHR);
      VkPipelineBinaryInfoKHR use = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
         .binaryCount = 1,
         .pPipelineBinaries = &binary};
      ci.pNext = &use;
      unsigned b = backends;
      CHECK(create(VK_NULL_HANDLE, &ci, &pipeline) == VK_SUCCESS);
      CHECK(backends == b);
      destroy(pipeline);
      vk_common_DestroyPipelineBinaryKHR(device, binary, &alloc);
   }
   vk_pipeline_cache_destroy(dev.vk.mem_cache, NULL);
   dev.vk.mem_cache = NULL;
   hk_rt_device_finish(&dev);
   CHECK(live_nir == 0 && layout->ref_cnt == 1);
   vk_common_DestroyShaderModule(device, module, NULL);
   vk_pipeline_layout_unref(&dev.vk, layout);
   CHECK(pipeline_allocs == pipeline_frees);
   vk_object_base_finish(&dev.vk.base);
   vk_object_base_finish(&pdev.vk.base);
   glsl_type_singleton_decref();
   puts(
      "PASS: RT executable/library binary transport and recreation; no translation or backend on import");
   return 0;
}
