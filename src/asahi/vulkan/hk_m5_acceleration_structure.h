#pragma once
#include "hk_acceleration_structure.h"

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_BuildAccelerationStructuresKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureKHR(
   VkCommandBuffer commandBuffer, const VkCopyAccelerationStructureInfoKHR *info);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *info);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *info);
VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CopyAccelerationStructureKHR(VkDevice _device,
                                VkDeferredOperationKHR deferredOperation,
                                const VkCopyAccelerationStructureInfoKHR *pInfo);
VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CopyAccelerationStructureToMemoryKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo);
VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CopyMemoryToAccelerationStructureKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo);
VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CreateAccelerationStructureKHR(VkDevice device,
   const VkAccelerationStructureCreateInfoKHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out);
VKAPI_ATTR VkResult VKAPI_CALL hk_m5_backend_CreateAccelerationStructure2KHR(
   VkDevice device, const VkAccelerationStructureCreateInfo2KHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out);
VkResult hk_m5_backend_register_as(VkDevice device,
                                   const VkAllocationCallbacks *alloc,
                                   VkAccelerationStructureKHR *out);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_DestroyAccelerationStructureKHR(VkDevice device, VkAccelerationStructureKHR handle,
                                   const VkAllocationCallbacks *alloc);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetAccelerationStructureBuildSizesKHR(
   VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts,
   VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL
hk_m5_backend_GetAccelerationStructureDeviceAddressKHR(
   VkDevice _device, const VkAccelerationStructureDeviceAddressInfoKHR *info);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice _device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility);
VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_WriteAccelerationStructuresPropertiesKHR(
   VkDevice _device, uint32_t accelerationStructureCount,
   const VkAccelerationStructureKHR *pAccelerationStructures,
   VkQueryType queryType, size_t dataSize, void *pData, size_t stride);
VkResult
hk_m5_backend_cmd_build_agx3_from_ir(VkCommandBuffer command_buffer,
                        const struct hk_agx3_plan_args *args,
                        VkDeviceAddress node_status,
                        VkDeviceAddress envelope_status);
VkResult
hk_m5_backend_device_init_accel_struct_state(struct hk_device *dev);

/* The generated grid and refit data are private to CDM. The shader-write
 * dependency requests a CDM visibility flush, which also makes the
 * indirect grid visible before the next dispatch reads it.
 */
static inline const VkDependencyInfo *
hk_m5_update_barrier_info(void)
{
   static const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   static const VkDependencyInfo dependency = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
   };
   return &dependency;
}

enum hk_m5_direct_refit_mode {
   HK_M5_DIRECT_REFIT_GENERIC,
   HK_M5_DIRECT_REFIT_F32,
   HK_M5_DIRECT_REFIT_F16,
   HK_M5_DIRECT_REFIT_MODE_COUNT,
};

struct hk_m5_direct_refit_batch {
   uint32_t *order;
   uint32_t count;
};

uint32_t hk_m5_partition_updates(
   const struct vk_acceleration_structure_build_state *states,
   uint32_t *order, uint32_t count, uint32_t *bottom,
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT]);
void
hk_m5_native_build_config(VkDevice device,
                          struct vk_acceleration_structure_build_state *state);
VkDeviceSize
hk_m5_get_as_size(VkDevice _device,
                  const struct vk_acceleration_structure_build_state *state);
VkDeviceSize
hk_m5_encode_scratch_size(VkDevice _device,
                          const struct vk_acceleration_structure_build_state *state);
VkDeviceSize
hk_m5_update_scratch_size(VkDevice device,
                          const struct vk_acceleration_structure_build_state *state);

struct nir_shader;
VkResult
hk_m5_direct_refit_stage_to_nir(struct vk_device *device,
                                const VkPipelineShaderStageCreateInfo *stage,
                                struct nir_shader **nir);
