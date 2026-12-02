/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify hk_GetPhysicalDeviceQueueFamilyProperties2() populates
 * VkQueueFamilyOwnershipTransferPropertiesKHR for VK_KHR_maintenance9.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "asahi/vulkan/hk_entrypoints.h"
#include "asahi/vulkan/hk_physical_device.h"

static void
check_queue_family_count(uint8_t family_count, uint32_t expected_mask)
{
   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.queue_family_count = family_count;
   pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = 8,
   };
   if (family_count > 1) {
      pdev.queue_families[1] = (struct hk_queue_family){
         .queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
         .queue_count = 8,
      };
   }
   if (family_count > 2) {
      pdev.queue_families[2] = (struct hk_queue_family){
         .queue_flags = VK_QUEUE_TRANSFER_BIT,
         .queue_count = 8,
      };
   }

   VkPhysicalDevice handle = hk_physical_device_to_handle(&pdev);
   uint32_t count = 0;
   hk_GetPhysicalDeviceQueueFamilyProperties2(handle, &count, NULL);
   assert(count == family_count);

   VkQueueFamilyOwnershipTransferPropertiesKHR transfer[3];
   VkQueueFamilyGlobalPriorityPropertiesKHR prio[3];
   VkQueueFamilyProperties2 props[3];
   for (uint32_t i = 0; i < family_count; ++i) {
      transfer[i] = (VkQueueFamilyOwnershipTransferPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR,
         .optimalImageTransferToQueueFamilies = 0,
      };
      prio[i] = (VkQueueFamilyGlobalPriorityPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR,
         .pNext = &transfer[i],
      };
      props[i] = (VkQueueFamilyProperties2){
         .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
         .pNext = &prio[i],
      };
   }

   hk_GetPhysicalDeviceQueueFamilyProperties2(handle, &count, props);
   assert(count == family_count);

   for (uint32_t i = 0; i < family_count; ++i) {
      assert(props[i].queueFamilyProperties.queueFlags ==
             pdev.queue_families[i].queue_flags);
      assert(props[i].queueFamilyProperties.queueCount ==
             pdev.queue_families[i].queue_count);
      assert(prio[i].priorityCount == 3);
      assert(transfer[i].optimalImageTransferToQueueFamilies == expected_mask);
   }
}

int
main(void)
{
   check_queue_family_count(1, 0x1u);
   check_queue_family_count(3, 0x7u);
   printf("PASS hk_queue_family_transfer_test\n");
   return 0;
}
