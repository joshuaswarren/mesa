/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image_view.h"

int
main(void)
{
   static struct hk_device dev;
   static struct hk_cmd_buffer cmd;
   dev.dev.chip = AGX_CHIP_G16G;
   cmd.vk.base.device = &dev.vk;
   VkRenderingAttachmentInfo att[HK_MAX_RTS] = {0};
   for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
      att[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   }
   VkRenderingInfo info = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                           .pColorAttachments = att};
   const unsigned empty_size = hk_g17p_bg_eot_cache_get(&cmd, &info, false)->key_size;
   info.colorAttachmentCount = 1;
   struct hk_g17p_bg_eot_cache_entry *one =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);
   const unsigned slot_size = one->key_size - empty_size;
   assert(slot_size > 0);
   att[1].clearValue.color.uint32[0] = 1;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == one);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, true) != one);

   info.colorAttachmentCount = HK_MAX_RTS;
   struct hk_g17p_bg_eot_cache_entry *all =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);
   assert(all->key_size == empty_size + HK_MAX_RTS * slot_size);
   att[HK_MAX_RTS - 1].clearValue.color.uint32[3]++;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != all);
   /* Slot 0 is unused. Changing only the resolve target or only the
    * resolve mode of the live attachment in slot 1 needs a different key.
    */
   struct hk_image_view color = {0}, resolve_a = {0}, resolve_b = {0};
   color.vk.base.type = resolve_a.vk.base.type = resolve_b.vk.base.type =
      VK_OBJECT_TYPE_IMAGE_VIEW;
   info.colorAttachmentCount = 2;
   att[1].imageView = hk_image_view_to_handle(&color);
   att[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   att[1].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   att[1].resolveImageView = hk_image_view_to_handle(&resolve_a);
   att[1].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
   struct hk_g17p_bg_eot_cache_entry *resolve =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);

   att[1].resolveImageView = hk_image_view_to_handle(&resolve_b);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != resolve);
   att[1].resolveImageView = hk_image_view_to_handle(&resolve_a);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == resolve);
   att[1].resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != resolve);
   return 0;
}
