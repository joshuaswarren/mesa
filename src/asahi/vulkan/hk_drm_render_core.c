/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_drm_render_core.h"

#include <string.h>

static uint32_t
low32(uint64_t value)
{
   return (uint32_t)value;
}

static uint32_t
high32(uint64_t value)
{
   return (uint32_t)(value >> 32);
}

static bool
hk_drm_g17p_has_zls_storage(uint64_t depth_base, uint64_t depth_meta,
                            uint64_t stencil_base, uint64_t stencil_meta)
{
   return (depth_base | depth_meta | stencil_base | stencil_meta) != 0;
}

uint32_t
hk_drm_g17p_zls_pixels(uint32_t width, uint32_t height,
                       uint64_t depth_base, uint64_t depth_meta,
                       uint64_t stencil_base, uint64_t stencil_meta)
{
   /* Native G17P keeps ISP_ZLS_PIXELS zero when there is no depth/stencil
    * storage.  Zero is a special inactive encoding, not minus-one 1x1. */
   if (!hk_drm_g17p_has_zls_storage(depth_base, depth_meta, stencil_base,
                                    stencil_meta))
      return 0;

   if (width == 0 || width > 0x8000u || height == 0 || height > 0x8000u)
      return 0;

   return (width - 1u) | ((height - 1u) << 15);
}

uint32_t
hk_drm_m5_zls_pixels(uint32_t width, uint32_t height,
                     uint64_t depth_base, uint64_t depth_meta,
                     uint64_t stencil_base, uint64_t stencil_meta)
{
   if (!hk_drm_g17p_has_zls_storage(depth_base, depth_meta, stencil_base,
                                    stencil_meta))
      return 0;

   if (width == 0 || width > 0x10000u || height == 0 || height > 0x10000u)
      return 0;

   return (width - 1u) | ((height - 1u) << 16);
}

uint32_t
hk_drm_g17p_depth_clear(uint32_t depth_clear,
                        uint64_t depth_base, uint64_t depth_meta,
                        uint64_t stencil_base, uint64_t stencil_meta)
{
   return hk_drm_g17p_has_zls_storage(depth_base, depth_meta, stencil_base,
                                      stencil_meta)
             ? depth_clear
             : UINT32_C(0x3f800000);
}

void
hk_drm_render_resource_specs_pack(
   const struct hk_drm_render_resource_specs *specs,
   struct drm_asahi_cmd_render *cmd)
{
   if (!specs || !cmd)
      return;

   cmd->bg.rsrc_spec = low32(specs->bg);
   cmd->eot.rsrc_spec = low32(specs->eot);
   cmd->partial_bg.rsrc_spec = low32(specs->partial_bg);
   cmd->partial_eot.rsrc_spec = low32(specs->partial_eot);

   cmd->bg_eot_rsrc_spec_hi = high32(specs->eot);
   cmd->bg_eot_partial_rsrc_spec_hi = high32(specs->partial_eot);
   cmd->bg_rsrc_spec_hi = high32(specs->bg);
   cmd->bg_partial_rsrc_spec_hi = high32(specs->partial_bg);

   const uint32_t high = cmd->bg_eot_rsrc_spec_hi |
                         cmd->bg_eot_partial_rsrc_spec_hi |
                         cmd->bg_rsrc_spec_hi | cmd->bg_partial_rsrc_spec_hi;
   if (high)
      cmd->flags |= DRM_ASAHI_RENDER_RSRC_SPEC_HI;
   else
      cmd->flags &= ~DRM_ASAHI_RENDER_RSRC_SPEC_HI;
}

unsigned
hk_drm_submit_command_limit(bool batch_enabled, uint32_t kernel_limit)
{
   const unsigned userspace_limit = batch_enabled ? 64 : 1;

   if (kernel_limit == 0)
      return 1;

   return userspace_limit < kernel_limit ? userspace_limit : kernel_limit;
}

uint16_t
hk_drm_render_command_size(bool native, bool exact_prior)
{
   if (exact_prior)
      return sizeof(struct drm_asahi_cmd_render_with_prior);

   /* Legacy kernels consume only the fields they know, without skipping an
    * appended tail. Even zero resource-specifier high words would then be
    * parsed as another command. Keep their original packet boundary. The
    * native path's USC window sits at 2^40, so it always needs the high
    * words. */
   return native ? sizeof(struct drm_asahi_cmd_render)
                 : offsetof(struct drm_asahi_cmd_render, bg_eot_rsrc_spec_hi);
}

bool
hk_drm_compute_command_g18_pack(
   uint64_t kernel_features, const struct drm_asahi_cmd_compute *base,
   const struct drm_asahi_g18_compute_resources *resources,
   struct drm_asahi_cmd_compute_g18 *out, uint16_t *size_out)
{
   if (!(kernel_features & DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES) || !base ||
       !out || !size_out)
      return false;

   memset(out, 0, sizeof(*out));
   out->base.legacy = *base;
   out->base.legacy.flags |= DRM_ASAHI_COMPUTE_G18_RESOURCES;
   if (resources)
      out->resources = *resources;
   if (!out->resources.version)
      out->resources.version = 1;
   *size_out = sizeof(*out);
   return true;
}

void
hk_drm_attachment_set_init(struct hk_drm_attachment_set *set)
{
   if (!set)
      return;

   set->count = 0;
   set->complete = true;
}

bool
hk_drm_attachment_set_add(struct hk_drm_attachment_set *set,
                          uint64_t pointer, uint64_t size)
{
   if (!set)
      return false;

   if (set->count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS) {
      set->count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS;
      set->complete = false;
      return false;
   }

   if (!pointer || !size || size > UINT64_MAX - pointer) {
      set->complete = false;
      return false;
   }

   uint64_t start = pointer;
   uint64_t end = pointer + size;

   /* Coalesce duplicate, overlapping, and adjacent image spans. Vulkan may
    * bind depth/stencil planes or several image views into the same memory
    * allocation, and the UAPI has a finite attachment count. */
   for (uint32_t i = 0; i < set->count;) {
      const uint64_t current_start = set->list[i].pointer;
      const uint64_t current_size = set->list[i].size;
      if (!current_start || !current_size ||
          current_size > UINT64_MAX - current_start) {
         set->complete = false;
         return false;
      }

      const uint64_t current_end = current_start + current_size;
      if (end < current_start || current_end < start) {
         i++;
         continue;
      }

      start = start < current_start ? start : current_start;
      end = end > current_end ? end : current_end;
      set->list[i] = set->list[--set->count];
   }

   if (set->count >= HK_DRM_MAX_FRAGMENT_ATTACHMENTS) {
      set->complete = false;
      return false;
   }

   set->list[set->count++] = (struct drm_asahi_attachment){
      .pointer = start,
      .size = end - start,
   };
   return true;
}

bool
hk_drm_attachment_set_can_add(const struct hk_drm_attachment_set *set,
                              const struct drm_asahi_attachment *attachments,
                              uint32_t count, uint32_t limit)
{
   if (!set || !set->complete || set->count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       (count && !attachments))
      return false;

   struct hk_drm_attachment_set trial;
   hk_drm_attachment_set_copy(&trial, set);
   for (uint32_t i = 0; i < count; ++i) {
      if (!attachments[i].pointer && !attachments[i].size)
         continue;
      if (!hk_drm_attachment_set_add(&trial, attachments[i].pointer,
                                     attachments[i].size))
         return false;
   }
   return trial.complete && trial.count <= limit;
}

static bool
hk_drm_command_is_attachment(uint16_t type)
{
   return type == DRM_ASAHI_SET_VERTEX_ATTACHMENTS ||
          type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS ||
          type == DRM_ASAHI_SET_COMPUTE_ATTACHMENTS;
}

bool
hk_drm_next_command_span(const void *cmdbuf, size_t cmdbuf_size,
                         size_t start_offset, unsigned hardware_limit,
                         struct hk_drm_command_span *span)
{
   if (!cmdbuf || !span || !hardware_limit || start_offset > cmdbuf_size)
      return false;

   *span = (struct hk_drm_command_span){
      .end_offset = start_offset,
      .first_hardware_offset = SIZE_MAX,
   };

   struct hk_drm_command_span result = *span;
   const uint8_t *bytes = cmdbuf;
   size_t offset = start_offset;
   while (result.hardware_count < hardware_limit) {
      if (cmdbuf_size - offset < sizeof(struct drm_asahi_cmd_header))
         return false;

      struct drm_asahi_cmd_header header;
      memcpy(&header, bytes + offset, sizeof(header));
      const size_t remaining = cmdbuf_size - offset - sizeof(header);
      if (header.size > remaining)
         return false;
      const size_t command_size = sizeof(header) + (size_t)header.size;

      const bool render = header.cmd_type == DRM_ASAHI_CMD_RENDER;
      const bool compute = header.cmd_type == DRM_ASAHI_CMD_COMPUTE;
      if (render || compute) {
         if (result.first_hardware_offset == SIZE_MAX)
            result.first_hardware_offset = offset;
         result.hardware_count++;
         result.render_count += render;
         result.compute_count += compute;
      } else if (hk_drm_command_is_attachment(header.cmd_type)) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_attachment) != 0)
            return false;
      } else if (header.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_render_program) != 0)
            return false;
      } else if (header.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES_V2) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_render_program_v2) != 0)
            return false;
      } else if (header.cmd_type == DRM_ASAHI_SET_COMPUTE_RESOURCES) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_compute_program) != 0)
            return false;
      } else {
         return false;
      }

      offset += command_size;
   }

   result.end_offset = offset;
   *span = result;
   return true;
}
