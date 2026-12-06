/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_drm_render_core.h"

#include <string.h>

#define HK_DRM_GPU_VA_LIMIT (UINT64_C(1) << 48)

static bool
hk_drm_ranges_overlap(const void *a, size_t a_size,
                      const void *b, size_t b_size)
{
   if (!a || !b || !a_size || !b_size)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start == b_start)
      return true;
   if (a_start < b_start)
      return b_start - a_start < a_size;
   return a_start - b_start < b_size;
}

static bool
hk_drm_attachment_span_valid(uint64_t pointer, uint64_t size)
{
   return pointer && size && pointer < HK_DRM_GPU_VA_LIMIT &&
          size <= HK_DRM_GPU_VA_LIMIT - pointer;
}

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

   const struct hk_drm_render_resource_specs in = *specs;

   cmd->bg.rsrc_spec = low32(in.bg);
   cmd->eot.rsrc_spec = low32(in.eot);
   cmd->partial_bg.rsrc_spec = low32(in.partial_bg);
   cmd->partial_eot.rsrc_spec = low32(in.partial_eot);

   cmd->bg_eot_rsrc_spec_hi = high32(in.eot);
   cmd->bg_eot_partial_rsrc_spec_hi = high32(in.partial_eot);
   cmd->bg_rsrc_spec_hi = high32(in.bg);
   cmd->bg_partial_rsrc_spec_hi = high32(in.partial_bg);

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
       !out || !size_out ||
       hk_drm_ranges_overlap(out, sizeof(*out), size_out, sizeof(*size_out)))
      return false;

   struct drm_asahi_cmd_compute_g18 staged;
   memset(&staged, 0, sizeof(staged));
   staged.base.legacy = *base;
   staged.base.legacy.flags |= DRM_ASAHI_COMPUTE_G18_RESOURCES;
   if (resources)
      staged.resources = *resources;
   if (!staged.resources.version)
      staged.resources.version = 1;

   *out = staged;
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

   if (!hk_drm_attachment_span_valid(pointer, size)) {
      set->complete = false;
      return false;
   }

   struct hk_drm_attachment_set staged = {0};
   hk_drm_attachment_set_copy(&staged, set);

   uint64_t start = pointer;
   uint64_t end = pointer + size;

   /* Coalesce duplicate, overlapping, and adjacent image spans. Vulkan may
    * bind depth/stencil planes or several image views into the same memory
    * allocation, and the UAPI has a finite attachment count. */
   for (uint32_t i = 0; i < staged.count;) {
      const uint64_t current_start = staged.list[i].pointer;
      const uint64_t current_size = staged.list[i].size;
      if (!hk_drm_attachment_span_valid(current_start, current_size)) {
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
      staged.list[i] = staged.list[--staged.count];
   }

   if (staged.count >= HK_DRM_MAX_FRAGMENT_ATTACHMENTS) {
      set->complete = false;
      return false;
   }

   staged.list[staged.count++] = (struct drm_asahi_attachment){
      .pointer = start,
      .size = end - start,
   };
   hk_drm_attachment_set_copy(set, &staged);
   return true;
}

bool
hk_drm_attachment_set_can_add(const struct hk_drm_attachment_set *set,
                              const struct drm_asahi_attachment *attachments,
                              uint32_t count, uint32_t limit)
{
   if (!set || set->count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       (count && !attachments))
      return false;

   struct hk_drm_attachment_set trial = {0};
   hk_drm_attachment_set_copy(&trial, set);
   for (uint32_t i = 0; i < trial.count; ++i) {
      if (!hk_drm_attachment_span_valid(trial.list[i].pointer,
                                        trial.list[i].size))
         return false;
   }
   for (uint32_t i = 0; i < count; ++i) {
      if (!attachments[i].pointer || !attachments[i].size)
         continue;
      if (!hk_drm_attachment_set_add(&trial, attachments[i].pointer,
                                     attachments[i].size))
         return false;
   }
   return trial.count <= limit;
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

   const struct hk_drm_command_span empty = {
      .end_offset = start_offset,
      .first_hardware_offset = SIZE_MAX,
   };
   struct hk_drm_command_span result = empty;
   const uint8_t *bytes = cmdbuf;
   size_t offset = start_offset;
   while (result.hardware_count < hardware_limit) {
      if (cmdbuf_size - offset < sizeof(struct drm_asahi_cmd_header)) {
         *span = empty;
         return false;
      }

      struct drm_asahi_cmd_header header;
      memcpy(&header, bytes + offset, sizeof(header));
      const size_t remaining = cmdbuf_size - offset - sizeof(header);
      if (header.size > remaining) {
         *span = empty;
         return false;
      }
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
             header.size % sizeof(struct drm_asahi_attachment) != 0) {
            *span = empty;
            return false;
         }
      } else if (header.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_render_program) != 0) {
            *span = empty;
            return false;
         }
      } else if (header.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES_V2) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_render_program_v2) != 0) {
            *span = empty;
            return false;
         }
      } else if (header.cmd_type == DRM_ASAHI_SET_COMPUTE_RESOURCES) {
         if (header.vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.cdm_barrier != DRM_ASAHI_BARRIER_NONE ||
             header.size % sizeof(struct drm_asahi_compute_program) != 0) {
            *span = empty;
            return false;
         }
      } else {
         *span = empty;
         return false;
      }

      offset += command_size;
   }

   result.end_offset = offset;
   *span = result;
   return true;
}
