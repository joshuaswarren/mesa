/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "drm-uapi/asahi_drm.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HK_DRM_MAX_FRAGMENT_ATTACHMENTS 20

struct hk_drm_attachment_set {
   struct drm_asahi_attachment list[HK_DRM_MAX_FRAGMENT_ATTACHMENTS];
   uint32_t count;
   bool complete;
};

struct hk_drm_command_span {
   size_t end_offset;
   size_t first_hardware_offset;
   unsigned hardware_count;
   unsigned render_count;
   unsigned compute_count;
};

struct hk_drm_render_resource_specs {
   uint64_t bg;
   uint64_t eot;
   uint64_t partial_bg;
   uint64_t partial_eot;
};

uint32_t hk_drm_g17p_zls_pixels(uint32_t width, uint32_t height,
                                uint64_t depth_base, uint64_t depth_meta,
                                uint64_t stencil_base, uint64_t stencil_meta);

uint32_t hk_drm_m5_zls_pixels(uint32_t width, uint32_t height,
                              uint64_t depth_base, uint64_t depth_meta,
                              uint64_t stencil_base, uint64_t stencil_meta);

uint32_t hk_drm_g17p_depth_clear(uint32_t depth_clear,
                                 uint64_t depth_base, uint64_t depth_meta,
                                 uint64_t stencil_base, uint64_t stencil_meta);

void hk_drm_render_resource_specs_pack(
   const struct hk_drm_render_resource_specs *specs,
   struct drm_asahi_cmd_render *cmd);

unsigned hk_drm_submit_command_limit(bool batch_enabled,
                                     uint32_t kernel_limit);

uint16_t hk_drm_render_command_size(bool native, bool exact_prior);

bool hk_drm_compute_command_g18_pack(
   uint64_t kernel_features, const struct drm_asahi_cmd_compute *base,
   const struct drm_asahi_g18_compute_resources *resources,
   struct drm_asahi_cmd_compute_g18 *out, uint16_t *size_out);

void hk_drm_attachment_set_init(struct hk_drm_attachment_set *set);

static inline void
hk_drm_attachment_set_copy(struct hk_drm_attachment_set *dst,
                           const struct hk_drm_attachment_set *src)
{
   if (!dst || !src)
      return;

   const bool overflow = src->count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS;
   const uint32_t count =
      overflow ? HK_DRM_MAX_FRAGMENT_ATTACHMENTS : src->count;
   const bool complete = src->complete && !overflow;
   if (count)
      memmove(dst->list, src->list, (size_t)count * sizeof(src->list[0]));
   dst->count = count;
   dst->complete = complete;
}

bool hk_drm_attachment_set_add(struct hk_drm_attachment_set *set,
                               uint64_t pointer, uint64_t size);

bool hk_drm_attachment_set_can_add(const struct hk_drm_attachment_set *set,
                                   const struct drm_asahi_attachment *attachments,
                                   uint32_t count, uint32_t limit);

bool hk_drm_next_command_span(const void *cmdbuf, size_t cmdbuf_size,
                              size_t start_offset, unsigned hardware_limit,
                              struct hk_drm_command_span *span);
