/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include <assert.h>
#include "c11/threads.h"
#include "agx_abi.h"
#include "agx_bg_eot.h"
#include "agx_bo.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "asahi/compiler/agx3_graphics_program.h"
#include "agx_device.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "agx_ppp.h"
#include "agx_hal200_draw_state.h"
#include "agx_ppp_hal200_graphics_core.h"
#include "agx_ppp_hal300_graphics_core.h"
#include "hk_ppp_state.h"
#include "hk_device_memory.h"
#include "util/u_atomic.h"
#include "util/half_float.h"
#include "util/format_r11g11b10f.h"
#include "agx_vdm_state_core.h"
#include "agx_ppp_hal300_depth_bias_scissor_core.h"
#include "agx_ppp_hal300_graphics_core.h"
#include "agx_ppp_viewport_payload_core.h"
#include "agx_tilebuffer.h"
#include "agx_usc.h"
#include "agx_uvs.h"
#include "agx_vdm_barrier_core.h"
#include "agx_vdm_hal200_bind_tail_core.h"
#include "agx_vdm_hal200_direct_draw_core.h"
#include "agx_vdm_ppp_state_core.h"

#include "agx_vdm_stream_link_core.h"
#include "agx_vdm_stream_terminate_core.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_native_vertex_template.h"
#include "hk_frame_anatomy.h"
#include "asahi/lib/agx_vdm_mesh_core.h"
#include "asahi/lib/agx_chip_caps.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_inline_blend_layout.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_g17p_ppp_indices.h"
#include "hk_g17p_full_frame_scissor.h"
#include "hk_g17p_draw_state_upload.h"
#include "hk_agx3_vdm_decode.h"
#include "hk_zls_stride.h"
#include "hk_g17p_restart_state.h"
#include "hk_physical_device.h"
#include "hk_private.h"
#include "asahi/lib/agx_m5_va.h"
#include "hk_shader.h"
#include "hk_partial_mrt_hsr.h"
#include "hk_pass_merge.h"
#include "hk_native_write_class.h"
#include "hk_g17p_patch.h"
#include "util/disk_cache.h"
#include "agx_debug.h"
#include "asahi/lib/agx3_g17p_grid_helper_core.h"
#include "asahi/compiler/agx3_transcode.h"

#include "asahi/genxml/agx_pack.h"
#include "asahi/libagx/compression.h"
#include "hk_g17p_decompress.h"
#include "hk_native_descriptor_pack.h"
#include "asahi/libagx/libagx.h"
#include "asahi/libagx/query.h"
#include "asahi/libagx/tessellator.h"
#include "poly/geometry.h"
#include "util/blend.h"
#include "util/format/format_utils.h"
#include "util/format/u_formats.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_prim.h"
#include "vulkan/vulkan_core.h"
#include "layout.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "nir.h"
#include "nir_builder.h"
#include "util/blob.h"
#include "nir_serialize.h"
#include "nir_intrinsics.h"
#include "nir_lower_blend.h"
#include "nir_xfb_info.h"
#include "pool.h"
#include "shader_enums.h"
#include "vk_blend.h"

#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_pipeline.h"
#include "vk_render_pass.h"
#include "vk_shader.h"
#include "vk_standard_sample_locations.h"
#include "vk_util.h"
#include "util/set.h"

#define IS_DIRTY(bit) BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_##bit)

#define IS_SHADER_DIRTY(bit)                                                   \
   (cmd->state.gfx.shaders_dirty & BITFIELD_BIT(MESA_SHADER_##bit))

#define IS_LINKED_DIRTY(bit)                                                   \
   (cmd->state.gfx.linked_dirty & BITFIELD_BIT(MESA_SHADER_##bit))

static void hk_flush_shaders(struct hk_cmd_buffer *cmd);
static uint64_t hk_heap(struct hk_cmd_buffer *cmd);
static enum mesa_prim hk_gs_in_prim(struct hk_cmd_buffer *cmd);

static uint64_t hk_upload_geometry_params(struct hk_cmd_buffer *cmd,
                                          struct agx_draw draw);
static void hk_init_tess_params(struct hk_cmd_buffer *cmd,
                                struct poly_tess_params *out);
static void hk_flush_dynamic_state(
   struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint32_t draw_id,
   struct agx_draw draw, bool ordinary_draw_path,
   bool *g17p_native_bind_tail_emitted_out);

/* CTS coverage of indirect draws is pretty bad, so it's helpful to be able to
 * get some extra smoke testing.
 */
#define HK_TEST_INDIRECTS (0)

UNUSED static inline void
print_draw(struct agx_draw d, FILE *fp)
{
   if (agx_is_indirect(d.b))
      fprintf(fp, "indirect (buffer %" PRIx64 "):", d.b.ptr);
   else
      fprintf(fp, "direct (%ux%u):", d.b.count[0], d.b.count[1]);

   if (d.index_size)
      fprintf(fp, " index_size=%u", agx_index_size_to_B(d.index_size));
   else
      fprintf(fp, " non-indexed");

   if (d.restart)
      fprintf(fp, " restart");

   if (d.index_bias)
      fprintf(fp, " index_bias=%u", d.index_bias);

   if (d.start)
      fprintf(fp, " start=%u", d.start);

   if (d.start_instance)
      fprintf(fp, " start_instance=%u", d.start_instance);

   fprintf(fp, "\n");
}

static bool
hk_rast_discard(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   if (dyn->rs.rasterizer_discard_enable)
      return true;

   /* A non-zero rasterization stream acts as a rasterizer discard unless
    * there's a multistream geometry shader bound.
    */
   if (dyn->rs.rasterization_stream != 0) {
      struct hk_api_shader *gs = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
      return !gs || !gs->variants[HK_GS_VARIANT_COUNT].info.gs.multistream;
   }

   return false;
}

/* Report address of an active VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT query
 * on @stream, or 0. Meta draws are not counted. */
static uint64_t
hk_prims_generated_addr(struct hk_cmd_buffer *cmd, unsigned stream)
{
   return cmd->in_meta ? 0 : cmd->state.gfx.prims_generated_query[stream];
}

static bool
hk_prims_generated_active(struct hk_cmd_buffer *cmd)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cmd->state.gfx.prims_generated_query); ++i) {
      if (hk_prims_generated_addr(cmd, i))
         return true;
   }
   return false;
}

static bool
hk_g17p_xfb_vertex_side_effects(struct hk_cmd_buffer *cmd,
                                struct hk_shader *hw_vs)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   return agx_chip_native_or_m5(dev->dev.chip) &&
          gfx->xfb_enabled && gs && gs->is_passthrough &&
          hw_vs == &gs->variants[HK_GS_VARIANT_RAST];
}

static void
hk_cmd_buffer_dirty_render_pass(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* These depend on color attachment count */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED);

   /* These depend on the depth/stencil format */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);

   /* This may depend on render targets for ESO */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);

   /* This may depend on render targets */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
}

void
hk_cmd_buffer_begin_graphics(struct hk_cmd_buffer *cmd,
                             const VkCommandBufferBeginInfo *pBeginInfo)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
       (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
      char gcbiar_data[VK_GCBIARR_DATA_SIZE(HK_MAX_RTS)];
      const VkRenderingInfo *resume_info =
         vk_get_command_buffer_inheritance_as_rendering_resume(
            cmd->vk.level, pBeginInfo, gcbiar_data);
      if (resume_info) {
         hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), resume_info);
      } else {
         const VkCommandBufferInheritanceRenderingInfo *inheritance_info =
            vk_get_command_buffer_inheritance_rendering_info(cmd->vk.level,
                                                             pBeginInfo);
         assert(inheritance_info);

         hk_cmd_mark_gfx_used(cmd);

         struct hk_rendering_state *render = &cmd->state.gfx.render;
         render->flags = inheritance_info->flags;
         render->area = (VkRect2D){};
         render->layer_count = 0;
         render->view_mask = inheritance_info->viewMask;
         render->tilebuffer.nr_samples = inheritance_info->rasterizationSamples;

         render->color_att_count = inheritance_info->colorAttachmentCount;
         for (uint32_t i = 0; i < render->color_att_count; i++) {
            render->color_att[i].vk_format =
               inheritance_info->pColorAttachmentFormats[i];
         }
         render->depth_att.vk_format = inheritance_info->depthAttachmentFormat;
         render->stencil_att.vk_format =
            inheritance_info->stencilAttachmentFormat;

         const VkRenderingAttachmentLocationInfoKHR att_loc_info_default = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
            .colorAttachmentCount = inheritance_info->colorAttachmentCount,
         };
         const VkRenderingAttachmentLocationInfoKHR *att_loc_info =
            vk_get_command_buffer_rendering_attachment_location_info(
               cmd->vk.level, pBeginInfo);
         if (att_loc_info == NULL)
            att_loc_info = &att_loc_info_default;

         vk_cmd_set_rendering_attachment_locations(&cmd->vk, att_loc_info);

         hk_cmd_buffer_dirty_render_pass(cmd);
      }
   }
}

void
hk_cmd_invalidate_graphics_state(struct hk_cmd_buffer *cmd)
{
   if (!cmd->used_gfx)
      return;
   /* From the Vulkan 1.3.275 spec:
    *
    *    "...There is one exception to this rule - if the primary command
    *    buffer is inside a render pass instance, then the render pass and
    *    subpass state is not disturbed by executing secondary command
    *    buffers."
    *
    * We need to reset everything EXCEPT the render pass state.
    *
    * Active queries are not bound state either: a query begun in the primary
    * stays active across vkCmdExecuteCommands and must also count the
    * primary's later commands, so keep every active query binding.
    */
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_push_descriptor_set *push[HK_MAX_SETS];
   memcpy(push, gfx->descriptors.push, sizeof(push));
   const uint64_t pipeline_stats = gfx->descriptors.root.draw.pipeline_stats;
   const VkQueryPipelineStatisticFlags pipeline_stats_flags =
      gfx->descriptors.root.draw.pipeline_stats_flags;
   const uint64_t mesh_prims_query = gfx->descriptors.root.mesh_prims_query;
   uint64_t xfb_query[ARRAY_SIZE(gfx->xfb_query)];
   uint64_t prims_generated_query[ARRAY_SIZE(gfx->prims_generated_query)];
   memcpy(xfb_query, gfx->xfb_query, sizeof(xfb_query));
   memcpy(prims_generated_query, gfx->prims_generated_query,
          sizeof(prims_generated_query));
   const enum agx_visibility_mode occlusion_mode = gfx->occlusion.mode;
   const uint16_t occlusion_index = gfx->occlusion.index;
   struct hk_query_pool *occlusion_pending_pool = gfx->occlusion.pending_pool;
   const uint32_t occlusion_pending_query = gfx->occlusion.pending_query;

   /* Invalidate all bound graphics state around:
    * - gfx->render (preserved across vkCmdExecuteCommands inside a render pass)
    * - gfx->descriptors (cleared via hk_descriptor_state_reset)
    * - the contiguous guarded graphics caches [g17p_ioto, g17p_spilled_rt_descs],
    *   preserving ONLY self-validating shader-keyed / pure memos
    *   (g17p_launch[], g17p_ioto[].admit, vb_format_memo[]) while explicitly
    *   clearing every draw/bind-dependent cache tag
    * - direct_draw_fast at the tail (cleared via its valid/unsupported tags).
    * Keep cmd->g17p_gfx_caches_used intact so command-buffer reset still clears
    * the surviving g17p_launch[] and g17p_ioto[].admit entries. */
   const size_t render_off = offsetof(struct hk_graphics_state, render);
   const size_t desc_off = offsetof(struct hk_graphics_state, descriptors);
   const size_t after_desc = desc_off + sizeof(gfx->descriptors);
   const size_t caches_start = offsetof(struct hk_graphics_state, g17p_ioto);
   const size_t caches_end =
      offsetof(struct hk_graphics_state, g17p_spilled_rt_descs) +
      sizeof(gfx->g17p_spilled_rt_descs);
   const size_t direct_fast_off =
      offsetof(struct hk_graphics_state, direct_draw_fast);
   static_assert(offsetof(struct hk_graphics_state, render) +
                       sizeof(((struct hk_graphics_state *)0)->render) <=
                    offsetof(struct hk_graphics_state, descriptors) &&
                 offsetof(struct hk_graphics_state, descriptors) +
                       sizeof(((struct hk_graphics_state *)0)->descriptors) <=
                    offsetof(struct hk_graphics_state, root_fragment_snapshot_cpu) &&
                 offsetof(struct hk_graphics_state, root_fragment_snapshot_cpu) <
                    offsetof(struct hk_graphics_state, g17p_ioto) &&
                 offsetof(struct hk_graphics_state, fs_root_fragment_snapshot_cpu) <
                    offsetof(struct hk_graphics_state, g17p_ioto),
                 "render, descriptors, and snapshot guards must precede skipped caches");
   static_assert(offsetof(struct hk_graphics_state, root_fragment_snapshot) >
                    offsetof(struct hk_graphics_state, g17p_ioto) &&
                 offsetof(struct hk_graphics_state, fast_link_fs) <
                    offsetof(struct hk_graphics_state, g17p_spilled_rt_descs) &&
                 offsetof(struct hk_graphics_state, _dynamic_vi) >
                    offsetof(struct hk_graphics_state, g17p_spilled_rt_descs) &&
                 offsetof(struct hk_graphics_state, _dynamic_sl) >
                    offsetof(struct hk_graphics_state, _dynamic_vi) &&
                 offsetof(struct hk_graphics_state, direct_draw_fast) >
                    offsetof(struct hk_graphics_state, _dynamic_sl) &&
                 offsetof(struct hk_graphics_state, direct_draw_fast) +
                       sizeof(((struct hk_graphics_state *)0)->direct_draw_fast) ==
                    sizeof(struct hk_graphics_state),
                 "guarded caches and tail dynamic/direct_draw_fast layout mismatch");

   memset(gfx, 0, render_off);
   hk_descriptor_state_reset(&gfx->descriptors, false);
   memset((char *)gfx + after_desc, 0, caches_start - after_desc);
   memset((char *)gfx + caches_end, 0, direct_fast_off - caches_end);
   gfx->direct_draw_fast.valid = false;
   gfx->direct_draw_fast.unsupported_linked_vs = NULL;
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   gfx->g17p_bind_tail_memo.viewport_valid = false;
   gfx->g17p_vdm_update_memo.valid = false;
   gfx->fast_link_vs.valid = false;
   gfx->fast_link_fs.valid = false;
   gfx->fast_link_fs.color_written = 0;
   gfx->fast_link_fs.app_color_written = 0;
   if (cmd->g17p_gfx_caches_used) {
      for (unsigned stage = 0; stage < ARRAY_SIZE(gfx->g17p_ioto); ++stage) {
         gfx->g17p_ioto[stage].loader = NULL;
         gfx->g17p_ioto[stage].inline_push_loader = NULL;
         gfx->g17p_ioto[stage].loader_linked = NULL;
         gfx->g17p_ioto[stage].loader_program = 0;
      }
      for (unsigned i = 0; i < ARRAY_SIZE(gfx->g17p_combined_sampler_pointers);
           ++i)
         gfx->g17p_combined_sampler_pointers[i].valid = false;
      gfx->g17p_spilled_rt_descs.valid = false;
   }
   memset(&cmd->sync.xfer_clean, 0, sizeof(cmd->sync.xfer_clean));
   memcpy(gfx->descriptors.push, push, sizeof(push));
   for (unsigned i = 0; i < HK_MAX_SETS; i++) {
      if (gfx->descriptors.push[i])
         hk_push_descriptor_set_reset_upload(gfx->descriptors.push[i]);
   }
   gfx->descriptors.root.draw.pipeline_stats = pipeline_stats;
   gfx->descriptors.root.draw.pipeline_stats_flags = pipeline_stats_flags;
   gfx->descriptors.root.mesh_prims_query = mesh_prims_query;
   memcpy(gfx->xfb_query, xfb_query, sizeof(xfb_query));
   memcpy(gfx->prims_generated_query, prims_generated_query,
          sizeof(prims_generated_query));
   gfx->occlusion.mode = occlusion_mode;
   gfx->occlusion.index = occlusion_index;
   gfx->occlusion.pending_pool = occlusion_pending_pool;
   gfx->occlusion.pending_query = occlusion_pending_query;

   /* Every bound stage is gone, so vk_graphics_pipeline_cmd_bind() must not
    * elide the application's rebind of the pipeline it last saw (often the
    * one the secondary bound during replay): that left the primary drawing
    * with no vertex shader (VK_ERROR_FEATURE_NOT_PRESENT). */
   cmd->vk.last_graphics_pipeline = NULL;

   /* Dirty after clearing the cached state.  Doing this before memset loses
    * every dirty bit and lets a post-secondary rebind be elided. */
   hk_cmd_buffer_dirty_all(cmd);
}

static void
hk_attachment_init(struct hk_attachment *att,
                   const VkRenderingAttachmentInfo *info)
{
   if (info == NULL || info->imageView == VK_NULL_HANDLE) {
      *att = (struct hk_attachment){
         .iview = NULL,
      };
      return;
   }

   VK_FROM_HANDLE(hk_image_view, iview, info->imageView);
   *att = (struct hk_attachment){
      .flags = vk_get_rendering_attachment_flags(info),
      .vk_format = iview->vk.format,
      .iview = iview,
      .load_op = info->loadOp,
      .store_op = info->storeOp,
      .layout = info->imageLayout,
   };

   if (info->resolveMode != VK_RESOLVE_MODE_NONE) {
      VK_FROM_HANDLE(hk_image_view, res_iview, info->resolveImageView);
      att->resolve_mode = info->resolveMode;
      att->resolve_iview = res_iview;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_GetRenderingAreaGranularityKHR(
   VkDevice device, const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   *pGranularity = (VkExtent2D){.width = 1, .height = 1};
}

static bool
is_attachment_stored(const VkRenderingAttachmentInfo *att)
{
   /* When resolving, we store the intermediate multisampled image as the
    * resolve is a separate control stream. This could be optimized.
    */
   return att->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
          att->resolveMode != VK_RESOLVE_MODE_NONE;
}

static struct agx_bg_eot_shader *
hk_get_bg_eot_shader(struct hk_cmd_buffer *cmd, struct agx_bg_eot_key *key)
{
   enum agx_bg_eot_error error;
   struct agx_bg_eot_shader *shader = agx_get_bg_eot_shader_checked(
      &hk_cmd_buffer_device(cmd)->bg_eot, key, &error);
   if (error == AGX_BG_EOT_HOST_OOM)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   else if (error == AGX_BG_EOT_DEVICE_OOM)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return shader;
}

/* LDSHDR's fetch span saturates from 321 bytes of text on, so a longer
 * program, such as a multi-target mixed-format reload, loads exactly like the
 * main fragment shaders of any size. */
static bool
hk_g17p_bg_eot_shader_supported(const struct agx_bg_eot_shader *shader)
{
   return shader && shader->bo && shader->bo->va && shader->ptr != 0 &&
          shader->info.binary_size > 0 &&
          shader->info.main_offset < shader->info.binary_size &&
          shader->info.main_size <=
             shader->info.binary_size - shader->info.main_offset &&
          !shader->info.has_preamble && shader->info.rodata.size_16 == 0 &&
          shader->info.nr_gprs > 0;
}

/* Packed clear: a single-sample colour clear is packed on the CPU and the
 * background program stores the raw word(s) directly instead of converting
 * floats per pixel. */

/* The Vulkan float-to-UNORM conversion (round to nearest even, clamp, NaN to
 * zero) of one clear component. */
static uint32_t
hk_g17p_unorm8(float x)
{
   return x == x ? (uint32_t)_mesa_float_to_unorm(x, 8) : 0;
}

static inline VkClearColorValue
hk_pack_rgba8_clear_value(const VkClearColorValue *color)
{
   const float *c = color->float32;
   VkClearColorValue packed = {0};
   packed.uint32[0] = hk_g17p_unorm8(c[0]) | (hk_g17p_unorm8(c[1]) << 8) |
                      (hk_g17p_unorm8(c[2]) << 16) |
                      (hk_g17p_unorm8(c[3]) << 24);
   return packed;
}

static inline VkClearColorValue
hk_pack_m5_clear_value(enum pipe_format fmt, const VkClearColorValue *color)
{
   const float *c = color->float32;
   VkClearColorValue packed = {0};
   switch (fmt) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      return hk_pack_rgba8_clear_value(color);
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      packed.uint32[0] = (uint32_t)_mesa_float_to_half(c[0]) |
                         ((uint32_t)_mesa_float_to_half(c[1]) << 16);
      packed.uint32[1] = (uint32_t)_mesa_float_to_half(c[2]) |
                         ((uint32_t)_mesa_float_to_half(c[3]) << 16);
      return packed;
   case PIPE_FORMAT_R16G16_FLOAT:
      packed.uint32[0] = (uint32_t)_mesa_float_to_half(c[0]) |
                         ((uint32_t)_mesa_float_to_half(c[1]) << 16);
      return packed;
   case PIPE_FORMAT_R16_FLOAT:
      packed.uint32[0] = (uint32_t)_mesa_float_to_half(c[0]);
      return packed;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      packed.uint32[0] = float3_to_r11g11b10f(c);
      return packed;
   default:
      UNREACHABLE("Unsupported packed clear format");
   }
}

static inline const struct hk_native_texture_descriptor *
hk_bg_load_texture_desc(const struct hk_image_view *view, bool layered,
                        bool raw32)
{
   if (raw32) {
      assert(view->planes[0].background_raw32);
      return layered ? &view->planes[0].layered_background_raw32_desc
                     : &view->planes[0].background_raw32_desc;
   }
   return layered ? &view->planes[0].layered_background
                  : &view->planes[0].background;
}

struct hk_g17p_bg_eot_dev_cache;

static uint64_t
hk_g17p_bg_eot_upload(struct hk_cmd_buffer *cmd,
                      struct hk_g17p_bg_eot_dev_cache *dc, const void *data,
                      uint32_t size, uint32_t alignment);
static bool
hk_g17p_bg_eot_reserve(struct hk_cmd_buffer *cmd,
                       struct hk_g17p_bg_eot_dev_cache *dc, size_t capacity,
                       const char *label, struct hk_ioto_reservation *r);
static uint64_t
hk_g17p_bg_eot_publish(struct hk_cmd_buffer *cmd,
                       struct hk_g17p_bg_eot_dev_cache *dc,
                       const struct hk_ioto_reservation *r, size_t length);

/* Build the BG or EOT program of an AGX_G17P_MRT_MIXED layout. Only the
 * targets the operation touches are numbered, each keeping its framebuffer
 * tile offset. Reloads are numbered before clears: a reload reads its texture
 * and sampler pointers from uniform halves 0..7, which the clear value of a
 * target zero would otherwise overlap at halves 4..11. */
static struct hk_bg_eot
hk_build_g17p_mixed_bg_eot(struct hk_cmd_buffer *cmd,
                           const struct agx_bg_eot_key *framebuffer_key,
                           const VkRenderingInfo *info, bool store,
                           bool partial_render, bool incomplete_render_area,
                           struct hk_g17p_bg_eot_dev_cache *dc,
                           bool *in_device)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (in_device)
      *in_device = false;
   struct agx_bg_eot_key key = *framebuffer_key;
   memset(key.tib.logical_format, 0, sizeof(key.tib.logical_format));
   memset(key.tib.spilled, 0, sizeof(key.tib.spilled));
   memset(key.tib._offset_B, 0, sizeof(key.tib._offset_B));
   memset(key.op, 0, sizeof(key.op));
   key.mixed_mrt = true;

   const VkRenderingAttachmentInfo *atts[HK_MAX_RTS];
   struct hk_image_view *views[HK_MAX_RTS];
   unsigned logical_rts[HK_MAX_RTS];
   static const enum agx_bg_eot_op order[] = {AGX_BG_LOAD, AGX_BG_CLEAR,
                                              AGX_EOT_STORE};
   unsigned count = 0, reloads = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
      for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
         if (framebuffer_key->op[rt] != order[i])
            continue;

         struct hk_image_view *view = render->color_att[rt].iview;
         if (count == ARRAY_SIZE(views) || rt >= info->colorAttachmentCount ||
             !view ||
             view->vk.image->samples != MAX2(key.tib.nr_samples, 1) ||
             info->pColorAttachments[rt].imageView == VK_NULL_HANDLE) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FORMAT_NOT_SUPPORTED);
            return (struct hk_bg_eot){0};
         }

         key.tib.logical_format[count] = framebuffer_key->tib.logical_format[rt];
         key.tib._offset_B[count] = framebuffer_key->tib._offset_B[rt];
         key.op[count] = order[i];
         atts[count] = &info->pColorAttachments[rt];
         logical_rts[count] = rt;
         views[count++] = view;
         reloads += order[i] == AGX_BG_LOAD;
      }
   }

   /* Resolve-only final EOTs on mixed/subset MRT passes (such as a 5-RT
    * deferred local-read pass with 4 DONT_CARE G-buffers and 1 resolved color
    * target) can resolve directly through single-sample PBE descriptors in EOT
    * instead of storing unresolved MSAA samples and running a post-pass meta
    * resolve. Partial renders and non-eligible passes keep unresolved MSAA
    * stores. */
   bool direct_resolve = false;
   if (store && count > 0) {
      struct hk_agx3_g17p_mixed_resolve_target resolve_targets[HK_MAX_RTS] = {0};
      for (unsigned i = 0; i < count; ++i) {
         const struct hk_image_view *resolve_view =
            render->color_att[logical_rts[i]].resolve_iview;
         const bool resolve_pbe_valid =
            resolve_view && (key.tib.layered
                                ? resolve_view->planes[0].layered_eot_pbe_valid
                                : resolve_view->planes[0].eot_pbe_valid);
         resolve_targets[i] = (struct hk_agx3_g17p_mixed_resolve_target){
            .format = key.tib.logical_format[i],
            .view_format = hk_format_to_pipe_format(views[i]->vk.format),
            .has_resolve_target =
               atts[i]->resolveImageView != VK_NULL_HANDLE &&
               atts[i]->resolveMode != VK_RESOLVE_MODE_NONE &&
               resolve_view != NULL,
            .average_resolve =
               atts[i]->resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT,
            .store_source = atts[i]->storeOp == VK_ATTACHMENT_STORE_OP_STORE,
            .resolve_pbe_valid = resolve_pbe_valid,
            .resolve_format_matches =
               resolve_view && resolve_view->vk.format == views[i]->vk.format,
            .resolve_samples =
               resolve_view ? resolve_view->vk.image->samples : 0,
         };
      }

      const bool suspend_resume =
         hk_render_forbids_direct_resolve(render->flags,
                                          render->resumed_in_cb);
      bool any_unstored_resolve = false;
      unsigned color_and_resolve_views = 0;
      for (unsigned rt = 0; rt < info->colorAttachmentCount; ++rt) {
         const VkRenderingAttachmentInfo *att = &info->pColorAttachments[rt];
         if (att->imageView == VK_NULL_HANDLE)
            continue;
         if (rt < render->color_att_count) {
            color_and_resolve_views += render->color_att[rt].iview != NULL;
            color_and_resolve_views +=
               render->color_att[rt].resolve_iview != NULL;
         }
         if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
             (rt >= HK_MAX_RTS || framebuffer_key->op[rt] != AGX_EOT_STORE))
            any_unstored_resolve = true;
      }

      direct_resolve = hk_agx3_g17p_mixed_direct_color_resolve_supported(
         &framebuffer_key->tib, resolve_targets, count, partial_render,
         incomplete_render_area, suspend_resume, any_unstored_resolve,
         color_and_resolve_views);
   }
   key.multisample_store = store && !direct_resolve && key.tib.nr_samples > 1;

   const unsigned descriptor_generation =
      agx_chip_descriptor_generation(dev->dev.chip);
   if (hk_pbe_descriptor_size(descriptor_generation) !=
          AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE ||
       hk_texture_descriptor_size(descriptor_generation) !=
          AGX_TEXTURE_GEN9_LENGTH ||
       agx_chip_sampler_heap_element_size(dev->dev.chip) != 32) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return (struct hk_bg_eot){0};
   }

   const bool clears = !store && count > reloads;
   if (!store && key.tib.nr_samples == 1) {
      for (unsigned rt = 0; rt < count; ++rt) {
         if (key.op[rt] == AGX_BG_CLEAR &&
             agx_m5_packed_clear_rt_ok(&key.tib, rt))
            key.packed_clear_mask |= BITFIELD_BIT(rt);
         if (key.op[rt] == AGX_BG_LOAD &&
             views[rt]->planes[0].background_raw32 &&
             !key.tib.spilled[rt] &&
             (agx_tilebuffer_offset_B(&key.tib, rt) & 3) == 0)
            key.raw32_load_mask |= BITFIELD_BIT(rt);
      }
   }
   if (clears)
      key.reserved_preamble = 4 + 8 * count;

   struct agx_bg_eot_shader *shader = hk_get_bg_eot_shader(cmd, &key);
   if (!hk_g17p_bg_eot_shader_supported(shader) ||
       (!store && (shader->info.push_count != key.reserved_preamble ||
                   shader->info.uses_txf != (reloads > 0)))) {
      mesa_loge("G17P %s shader declined: supported=%u push=%u want=%u "
                "uses_txf=%u want=%u count=%u reloads=%u samples=%u "
                "layered=%u sample_size=%uB",
                store ? "EOT" : "background",
                hk_g17p_bg_eot_shader_supported(shader),
                shader ? shader->info.push_count : 0,
                key.reserved_preamble,
                shader ? shader->info.uses_txf : 0, reloads > 0, count,
                reloads, key.tib.nr_samples, key.tib.layered,
                key.tib.sample_size_B);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return (struct hk_bg_eot){0};
   }

   const enum agx3_g17p_rt0_bg_op bg_op =
      count == 0         ? AGX3_G17P_RT0_BG_NONE
      : reloads == count ? AGX3_G17P_RT0_BG_RELOAD
      : reloads          ? AGX3_G17P_RT0_BG_CLEAR_RELOAD
                         : AGX3_G17P_RT0_BG_CLEAR;
   const size_t program_capacity =
      count == 0  ? AGX_IOTO_G17P_NO_RESOURCE_PROGRAM_SIZE
      : store     ? (count > 4 ? AGX_IOTO_G17P_OCTA_EOT_PROGRAM_MAX_SIZE
                               : AGX_IOTO_G17P_QUAD_EOT_PROGRAM_MAX_SIZE)
      : count > 4 ? AGX_IOTO_G17P_OCTA_BACKGROUND_PROGRAM_MAX_SIZE
      : bg_op == AGX3_G17P_RT0_BG_CLEAR_RELOAD
         ? AGX_IOTO_G17P_CLEAR_RELOAD_PROGRAM_MAX_SIZE
         : AGX_IOTO_G17P_RT0_RELOAD_PROGRAM_MAX_SIZE;
   struct hk_ioto_reservation reservation;
   if (!hk_g17p_bg_eot_reserve(cmd, dc, program_capacity,
                               "G17P mixed MRT Ioto program",
                               &reservation))
      return (struct hk_bg_eot){0};

   const struct agx_ioto_g17p_imageblock imageblock = {
      .sample_size_B = key.tib.sample_size_B,
      .nr_samples = key.tib.nr_samples,
      .tile_size_px = key.tib.tile_size,
   };
   const uint8_t *program_bytes;
   size_t program_length;
   uint64_t resource_spec;
   struct hk_agx3_g17p_graphics_program empty_program;
   struct agx3_g17p_rt0_eot_program eot_program;
   struct agx3_g17p_rt0_bg_program bg_program;
   if (count == 0) {
      const struct hk_agx3_g17p_graphics_program_desc desc = {
         .usc_clusters = dev->dev.params.num_clusters_total,
         .program_va = reservation.va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .compiler_d_valid = shader->info.agx3_staging_known,
         .compiler_d = (uint32_t)shader->info.agx3_staging_halfs * 2,
         .fragment = true,
         .imageblock = imageblock,
      };
      if (!hk_agx3_g17p_basic_graphics_program_generate(
             dev->dev.chip, &desc, &empty_program) ||
          !agx3_g17p_rt0_bg_resource_spec(dev->dev.chip, bg_op,
                                          &resource_spec)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }
      program_bytes = empty_program.bytes;
      program_length = empty_program.length;
   } else if (store) {
      static_assert(sizeof(struct hk_native_pbe_descriptor) ==
                       AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE,
                    "native PBE table stride");
      /* A layered pass stores through the 2D-ARRAY block image store, so its
       * targets need the array-shaped PBE descriptor. The plain BG/EOT
       * descriptor is deliberately flattened to one layer -- pack_pbe() forces
       * layers = 1 for HK_DESC_USAGE_BG_EOT -- and handing it to an array
       * store writes the wrong surface. This mirrors the single-target path.
       */
      struct hk_native_pbe_descriptor pbe_arguments[HK_MAX_RTS] = {0};
      for (unsigned rt = 0; rt < count; ++rt) {
         struct hk_image_view *target =
            direct_resolve ? render->color_att[logical_rts[rt]].resolve_iview
                           : views[rt];
         if (!target ||
             !(key.tib.layered ? target->planes[0].layered_eot_pbe_valid
                               : target->planes[0].eot_pbe_valid)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FORMAT_NOT_SUPPORTED);
            return (struct hk_bg_eot){0};
         }
         pbe_arguments[rt] = key.tib.layered ? target->planes[0].layered_eot
                                             : target->planes[0].eot;
      }

      const uint64_t pbe_argument_va = hk_g17p_bg_eot_upload(
         cmd, dc, pbe_arguments, count * AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE,
         32);
      if (!pbe_argument_va)
         return (struct hk_bg_eot){0};

      const struct agx3_g17p_rt0_eot_program_desc desc = {
         .program_va = reservation.va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .pbe_argument_va = pbe_argument_va,
         .imageblock_offset_B = key.tib._offset_B[0],
         .attachment_count = count,
         .imageblock_offset1_B = key.tib._offset_B[1],
         .imageblock_offset2_B = key.tib._offset_B[2],
         .imageblock_offset3_B = key.tib._offset_B[3],
         .imageblock_offset4_B = key.tib._offset_B[4],
         .imageblock_offset5_B = key.tib._offset_B[5],
         .imageblock_offset6_B = key.tib._offset_B[6],
         .imageblock_offset7_B = key.tib._offset_B[7],
         .mixed_mrt = count > 1,
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .staging_halfs = shader->info.agx3_staging_known
                             ? shader->info.agx3_staging_halfs
                             : 0,
         .imageblock = imageblock,
      };
      if (!agx3_g17p_rt0_eot_program_generate(dev->dev.chip, &desc,
                                               &eot_program)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }
      program_bytes = eot_program.bytes;
      program_length = eot_program.length;
      resource_spec = AGX_IOTO_G17P_EOT_RESOURCE_SPEC;
   } else {
      struct agx3_g17p_rt0_bg_program_desc desc = {
         .program_va = reservation.va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .staging_halfs = shader->info.agx3_staging_halfs,
         .clear_push_halfs = shader->info.push_count,
         .clear_start_halfs = 4 + 8 * reloads,
         .staging_known = shader->info.agx3_staging_known,
         .op = bg_op,
         .imageblock = imageblock,
      };

      if (clears) {
         static_assert(sizeof(atts[0]->clearValue.color) == 16, "fixed ABI");
         VkClearColorValue clear_values[HK_MAX_RTS];
         for (unsigned rt = reloads; rt < count; ++rt) {
            clear_values[rt - reloads] =
               (key.packed_clear_mask & BITFIELD_BIT(rt))
                  ? hk_pack_m5_clear_value(key.tib.logical_format[rt],
                                           &atts[rt]->clearValue.color)
                  : atts[rt]->clearValue.color;
         }
         desc.clear_value_va = hk_g17p_bg_eot_upload(
            cmd, dc, clear_values, 16 * (count - reloads), 16);
         if (!desc.clear_value_va)
            return (struct hk_bg_eot){0};
      }

      if (reloads) {
         /* Target n reads native texture index 2n; the odd entries between
          * them stay zero. */
         static_assert(sizeof(struct hk_native_texture_descriptor) ==
                          AGX_TEXTURE_GEN9_LENGTH,
                       "native texture table stride");
         struct hk_native_texture_descriptor textures[2 * HK_MAX_RTS - 1] = {0};
         for (unsigned rt = 0; rt < reloads; ++rt)
            textures[2 * rt] = *hk_bg_load_texture_desc(
               views[rt], key.tib.layered,
               (key.raw32_load_mask & BITFIELD_BIT(rt)) != 0);
         const uint64_t texture_va = hk_g17p_bg_eot_upload(
            cmd, dc, textures, (2 * reloads - 1) * AGX_TEXTURE_GEN9_LENGTH,
            AGX_TEXTURE_GEN9_LENGTH);
         const uint64_t sampler_va =
            dev->rodata.bo && dev->rodata.bo->va ? dev->rodata.bo->va->addr : 0;
         if (!texture_va || !sampler_va)
            return (struct hk_bg_eot){0};
         const uint64_t pointers[2] = {texture_va, sampler_va};
         const uint64_t table =
            hk_g17p_bg_eot_upload(cmd, dc, pointers, sizeof(pointers), 8);
         if (!table)
            return (struct hk_bg_eot){0};
         desc.texture_pointer_va = table;
         desc.sampler_pointer_va = table + sizeof(uint64_t);
      }

      if (!agx3_g17p_rt0_bg_program_generate(dev->dev.chip, &desc,
                                             &bg_program) ||
          !agx3_g17p_rt0_bg_resource_spec(dev->dev.chip, bg_op,
                                          &resource_spec)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }
      program_bytes = bg_program.bytes;
      program_length = bg_program.length;
   }

   memcpy(reservation.map, program_bytes, program_length);
   const uint64_t published =
      hk_g17p_bg_eot_publish(cmd, dc, &reservation, program_length);
   if (!published)
      return (struct hk_bg_eot){0};

   if (direct_resolve)
      render->g17p_direct_color_resolve = true;
   if (in_device)
      *in_device = dc != NULL;

   return (struct hk_bg_eot){
      .usc = published,
      .rsrc_spec = resource_spec,
   };
}

/* The native dual- and multi-target background and EOT programs carry one op
 * for every target: agx3_g17p_rt0_bg_program_generate() selects a single
 * RELOAD/CLEAR/CLEAR_RELOAD program, and the EOT builtin stores every target
 * it names. A layout whose live targets do not share one op -- an attachment
 * that is not stored beside one that is, or a clear beside a reload -- cannot
 * be expressed that way, which is what the multi/dual guards below refuse.
 *
 * The mixed builder can express it: it groups targets into LOAD, then CLEAR,
 * then STORE, drops the untouched ones, and carries each target's own tile
 * offset and PBE descriptor. Route there rather than refusing. */
static bool
hk_g17p_bg_eot_ops_uniform(const struct agx_bg_eot_key *key)
{
   bool seen = false;
   enum agx_bg_eot_op first = AGX_BG_EOT_NONE;

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->tib.logical_format); ++rt) {
      if (key->tib.logical_format[rt] == PIPE_FORMAT_NONE)
         continue;
      if (!seen) {
         first = key->op[rt];
         seen = true;
      } else if (key->op[rt] != first) {
         return false;
      }
   }
   return true;
}

/* frg-codegen v4 BG/EOT device cache.
 *
 * The per-recording cache above dies with every vkResetCommandBuffer, so an
 * application that re-records each frame (the depth-2 benchmark, most games)
 * regenerates and republishes its background and end-of-tile launch programs
 * for every pass: about a third of the host-side recording cost of a light
 * pass (frg-codegen/v4/hostpath profile). For the layouts
 * hk_g17p_bg_eot_dev_key_init() admits, the programs depend only on the BG/EOT
 * key, each attachment's clear value and ops, and the descriptors of its image
 * views -- all value-compared below -- plus device-lifetime state (the
 * precompiled BG/EOT shaders, rodata). Build those programs and their argument
 * blocks once into device-lifetime memory and reuse them from any command
 * buffer. Entries are immutable and never freed before the device; the cache
 * stops growing at a fixed bound. */
#define HK_G17P_BG_EOT_DEV_ENTRIES       512
#define HK_G17P_BG_EOT_DEV_CHUNK         (64 * 1024)
#define HK_G17P_BG_EOT_DEV_MAX_CHUNKS    16
#define HK_G17P_BG_EOT_DEV_PROGRAM_MAX   1024
#define HK_G17P_BG_EOT_DEV_DATA_MAX      768

/* Multi-target and resolving passes may use half of the entries, so that they
 * cannot crowd out the single-target passes. */
#define HK_G17P_BG_EOT_DEV_MAX_MULTI     (HK_G17P_BG_EOT_DEV_ENTRIES / 2)

/* The largest program a builder reserves, and the most argument data one
 * program uploads: eight clear values, the texture table of eight reloads and
 * its two pointers, with room to align each. */
static_assert(AGX_IOTO_G17P_OCTA_BACKGROUND_PROGRAM_MAX_SIZE <=
                    HK_G17P_BG_EOT_DEV_PROGRAM_MAX &&
                 AGX_IOTO_G17P_CLEAR_RELOAD_PROGRAM_MAX_SIZE <=
                    HK_G17P_BG_EOT_DEV_PROGRAM_MAX &&
                 AGX_IOTO_G17P_OCTA_EOT_PROGRAM_MAX_SIZE <=
                    HK_G17P_BG_EOT_DEV_PROGRAM_MAX,
              "G17P BG/EOT program room");
static_assert(HK_MAX_RTS * sizeof(VkClearColorValue) +
                    (2 * HK_MAX_RTS - 1) * AGX_TEXTURE_GEN9_LENGTH +
                    2 * sizeof(uint64_t) + 3 * 32 <=
                 HK_G17P_BG_EOT_DEV_DATA_MAX,
              "G17P BG/EOT argument room");

#define HK_DEV_ATT_PRESENT               (1u << 0)
#define HK_DEV_ATT_EOT_PBE_VALID         (1u << 1)
#define HK_DEV_ATT_RAW32                 (1u << 2)
#define HK_DEV_ATT_HAS_RESOLVE           (1u << 3)
#define HK_DEV_ATT_RESOLVE_PBE_VALID     (1u << 4)
#define HK_DEV_ATT_RESOLVE_SKIP_TRANSFER (1u << 5)

#define HK_DEV_PASS_LAYERED              (1u << 0)
#define HK_DEV_PASS_INCOMPLETE_AREA      (1u << 1)
#define HK_DEV_PASS_SUSPEND_RESUME       (1u << 2)
#define HK_DEV_PASS_SPARSE_VIEW_MASK     (1u << 3)
#define HK_DEV_PASS_WHOLE_ATTACHMENTS    (1u << 4)

struct hk_g17p_bg_eot_dev_att {
   uint32_t samples;
   uint32_t format;
   uint32_t load_op;
   uint32_t store_op;
   uint32_t resolve_mode;
   uint32_t resolve_samples;
   uint32_t resolve_format;
   uint32_t flags;
   VkClearColorValue clear;
   struct hk_native_pbe_descriptor eot;
   struct hk_native_texture_descriptor background;
   struct hk_native_pbe_descriptor resolve_eot;
};

struct hk_g17p_bg_eot_dev_key {
   _Alignas(8) struct agx_tilebuffer_layout tib;
   uint32_t color_attachment_count;
   uint32_t pass_flags;
   uint32_t pad;
   _Alignas(8) struct hk_g17p_bg_eot_dev_att att[HK_MAX_RTS];
};

struct hk_g17p_bg_eot_dev_entry {
   struct hk_g17p_bg_eot_dev_key key;
   uint64_t hash;
   struct hk_bg_eot program[4];
   uint16_t key_size;
   /* bits 0..3: valid_variants; bits 4..7: direct_color_resolve_variants */
   uint8_t variant_state;
};

struct hk_g17p_bg_eot_arena {
   struct agx_bo *bo;
   uint8_t *map;
   uint64_t base;
   uint32_t cursor, capacity;
};

struct hk_g17p_bg_eot_dev_cache {
   simple_mtx_t lock;
   struct hk_g17p_bg_eot_arena program, data;
   struct agx_bo *bos[2 * HK_G17P_BG_EOT_DEV_MAX_CHUNKS];
   unsigned bo_count, count, multi_count;
   bool full;
   /* Open-addressed index: entry number + 1, or 0 when free. */
   uint16_t index[2 * HK_G17P_BG_EOT_DEV_ENTRIES];
   struct hk_g17p_bg_eot_dev_entry entries[HK_G17P_BG_EOT_DEV_ENTRIES];
};

static inline bool
hk_bg_eot_cache_supported(enum agx_chip chip)
{
   return agx_chip_native_or_m5(chip) ||
          agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2;
}

void
hk_g17p_bg_eot_dev_cache_init(struct hk_device *dev)
{
   dev->g17p_bg_eot_dev_cache = NULL;
   if (!hk_bg_eot_cache_supported(dev->dev.chip))
      return;
   struct hk_g17p_bg_eot_dev_cache *dc = calloc(1, sizeof(*dc));
   if (!dc)
      return;
   simple_mtx_init(&dc->lock, mtx_plain);
   dev->g17p_bg_eot_dev_cache = dc;
}

void
hk_g17p_bg_eot_dev_cache_finish(struct hk_device *dev)
{
   struct hk_g17p_bg_eot_dev_cache *dc = dev->g17p_bg_eot_dev_cache;
   if (!dc)
      return;
   for (unsigned i = 0; i < dc->bo_count; ++i)
      agx_bo_unreference(&dev->dev, dc->bos[i]);
   simple_mtx_destroy(&dc->lock);
   free(dc);
   dev->g17p_bg_eot_dev_cache = NULL;
}

/* Make room for `need` bytes at `align` in an arena, opening a new chunk if
 * required. Programs live in the USC window exactly like the per-recording
 * Ioto arena; argument blocks in ordinary memory like hk_pool_upload(). */
static bool
hk_g17p_bg_eot_arena_room(struct hk_device *dev,
                          struct hk_g17p_bg_eot_dev_cache *dc,
                          struct hk_g17p_bg_eot_arena *a, bool exec,
                          uint32_t need, uint32_t align)
{
   if (a->map && align_uintptr(a->cursor, align) + need <= a->capacity)
      return true;
   if (dc->bo_count >= ARRAY_SIZE(dc->bos))
      return false;
   const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                     AGX_CS_GENERATION_AGX2;
   struct agx_bo *bo = agx_bo_create(
      &dev->dev, HK_G17P_BG_EOT_DEV_CHUNK,
      exec ? (agx2 ? 64 : AGX_IOTO_PROGRAM_ALIGNMENT) : 0,
      exec ? (agx2 ? AGX_BO_LOW_VA : (AGX_BO_EXEC | AGX_BO_LOW_VA)) : 0,
      exec ? "BG/EOT device programs" : "BG/EOT device arguments");
   if (!bo)
      return false;
   void *map = agx_bo_map(bo);
   if (!map || !bo->va) {
      agx_bo_unreference(&dev->dev, bo);
      return false;
   }
   dc->bos[dc->bo_count++] = bo;
   a->bo = bo;
   a->map = map;
   a->base = bo->va->addr;
   a->cursor = 0;
   a->capacity = bo->size > UINT32_MAX ? UINT32_MAX : (uint32_t)bo->size;
   return align_uintptr(0, align) + need <= a->capacity;
}

static struct agx_ptr
hk_g17p_bg_eot_arena_take(struct hk_g17p_bg_eot_arena *a, uint32_t size,
                          uint32_t align)
{
   const uint32_t offset = (uint32_t)align_uintptr(a->cursor, align);
   assert(a->map && offset + size <= a->capacity);
   a->cursor = offset + size;
   return (struct agx_ptr){.cpu = a->map + offset, .gpu = a->base + offset};
}

/* Allocation sites of the RT0 builder: the per-recording pool, or the
 * device cache when one is being filled (its room was reserved up front). */
static uint64_t
hk_g17p_bg_eot_upload(struct hk_cmd_buffer *cmd,
                      struct hk_g17p_bg_eot_dev_cache *dc, const void *data,
                      uint32_t size, uint32_t alignment)
{
   if (!dc)
      return hk_pool_upload(cmd, data, size, alignment);
   struct agx_ptr T = hk_g17p_bg_eot_arena_take(&dc->data, size, alignment);
   memcpy(T.cpu, data, size);
   return T.gpu;
}

static bool
hk_g17p_bg_eot_reserve(struct hk_cmd_buffer *cmd,
                       struct hk_g17p_bg_eot_dev_cache *dc, size_t capacity,
                       const char *label, struct hk_ioto_reservation *r)
{
   if (!dc)
      return hk_cmd_reserve_ioto_program(cmd, capacity, label, r);
   assert(capacity <= HK_G17P_BG_EOT_DEV_PROGRAM_MAX);
   struct agx_ptr T = hk_g17p_bg_eot_arena_take(
      &dc->program, (uint32_t)capacity, AGX_IOTO_PROGRAM_ALIGNMENT);
   *r = (struct hk_ioto_reservation){.map = T.cpu, .va = T.gpu};
   return true;
}

static uint64_t
hk_g17p_bg_eot_publish(struct hk_cmd_buffer *cmd,
                       struct hk_g17p_bg_eot_dev_cache *dc,
                       const struct hk_ioto_reservation *r, size_t length)
{
   if (!dc)
      return hk_cmd_publish_ioto_program(cmd, r, length);
   struct hk_g17p_bg_eot_arena *a = &dc->program;
   assert(r->va >= a->base && length > 0);
   const uint64_t offset = r->va - a->base;
   /* Give back the over-reservation, as hk_cmd_publish_ioto_program does. */
   a->cursor = (uint32_t)(offset + length);
   agx_bo_assert_range(a->bo, offset, length);
   return r->va;
}

/* Fill the value key of a render pass whose BG/EOT programs depend only on
 * the pass layout, attachment ops/clear values, and view descriptors. On AGX3B
 * this covers single-RT, MRT > 1, mixed-MRT, spilled-MRT, and full-area MSAA
 * resolve passes; M5 retains its single-RT non-resolving gate. */
static bool
hk_g17p_bg_eot_dev_key_init(struct hk_cmd_buffer *cmd,
                            const VkRenderingInfo *info,
                            bool incomplete_render_area,
                            struct hk_g17p_bg_eot_dev_key *dk,
                            uint16_t *key_size_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (!dev->g17p_bg_eot_dev_cache || info->colorAttachmentCount > HK_MAX_RTS)
      return false;

   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                     AGX_CS_GENERATION_AGX2;
   if (agx2 && agx_tilebuffer_spills(&render->tilebuffer))
      return false;
   if (m5 && (info->colorAttachmentCount > 1 ||
              agx_tilebuffer_spills(&render->tilebuffer) ||
              agx_g17p_classify_mrt(&render->tilebuffer) == AGX_G17P_MRT_MIXED ||
              (render->tilebuffer.nr_samples > 1 &&
               render->tilebuffer.sample_size_B > 8)))
      return false;

   const bool layered = render->cr.layers > 1;
   const bool suspend_resume =
      hk_render_forbids_direct_resolve(render->flags, render->resumed_in_cb);
   const bool sparse_view_mask =
      incomplete_render_area && render->view_mask &&
      render->view_mask != BITFIELD64_MASK(render->cr.layers);
   const bool partial_area = incomplete_render_area &&
      (render->area.offset.x || render->area.offset.y ||
       render->area.extent.width < render->cr.width ||
       render->area.extent.height < render->cr.height);

   const uint16_t key_size = (uint16_t)(
      offsetof(struct hk_g17p_bg_eot_dev_key, att) +
      info->colorAttachmentCount * sizeof(dk->att[0]));
   static_assert(offsetof(struct hk_g17p_bg_eot_dev_key, att) % sizeof(uint64_t) == 0,
                 "word-addressable BG/EOT device key header");
   static_assert(sizeof(struct hk_g17p_bg_eot_dev_att) % sizeof(uint64_t) == 0,
                 "word-addressable BG/EOT device key attachment");

   memset(dk, 0, key_size);
   memcpy(&dk->tib, &render->tilebuffer, sizeof(dk->tib));
   dk->tib.layered = layered;
   for (unsigned rt = 0; rt < ARRAY_SIZE(dk->tib._offset_B); ++rt) {
      if (dk->tib.spilled[rt])
         dk->tib._offset_B[rt] = 0;
   }
   dk->color_attachment_count = info->colorAttachmentCount;
   dk->pass_flags =
      (layered ? HK_DEV_PASS_LAYERED : 0u) |
      (incomplete_render_area ? HK_DEV_PASS_INCOMPLETE_AREA : 0u) |
      (suspend_resume ? HK_DEV_PASS_SUSPEND_RESUME : 0u) |
      (sparse_view_mask ? HK_DEV_PASS_SPARSE_VIEW_MASK : 0u) |
      (render->cr.whole_attachments ? HK_DEV_PASS_WHOLE_ATTACHMENTS : 0u) |
      ((uint32_t)render->agx2_resolve_mask << 8);

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      if (att->imageView == VK_NULL_HANDLE)
         continue;
      const struct hk_image_view *iview = render->color_att[i].iview;
      if (!iview)
         return false;

      const bool has_resolve =
         att->resolveMode != VK_RESOLVE_MODE_NONE &&
         att->resolveImageView != VK_NULL_HANDLE;
      if (has_resolve && (m5 || partial_area))
         return false;
      if (m5 && (att->resolveMode != VK_RESOLVE_MODE_NONE ||
                 att->resolveImageView != VK_NULL_HANDLE))
         return false;

      const struct hk_image_view *resolve =
         has_resolve ? render->color_att[i].resolve_iview : NULL;
      if (has_resolve && !resolve)
         return false;

      struct hk_g17p_bg_eot_dev_att *da = &dk->att[i];
      da->samples = iview->vk.image->samples;
      da->format = iview->vk.format;
      da->load_op = att->loadOp;
      da->store_op = att->storeOp;
      da->resolve_mode = att->resolveMode;
      if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
         da->clear = att->clearValue.color;

      const bool raw32 = !agx2 &&
                         iview->planes[0].background_raw32 &&
                         !dk->tib.spilled[i] &&
                         dk->tib.nr_samples <= 1 &&
                         iview->vk.image->samples == 1 &&
                         (agx_tilebuffer_offset_B(&dk->tib, i) & 3) == 0;
      const bool eot_valid = layered ? iview->planes[0].layered_eot_pbe_valid
                                     : iview->planes[0].eot_pbe_valid;
      da->eot = layered ? iview->planes[0].layered_eot : iview->planes[0].eot;
      da->background = *hk_bg_load_texture_desc(iview, layered, raw32);

      uint32_t aflags = HK_DEV_ATT_PRESENT |
                        (eot_valid ? HK_DEV_ATT_EOT_PBE_VALID : 0u) |
                        (raw32 ? HK_DEV_ATT_RAW32 : 0u);
      if (has_resolve) {
         const bool res_valid = layered
            ? resolve->planes[0].layered_eot_pbe_valid
            : resolve->planes[0].eot_pbe_valid;
         da->resolve_samples = resolve->vk.image->samples;
         da->resolve_format = resolve->vk.format;
         da->resolve_eot =
            layered ? resolve->planes[0].layered_eot : resolve->planes[0].eot;
         aflags |= HK_DEV_ATT_HAS_RESOLVE |
                   (res_valid ? HK_DEV_ATT_RESOLVE_PBE_VALID : 0u);
         if (render->color_att[i].flags &
             VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
            aflags |= HK_DEV_ATT_RESOLVE_SKIP_TRANSFER;
      }
      da->flags = aflags;
   }

   *key_size_out = key_size;
   return true;
}

static uint64_t
hk_g17p_bg_eot_dev_hash(const struct hk_g17p_bg_eot_dev_key *dk,
                        uint16_t key_size)
{
   assert(key_size % sizeof(uint64_t) == 0);
   const uint8_t *bytes = (const uint8_t *)dk;
   uint64_t hash = UINT64_C(0x9e3779b97f4a7c15);
   for (unsigned i = 0; i < key_size / sizeof(uint64_t); ++i) {
      uint64_t word;
      memcpy(&word, bytes + i * sizeof(word), sizeof(word));
      hash ^= word + UINT64_C(0x9e3779b97f4a7c15) + (hash << 6) +
              (hash >> 2);
   }
   return hash;
}

static struct hk_g17p_bg_eot_dev_entry *
hk_g17p_bg_eot_dev_find(struct hk_g17p_bg_eot_dev_cache *dc,
                        const struct hk_g17p_bg_eot_dev_key *dk,
                        uint16_t key_size, uint64_t hash)
{
   const unsigned mask = ARRAY_SIZE(dc->index) - 1;
   static_assert((ARRAY_SIZE(((struct hk_g17p_bg_eot_dev_cache *)0)->index) &
                  (ARRAY_SIZE(((struct hk_g17p_bg_eot_dev_cache *)0)->index) -
                   1)) == 0,
                 "power-of-two index");
   for (unsigned i = hash & mask;; i = (i + 1) & mask) {
      const uint16_t slot = __atomic_load_n(&dc->index[i], __ATOMIC_ACQUIRE);
      if (!slot)
         return NULL;
      struct hk_g17p_bg_eot_dev_entry *e = &dc->entries[slot - 1];
      if (e->hash == hash && e->key_size == key_size &&
          !memcmp(&e->key, dk, key_size))
         return e;
   }
}

/* The index is twice the entry bound, so a free slot always exists. */
static struct hk_g17p_bg_eot_dev_entry *
hk_g17p_bg_eot_dev_insert(struct hk_g17p_bg_eot_dev_cache *dc,
                          const struct hk_g17p_bg_eot_dev_key *dk,
                          uint16_t key_size, uint64_t hash)
{
   if (dc->count >= HK_G17P_BG_EOT_DEV_ENTRIES)
      return NULL;
   const bool multi =
      dk->color_attachment_count > 1 ||
      (dk->color_attachment_count == 1 &&
       (dk->att[0].flags & HK_DEV_ATT_HAS_RESOLVE));
   if (multi && dc->multi_count >= HK_G17P_BG_EOT_DEV_MAX_MULTI)
      return NULL;
   dc->multi_count += multi;
   const unsigned mask = ARRAY_SIZE(dc->index) - 1;
   unsigned i = hash & mask;
   while (dc->index[i])
      i = (i + 1) & mask;
   struct hk_g17p_bg_eot_dev_entry *e = &dc->entries[dc->count];
   memcpy(&e->key, dk, key_size);
   e->key_size = key_size;
   e->hash = hash;
   e->variant_state = 0;
   memset(e->program, 0, sizeof(e->program));
   __atomic_store_n(&dc->index[i], (uint16_t)(++dc->count), __ATOMIC_RELEASE);
   return e;
}

static struct hk_bg_eot
hk_build_g17p_bg_eot(struct hk_cmd_buffer *cmd,
                     struct agx_bg_eot_key *key,
                     const VkRenderingInfo *info, bool store,
                     bool partial_render, bool incomplete_render_area,
                     struct hk_g17p_bg_eot_dev_cache *dc, bool *in_device)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (in_device)
      *in_device = false;
   /* Classification compacts holes internally, so it is invariant under the
    * explicit key/view compaction below. Keep the result for all subsequent
    * BG/EOT routing instead of rescanning the eight targets twice. */
   const enum agx_g17p_mrt_layout mrt = agx_g17p_classify_mrt(&key->tib);
   if (agx_tilebuffer_spills(&key->tib) ||
       mrt == AGX_G17P_MRT_MIXED ||
       !hk_g17p_bg_eot_ops_uniform(key)) {
      return hk_build_g17p_mixed_bg_eot(cmd, key, info, store, partial_render,
                                        incomplete_render_area, dc, in_device);
   }

   /* Vulkan keeps unused colour attachments as holes in the logical array.
    * Native BG/EOT programs number only live attachments. Compact the key and
    * matching image views together while preserving each physical tile
    * offset, then leave the render state itself in Vulkan location order. */
   struct agx_bg_eot_key compact_key = *key;
   uint8_t attachment_map[HK_MAX_RTS];
   const unsigned active_count = agx_tilebuffer_compact(
      &key->tib, &compact_key.tib, attachment_map);
   memset(compact_key.op, 0, sizeof(compact_key.op));
   struct hk_attachment color_att[HK_MAX_RTS] = {0};
   VkRenderingAttachmentInfo attachments[HK_MAX_RTS] = {0};
   for (unsigned rt = 0; rt < active_count; ++rt) {
      const unsigned logical = attachment_map[rt];
      compact_key.op[rt] = key->op[logical];
      color_att[rt] = cmd->state.gfx.render.color_att[logical];
      attachments[rt] = info->pColorAttachments[logical];
   }
   if (active_count == 0 && compact_key.tib.nr_samples == 0)
      agx_tilebuffer_set_samples(&compact_key.tib, 1);
   VkRenderingInfo compact_info = *info;
   compact_info.colorAttachmentCount = active_count;
   compact_info.pColorAttachments = attachments;
   key = &compact_key;
   info = &compact_info;
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const bool r11g11b10_own_class = hk_eot_r11g11b10_own_class(&dev->dev);
   const bool suspend_resume =
      hk_render_forbids_direct_resolve(render->flags, render->resumed_in_cb);
   /* Single-target direct resolve supports partial renderArea via
    * preserve_resolve_outside, while refusing sparse multiview viewMask.
    * Both are false whenever incomplete_render_area is false. */
   const bool sparse_view_mask =
      incomplete_render_area && render->view_mask &&
      render->view_mask != BITFIELD64_MASK(render->cr.layers);
   if (!store && !partial_render && active_count == 1) {
      const VkRenderingAttachmentInfo *att = &attachments[0];
      const bool partial_area = incomplete_render_area &&
         (render->area.offset.x || render->area.offset.y ||
          render->area.extent.width < render->cr.width ||
          render->area.extent.height < render->cr.height);
      /* The EOT resolve writes full tiles. Merge the destination outside the
       * API rectangle before that store, retaining native MSAA resolution.
       * Suspended/resumed passes and sparse multiview masks must not
       * direct-resolve. */
      key->preserve_resolve_outside = partial_area && !suspend_resume &&
         !sparse_view_mask &&
         hk_agx3_g17p_direct_color_resolve_supported(
            &key->tib, active_count,
            att->resolveImageView != VK_NULL_HANDLE,
            att->resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT,
            att->storeOp == VK_ATTACHMENT_STORE_OP_STORE,
            r11g11b10_own_class);
   }
   if (!hk_agx3_g17p_rt0_tile_layout_supported(&key->tib)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return (struct hk_bg_eot){0};
   }

   /* As in the generic BG/EOT path, compile an empty attachmentless program
    * as 1x. This is only the local shader key: the render state's sample count
    * remains deferred until a draw supplies it.
    */
   if (!key->tib.nr_samples)
      key->tib.nr_samples = 1;

   /* Decide from the compacted attachment and its matching view. Vulkan may
    * leave holes before the sole live color attachment; selecting from
    * logical slot0 and colorAttachmentCount before compaction loses its
    * STORE requirement and selects a single-sample EOT for an MS surface.
    * Keep samples for partial renders, suspended/resumed passes, sparse
    * multiview masks, explicit STORE, and resolves that execute after the
    * pass. Final direct resolves remain single-sampled. */
   if (store && active_count == 1) {
      const VkRenderingAttachmentInfo *att = &attachments[0];
      const struct hk_image_view *iview = color_att[0].iview;
      const bool store_source = att->storeOp == VK_ATTACHMENT_STORE_OP_STORE;
      const bool has_resolve = att->resolveImageView != VK_NULL_HANDLE &&
                               att->resolveMode != VK_RESOLVE_MODE_NONE;
      const bool resolved_after_pass = has_resolve &&
         (suspend_resume || sparse_view_mask ||
          !hk_agx3_g17p_direct_color_resolve_supported(
             &key->tib, active_count, has_resolve,
             att->resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT, store_source,
             r11g11b10_own_class));
      key->multisample_store = hk_agx3_g17p_multisample_store_supported(
         &key->tib, active_count,
         partial_render || store_source || resolved_after_pass,
         iview ? iview->vk.image->samples : 0);

      /* A stored multisample attachment with an AVERAGE resolve (GL through
       * zink stores every multisample framebuffer) resolves in this same
       * end-of-tile program, as Gallium's store_and_resolve does, instead of
       * reading the stored samples back in a meta resolve after the pass. */
      const struct hk_image_view *resolve = color_att[0].resolve_iview;
      const struct hk_agx3_g17p_store_and_resolve_target fused = {
         .color_attachment_count = active_count,
         .final_store = !partial_render,
         .whole_attachments = cmd->state.gfx.render.cr.whole_attachments,
         .store_source = store_source,
         .has_resolve_target = has_resolve && resolve,
         .average_resolve = att->resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT,
         .source_samples = iview ? iview->vk.image->samples : 0,
         .resolve_samples = resolve ? resolve->vk.image->samples : 0,
         .resolve_format_matches =
            iview && resolve && resolve->vk.format == iview->vk.format,
         .source_pbe_valid = iview && iview->planes[0].eot_pbe_valid,
         .resolve_pbe_valid = resolve && resolve->planes[0].eot_pbe_valid,
      };
      key->store_and_resolve = key->multisample_store && !suspend_resume &&
         !sparse_view_mask &&
         hk_agx3_g17p_store_and_resolve_supported(&key->tib, &fused);
   }

   const bool wboit_mrt = mrt == AGX_G17P_MRT_WBOIT;
   const bool rgba8_mrt = mrt == AGX_G17P_MRT_RGBA8;
   const bool r11g11b10_mrt = mrt == AGX_G17P_MRT_R11G11B10;
   const bool dual_mrt = wboit_mrt || (rgba8_mrt && active_count == 2) ||
                         r11g11b10_mrt;
   const bool multi_mrt = mrt == AGX_G17P_MRT_RGBA32 ||
                          mrt == AGX_G17P_MRT_R32_QUAD ||
                          (rgba8_mrt && active_count > 2);
   unsigned multi_count = 0;
   if (multi_mrt) {
      while (multi_count < HK_MAX_RTS &&
             key->tib.logical_format[multi_count] != PIPE_FORMAT_NONE)
         multi_count++;
   }

   for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
      const enum agx_bg_eot_op op = key->op[rt];
      const bool rt0_supported = store
                                    ? (op == AGX_EOT_STORE || op == AGX_BG_EOT_NONE)
                                    : (op == AGX_BG_EOT_NONE ||
                                       op == AGX_BG_CLEAR || op == AGX_BG_LOAD);
      const bool dual_mrt_rt1 =
         rt == 1 && dual_mrt &&
         (store ? op == AGX_EOT_STORE
                : (op == AGX_BG_CLEAR || op == AGX_BG_LOAD));
      const bool multi_mrt_rt = rt < multi_count && multi_mrt &&
         (store ? op == AGX_EOT_STORE : (op == AGX_BG_CLEAR || op == AGX_BG_LOAD));
      if ((rt == 0 && !rt0_supported) ||
          (rt != 0 && op != AGX_BG_EOT_NONE && !dual_mrt_rt1 && !multi_mrt_rt)) {
         /* The refusal is about WHICH target carries WHICH operation in a
          * layout the G17P background/EOT programs cannot express, and the
          * deferred VK_ERROR_FEATURE_NOT_PRESENT surfaces much later at
          * vkEndCommandBuffer with none of that visible. Name it. */
         mesa_loge("G17P %s program declined: rt%u op=%u, ops=%u%u%u%u%u%u%u%u "
                   "mrt=%u dual=%u multi=%u/%u samples=%u layered=%u "
                   "sample_size=%uB",
                   store ? "EOT" : "background", rt, (unsigned)op,
                   (unsigned)key->op[0], (unsigned)key->op[1],
                   (unsigned)key->op[2], (unsigned)key->op[3],
                   (unsigned)key->op[4], (unsigned)key->op[5],
                   (unsigned)key->op[6], (unsigned)key->op[7], (unsigned)mrt,
                   dual_mrt, multi_mrt, multi_count, key->tib.nr_samples,
                   key->tib.layered, key->tib.sample_size_B);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }
   }

   const enum agx_bg_eot_op op = key->op[0];
   const bool dual_mrt_active = dual_mrt && key->op[1] != AGX_BG_EOT_NONE;
   const bool multi_mrt_active = multi_mrt &&
      (key->op[0] != AGX_BG_EOT_NONE || key->op[1] != AGX_BG_EOT_NONE ||
       key->op[2] != AGX_BG_EOT_NONE || key->op[3] != AGX_BG_EOT_NONE);
   const unsigned attachment_count =
      multi_mrt_active ? multi_count : dual_mrt_active ? 2 : 1;
   if (multi_mrt_active) {
      for (unsigned rt = 0; rt < attachment_count; ++rt) {
         if (info->colorAttachmentCount < attachment_count ||
             key->op[rt] != op || op == AGX_BG_EOT_NONE) {
            /* DIAGNOSTIC: name the refusal the way the rt0 guard above does.
             * These two guards refuse silently, which is why this bucket had
             * no driver-side evidence at all. */
            mesa_loge("G17P %s multi-MRT guard declined: rt%u op=%u op0=%u "
                      "ops=%u%u%u%u%u%u%u%u count=%u attachments=%u mrt=%u "
                      "samples=%u sample_size=%uB",
                      store ? "EOT" : "background", rt, (unsigned)key->op[rt],
                      (unsigned)op, (unsigned)key->op[0], (unsigned)key->op[1],
                      (unsigned)key->op[2], (unsigned)key->op[3],
                      (unsigned)key->op[4], (unsigned)key->op[5],
                      (unsigned)key->op[6], (unsigned)key->op[7],
                      attachment_count, info->colorAttachmentCount,
                      (unsigned)mrt, key->tib.nr_samples,
                      key->tib.sample_size_B);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return (struct hk_bg_eot){0};
         }
      }
   }
   if (dual_mrt_active &&
       (key->op[1] != op || info->colorAttachmentCount < 2)) {
      mesa_loge("G17P %s dual-MRT guard declined: op0=%u op1=%u "
                "attachments=%u mrt=%u samples=%u sample_size=%uB",
                store ? "EOT" : "background", (unsigned)op,
                (unsigned)key->op[1], info->colorAttachmentCount,
                (unsigned)mrt, key->tib.nr_samples, key->tib.sample_size_B);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return (struct hk_bg_eot){0};
   }
   key->packed_clear = false;
   if (!store && key->tib.nr_samples == 1) {
      for (unsigned rt = 0; rt < attachment_count; ++rt) {
         if (key->op[rt] == AGX_BG_CLEAR &&
             agx_m5_packed_clear_rt_ok(&key->tib, rt))
            key->packed_clear_mask |= BITFIELD_BIT(rt);
         if (key->op[rt] == AGX_BG_LOAD && !key->preserve_resolve_outside &&
             color_att[rt].iview &&
             color_att[rt].iview->planes[0].background_raw32 &&
             !key->tib.spilled[rt] &&
             (agx_tilebuffer_offset_B(&key->tib, rt) & 3) == 0)
            key->raw32_load_mask |= BITFIELD_BIT(rt);
      }
   }
   if (!store && op == AGX_BG_CLEAR)
      key->reserved_preamble =
         multi_mrt_active ? 4 + 8 * attachment_count
         : rgba8_mrt && dual_mrt_active
            ? AGX3_G17P_RGBA8_MRT_CLEAR_PUSH_HALFS
         : r11g11b10_mrt && dual_mrt_active
            ? AGX3_G17P_R11G11B10_MRT_CLEAR_PUSH_HALFS
         : wboit_mrt && dual_mrt_active
            ? AGX3_G17P_WBOIT_MRT_CLEAR_PUSH_HALFS
            : AGX3_G17P_RT0_CLEAR_PUSH_HALFS;

   key->store_and_resolve &= store && op == AGX_EOT_STORE &&
                             attachment_count == 1 && !dual_mrt_active &&
                             !multi_mrt_active;
   struct agx_bg_eot_shader *shader =
      hk_get_bg_eot_shader(cmd, key);
   if (key->store_and_resolve && !hk_g17p_bg_eot_shader_supported(shader)) {
      /* Without the two-output program the pass stores its samples and
       * resolves them after the pass, as it did before the fused path. */
      key->store_and_resolve = false;
      shader = hk_get_bg_eot_shader(cmd, key);
   }
   const bool shader_resources_match =
      shader &&
      (store || (op == AGX_BG_EOT_NONE
                    ? shader->info.push_count == 0 && !shader->info.uses_txf
                 : agx3_g17p_rt0_bg_shader_resources_match(
                      op == AGX_BG_CLEAR ? AGX3_G17P_RT0_BG_CLEAR
                                         : AGX3_G17P_RT0_BG_RELOAD,
                      shader->info.push_count, shader->info.uses_txf)));
   if (!hk_g17p_bg_eot_shader_supported(shader) || !shader_resources_match) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return (struct hk_bg_eot){0};
   }

   size_t program_capacity;
   const char *program_label;
   if (op == AGX_BG_EOT_NONE) {
      program_capacity = AGX_IOTO_G17P_NO_RESOURCE_PROGRAM_SIZE;
      program_label = "G17P empty tile Ioto program";
   } else if (store) {
      /* The store-and-resolve program has two PBE outputs; Gallium bounds
       * its program the same way (agx_build_bg_eot()). */
      program_capacity =
         key->store_and_resolve ? AGX_IOTO_G17P_OCTA_EOT_PROGRAM_MAX_SIZE
         : multi_mrt_active     ? AGX_IOTO_G17P_QUAD_EOT_PROGRAM_MAX_SIZE
                                : AGX_IOTO_G17P_RT0_EOT_PROGRAM_SIZE;
      program_label = "G17P RT0 EOT Ioto program";
   } else if (op == AGX_BG_CLEAR) {
      program_capacity =
         multi_mrt_active ? AGX_IOTO_G17P_QUAD_CLEAR_PROGRAM_MAX_SIZE
         : rgba8_mrt && dual_mrt_active
            ? AGX_IOTO_G17P_RGBA8_MRT_CLEAR_PROGRAM_SIZE
         : r11g11b10_mrt && dual_mrt_active
            ? AGX_IOTO_G17P_RGBA8_MRT_CLEAR_PROGRAM_SIZE
         : wboit_mrt && dual_mrt_active
            ? AGX_IOTO_G17P_WBOIT_MRT_CLEAR_PROGRAM_SIZE
            : AGX_IOTO_G17P_RT0_CLEAR_PROGRAM_SIZE;
      program_label = "G17P RT0 clear Ioto program";
   } else {
      program_capacity = AGX_IOTO_G17P_RT0_RELOAD_PROGRAM_MAX_SIZE;
      program_label = "G17P RT0 reload Ioto program";
   }

   struct hk_ioto_reservation program_reservation;
   if (!hk_g17p_bg_eot_reserve(cmd, dc, program_capacity, program_label,
                               &program_reservation))
      return (struct hk_bg_eot){0};

   void *program_map = program_reservation.map;
   const uint64_t program_va = program_reservation.va;

   size_t program_length;
   uint64_t resource_spec;
   if (store && op == AGX_EOT_STORE) {
      struct hk_image_view *iview = color_att[0].iview;
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[0];
      /* A direct resolve is the pass's output, so only the pass's final
       * end-of-tile program may perform one. A partial render is a mid-frame
       * flush whose tile is reloaded by the draws that follow it, and a
       * resolve is not reloadable: it averages the samples away. The
       * mid-frame store therefore writes the multisample surface unresolved,
       * which is what key->multisample_store selects below.
       */
      const bool direct_resolve =
         !partial_render && !suspend_resume && !sparse_view_mask &&
         hk_agx3_g17p_direct_color_resolve_supported(
            &key->tib, info->colorAttachmentCount,
            att->resolveImageView != VK_NULL_HANDLE,
            att->resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT,
            att->storeOp == VK_ATTACHMENT_STORE_OP_STORE,
            r11g11b10_own_class);
      struct hk_image_view *target = direct_resolve
         ? color_att[0].resolve_iview : iview;
      struct hk_image_view *iview1 = dual_mrt_active
         ? color_att[1].iview : NULL;
      const bool target_pbe_valid =
         target && (key->tib.layered
                       ? target->planes[0].layered_eot_pbe_valid
                       : target->planes[0].eot_pbe_valid);
      const bool target1_pbe_valid =
         iview1 && (key->tib.layered
                       ? iview1->planes[0].layered_eot_pbe_valid
                       : iview1->planes[0].eot_pbe_valid);
      /* A G17P end-of-tile program writes either an ordinary single-sample
       * PBE target -- resolving the tile on the way out -- or, when the key
       * asked for it, the unresolved multisample surface through the separate
       * multisample IMGWBLK builtin. Those are different programs, so the
       * target's sample count has to agree with the one the key selected.
       *
       * Without this, storeOp = STORE on a multisample attachment picks
       * target = iview (direct resolve requires storeOp != STORE), skips the
       * samples != 1 check below because that is guarded by direct_resolve,
       * and writes single-sample data into a multisample surface with no
       * diagnostic. Refuse that combination instead of storing wrong pixels.
       */
      const bool multisample_store =
         agx_chip_native_agx3(dev->dev.chip) && key->multisample_store;
      /* The store-and-resolve program also writes the resolve attachment
       * through a second, single-sample PBE (key->store_and_resolve was only
       * admitted with both descriptors valid). */
      struct hk_image_view *resolve_view =
         key->store_and_resolve ? color_att[0].resolve_iview : NULL;
      if (!iview || !target ||
          (key->store_and_resolve &&
           (!multisample_store || direct_resolve || !resolve_view ||
            !resolve_view->planes[0].eot_pbe_valid ||
            resolve_view->vk.image->samples != 1 ||
            resolve_view->vk.format != iview->vk.format)) ||
          (agx_chip_native_agx3(dev->dev.chip) && !direct_resolve &&
           !multisample_store && target->vk.image->samples != 1) ||
          (multisample_store &&
           (direct_resolve || target != iview ||
            target->vk.image->samples != key->tib.nr_samples)) ||
          (direct_resolve &&
           (target->vk.image->samples != 1 ||
            target->vk.format != iview->vk.format)) ||
          !target_pbe_valid ||
          info->pColorAttachments[0].imageView == VK_NULL_HANDLE ||
          (dual_mrt_active &&
           (!iview1 || !target1_pbe_valid ||
            info->pColorAttachments[1].imageView == VK_NULL_HANDLE))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
         return (struct hk_bg_eot){0};
      }

      const unsigned descriptor_generation =
         agx_chip_descriptor_generation(dev->dev.chip);
      if (hk_pbe_descriptor_size(descriptor_generation) !=
          AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }
      static_assert(sizeof(struct hk_native_pbe_descriptor) ==
                       AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE,
                    "native PBE table stride");

      const struct hk_native_pbe_descriptor target_pbe =
         key->tib.layered ? target->planes[0].layered_eot
                          : target->planes[0].eot;
      struct hk_native_pbe_descriptor target1_pbe = {0};
      if (dual_mrt_active) {
         target1_pbe = key->tib.layered ? iview1->planes[0].layered_eot
                                        : iview1->planes[0].eot;
      }
      struct hk_native_pbe_descriptor pbe_arguments[4] = {target_pbe};
      /* The native resolve averages in linear space when its PBE requests
       * the sRGB transfer. Ordinary stores already have encoded tile bytes
       * and retain the unmodified end-of-tile descriptor. Check the unmapped
       * view format so this never depends on hk_eot_key_format(). */
      if (direct_resolve &&
          util_format_is_srgb(hk_format_to_pipe_format(iview->vk.format)) &&
          !(color_att[0].flags &
            VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR))
         ((uint8_t *)&pbe_arguments[0])[15] |= 0x20;

      if (resolve_view) {
         /* Output 1 resolves the same imageblock. As for the direct resolve,
          * its PBE averages in linear space for an sRGB format. */
         pbe_arguments[1] = resolve_view->planes[0].eot;
         if (util_format_is_srgb(key->tib.logical_format[0]) &&
             !(color_att[0].flags &
               VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR))
            ((uint8_t *)&pbe_arguments[1])[15] |= 0x20;
      }

      if (dual_mrt_active)
         pbe_arguments[1] = target1_pbe;
      if (multi_mrt_active) {
         for (unsigned rt = 1; rt < attachment_count; ++rt) {
            struct hk_image_view *view = color_att[rt].iview;
            if (!view || !view->planes[0].eot_pbe_valid ||
                view->vk.image->samples != 1 ||
                info->pColorAttachments[rt].imageView == VK_NULL_HANDLE) {
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
               return (struct hk_bg_eot){0};
            }
            pbe_arguments[rt] = view->planes[0].eot;
         }
      }
      /* End-of-tile outputs: one per stored target, plus the resolve. */
      const unsigned outputs = resolve_view ? 2 : attachment_count;
      const size_t pbe_argument_size =
         multi_mrt_active ? attachment_count * AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE
         : resolve_view   ? outputs * AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE
         : dual_mrt_active ? AGX_IOTO_G17P_RGBA8_MRT_PBE_ARGUMENT_SIZE
                         : AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE;
      const uint64_t pbe_argument_va =
         hk_g17p_bg_eot_upload(cmd, dc, pbe_arguments, pbe_argument_size, 32);
      if (!pbe_argument_va)
         return (struct hk_bg_eot){0};

      const struct agx3_g17p_rt0_eot_program_desc desc = {
         .program_va = program_va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .pbe_argument_va = pbe_argument_va,
         .imageblock_offset_B = agx_tilebuffer_offset_B(&key->tib, 0),
         .attachment_count = outputs,
         /* Layered MRT uses the shared array builtin, like Gallium. So does
          * the store-and-resolve pair, whose two outputs read one
          * imageblock offset. */
         .mixed_mrt = outputs >= 2,
         .imageblock_offset1_B =
            resolve_view         ? agx_tilebuffer_offset_B(&key->tib, 0)
            : attachment_count > 1 ? agx_tilebuffer_offset_B(&key->tib, 1)
                                   : 0,
         .imageblock_offset2_B = attachment_count > 2 ? agx_tilebuffer_offset_B(&key->tib, 2) : 0,
         .imageblock_offset3_B = attachment_count > 3 ? agx_tilebuffer_offset_B(&key->tib, 3) : 0,
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .staging_halfs = shader->info.agx3_staging_known
                            ? shader->info.agx3_staging_halfs : 0,
         .imageblock = {
            .sample_size_B = key->tib.sample_size_B,
            .nr_samples = key->tib.nr_samples,
            .tile_size_px = key->tib.tile_size,
         },
      };
      struct agx3_g17p_rt0_eot_program program;
      if (!agx3_g17p_rt0_eot_program_generate(dev->dev.chip, &desc,
                                               &program)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }

      memcpy(program_map, program.bytes, program.length);
      program_length = program.length;
      resource_spec = AGX_IOTO_G17P_EOT_RESOURCE_SPEC;

      /* Either way this program writes the resolve attachment, so the pass
       * has no resolve left to run after it. */
      if (direct_resolve || resolve_view)
         cmd->state.gfx.render.g17p_direct_color_resolve = true;
   } else if (op == AGX_BG_EOT_NONE) {
      const struct hk_agx3_g17p_graphics_program_desc desc = {
         .usc_clusters = dev->dev.params.num_clusters_total,
         .program_va = program_va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .compiler_d_valid = shader->info.agx3_staging_known,
         .compiler_d = (uint32_t)shader->info.agx3_staging_halfs * 2,
         .fragment = true,
         .imageblock = {
            .sample_size_B = key->tib.sample_size_B,
            .nr_samples = key->tib.nr_samples,
            .tile_size_px = key->tib.tile_size,
         },
      };
      struct hk_agx3_g17p_graphics_program program;
      if (!hk_agx3_g17p_basic_graphics_program_generate(dev->dev.chip, &desc,
                                                        &program)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }

      memcpy(program_map, program.bytes, program.length);
      program_length = program.length;
      if (!agx3_g17p_rt0_bg_resource_spec(
             dev->dev.chip, AGX3_G17P_RT0_BG_NONE, &resource_spec)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }
   } else {
      const VkRenderingAttachmentInfo *att_info = &info->pColorAttachments[0];
      struct hk_image_view *iview = color_att[0].iview;
      const VkRenderingAttachmentInfo *att_info1 =
         dual_mrt_active ? &info->pColorAttachments[1] : NULL;
      struct hk_image_view *iview1 =
         dual_mrt_active ? color_att[1].iview : NULL;
      if (!iview || att_info->imageView == VK_NULL_HANDLE ||
          (dual_mrt_active &&
           (!iview1 || att_info1->imageView == VK_NULL_HANDLE))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
         return (struct hk_bg_eot){0};
      }
      if (multi_mrt_active) {
         for (unsigned rt = 1; rt < attachment_count; ++rt) {
            struct hk_image_view *view = color_att[rt].iview;
            if (!view || view->vk.image->samples != 1 ||
                info->pColorAttachments[rt].imageView == VK_NULL_HANDLE) {
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
               return (struct hk_bg_eot){0};
            }
         }
      }

      const unsigned descriptor_generation =
         agx_chip_descriptor_generation(dev->dev.chip);
      if (hk_texture_descriptor_size(descriptor_generation) != 32 ||
          agx_chip_sampler_heap_element_size(dev->dev.chip) != 32) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }

      struct agx3_g17p_rt0_bg_program_desc desc = {
         .program_va = program_va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .staging_halfs = shader->info.agx3_staging_halfs,
         .clear_push_halfs = shader->info.push_count,
         .staging_known = shader->info.agx3_staging_known,
         .op = op == AGX_BG_CLEAR ? AGX3_G17P_RT0_BG_CLEAR
                                  : AGX3_G17P_RT0_BG_RELOAD,
         .imageblock = {
            .sample_size_B = key->tib.sample_size_B,
            .nr_samples = key->tib.nr_samples,
            .tile_size_px = key->tib.tile_size,
         },
      };

      if (op == AGX_BG_CLEAR) {
         static_assert(sizeof(att_info->clearValue.color) == 16, "fixed ABI");
         VkClearColorValue clear_values[4] = {0};
         assert(attachment_count <= ARRAY_SIZE(clear_values));
         for (unsigned rt = 0; rt < attachment_count; ++rt) {
            const VkClearColorValue *src =
               &info->pColorAttachments[rt].clearValue.color;
            clear_values[rt] = (key->packed_clear_mask & BITFIELD_BIT(rt))
               ? hk_pack_m5_clear_value(key->tib.logical_format[rt], src)
               : *src;
         }
         const size_t clear_size =
            multi_mrt_active ? 16 * attachment_count
            : rgba8_mrt && dual_mrt_active ? 32
            : r11g11b10_mrt && dual_mrt_active ? 28
            : wboit_mrt && dual_mrt_active ? 20 : 16;
         desc.clear_value_va =
            hk_g17p_bg_eot_upload(cmd, dc, clear_values, clear_size, 16);
         if (!desc.clear_value_va)
            return (struct hk_bg_eot){0};
      } else {
         /* Native texture-table entries occupy aligned 32-byte slots. RT1 is
          * native texture index2, so the exact MRT table retains index1 as a
          * zero gap. */
         static_assert(sizeof(struct hk_native_texture_descriptor) ==
                          AGX_TEXTURE_GEN9_LENGTH,
                       "native texture table stride");
         struct hk_native_texture_descriptor textures[7] = {
            *hk_bg_load_texture_desc(
               iview, key->tib.layered,
               (key->raw32_load_mask & BITFIELD_BIT(0)) != 0),
         };
         if (key->preserve_resolve_outside) {
            const struct hk_image_view *resolve = color_att[0].resolve_iview;
            textures[2] =
               *hk_bg_load_texture_desc(resolve, key->tib.layered, false);
            const VkRect2D area = cmd->state.gfx.render.area;
            const uint32_t bounds[4] = {
               area.offset.x, area.offset.y,
               area.offset.x + area.extent.width,
               area.offset.y + area.extent.height,
            };
            desc.resolve_bounds_va = hk_g17p_bg_eot_upload(
               cmd, dc, bounds, sizeof(bounds), 16);
            if (!desc.resolve_bounds_va)
               return (struct hk_bg_eot){0};
         }
         if (dual_mrt_active)
            textures[2] = *hk_bg_load_texture_desc(
               iview1, key->tib.layered,
               (key->raw32_load_mask & BITFIELD_BIT(1)) != 0);
         if (multi_mrt_active) {
            for (unsigned rt = 1; rt < attachment_count; ++rt)
               textures[2 * rt] = *hk_bg_load_texture_desc(
                  color_att[rt].iview, key->tib.layered,
                  (key->raw32_load_mask & BITFIELD_BIT(rt)) != 0);
         }
         const size_t texture_size = key->preserve_resolve_outside
            ? 3 * AGX_TEXTURE_GEN9_LENGTH : multi_mrt_active
            ? (2 * attachment_count - 1) * AGX_TEXTURE_GEN9_LENGTH : dual_mrt_active
            ? 3 * AGX_TEXTURE_GEN9_LENGTH : AGX_TEXTURE_GEN9_LENGTH;
         const uint64_t texture_va =
            hk_g17p_bg_eot_upload(cmd, dc, textures, texture_size,
                           AGX_TEXTURE_GEN9_LENGTH);
         const uint64_t sampler_va =
            dev->rodata.bo && dev->rodata.bo->va ? dev->rodata.bo->va->addr : 0;
         if (!texture_va || !sampler_va)
            return (struct hk_bg_eot){0};
         const uint64_t pointers[2] = {texture_va, sampler_va};
         const uint64_t table = hk_g17p_bg_eot_upload(cmd, dc, pointers, sizeof(pointers), 8);
         if (!table)
            return (struct hk_bg_eot){0};
         desc.texture_pointer_va = table;
         desc.sampler_pointer_va = table + sizeof(uint64_t);
      }

      struct agx3_g17p_rt0_bg_program program;
      if (!agx3_g17p_rt0_bg_program_generate(dev->dev.chip, &desc,
                                             &program)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }

      memcpy(program_map, program.bytes, program.length);
      program_length = program.length;
      if (!agx3_g17p_rt0_bg_resource_spec(dev->dev.chip, desc.op,
                                          &resource_spec)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }
   }

   const uint64_t published =
      hk_g17p_bg_eot_publish(cmd, dc, &program_reservation,
                             program_length);
   if (!published)
      return (struct hk_bg_eot){0};

   if (in_device)
      *in_device = dc != NULL;
   return (struct hk_bg_eot){
      .usc = published,
      .rsrc_spec = resource_spec,
   };
}

struct hk_g17p_bg_eot_cache_key {
   /* 8-byte aligned so the size is a whole number of words on 32-bit x86
    * too, where uint64_t members only need 4-byte alignment.
    */
   _Alignas(8) struct agx_tilebuffer_layout tib;
   uint32_t layers;
   uint8_t color_attachment_count;
   uint8_t agx2_resolve_mask;
   bool incomplete_render_area;
   bool suspend_resume;
   _Alignas(8) struct {
      uint64_t image_view;
      uint64_t resolve_image_view;
      VkClearColorValue clear;
      uint32_t load_op;
      uint32_t store_op;
      uint32_t resolve_mode;
      uint32_t flags;
   } attachments[HK_MAX_RTS];
};

static uint64_t
hk_g17p_bg_eot_cache_fingerprint(
   const struct hk_g17p_bg_eot_cache_key *key, size_t size)
{
   static_assert(offsetof(struct hk_g17p_bg_eot_cache_key, attachments) % 8 == 0 &&
                 sizeof(key->attachments[0]) % 8 == 0, "word-addressable key");
   const uint8_t *bytes = (const uint8_t *)key;
   uint64_t hash = UINT64_C(0x9e3779b97f4a7c15);
   for (unsigned i = 0; i < size / sizeof(uint64_t); ++i) {
      uint64_t word;
      memcpy(&word, bytes + i * sizeof(word), sizeof(word));
      hash ^= word + UINT64_C(0x9e3779b97f4a7c15) + (hash << 6) +
              (hash >> 2);
   }
   return hash;
}

struct hk_g17p_bg_eot_cache_entry *
hk_g17p_bg_eot_cache_get(struct hk_cmd_buffer *cmd,
                         const VkRenderingInfo *info,
                         bool incomplete_render_area)
{
   static_assert(sizeof(struct hk_g17p_bg_eot_cache_key) <=
                    HK_G17P_BG_EOT_CACHE_KEY_MAX,
                 "G17P BG/EOT cache key storage");

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_bg_eot_cache_supported(dev->dev.chip))
      return NULL;

   /* Only declared attachment slots have state. Include holes within the
    * declared range and every pass-wide field preceding the attachments.
    */
   struct hk_g17p_bg_eot_cache_key cache_key;
   assert(info->colorAttachmentCount <= ARRAY_SIZE(cache_key.attachments));
   const size_t key_size = offsetof(struct hk_g17p_bg_eot_cache_key, attachments) +
                           info->colorAttachmentCount * sizeof(cache_key.attachments[0]);
   memset(&cache_key, 0, key_size);
   cache_key.tib = cmd->state.gfx.render.tilebuffer;
   cache_key.layers = cmd->state.gfx.render.cr.layers;
   cache_key.color_attachment_count = info->colorAttachmentCount;
   cache_key.agx2_resolve_mask = cmd->state.gfx.render.agx2_resolve_mask;
   cache_key.incomplete_render_area = incomplete_render_area;
   cache_key.suspend_resume = hk_render_forbids_direct_resolve(
      cmd->state.gfx.render.flags, cmd->state.gfx.render.resumed_in_cb);
   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      cache_key.attachments[i].image_view = (uintptr_t)att->imageView;
      cache_key.attachments[i].load_op = att->loadOp;
      cache_key.attachments[i].store_op = att->storeOp;
      cache_key.attachments[i].flags = vk_get_rendering_attachment_flags(att);
      if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
         cache_key.attachments[i].clear = att->clearValue.color;
      if (att->resolveMode != VK_RESOLVE_MODE_NONE) {
         cache_key.attachments[i].resolve_image_view =
            (uintptr_t)att->resolveImageView;
         cache_key.attachments[i].resolve_mode = att->resolveMode;
      }
   }

   const uint64_t hash = hk_g17p_bg_eot_cache_fingerprint(&cache_key, key_size);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_g17p_bg_eot_cache_entry *cached = NULL;
   if (cmd->g17p_bg_eot_cache_used) {
      for (unsigned i = 0; i < HK_G17P_BG_EOT_CACHE_ENTRIES; ++i) {
         struct hk_g17p_bg_eot_cache_entry *entry =
            &cmd->g17p_bg_eot_cache[i];
         if (!entry->valid) {
            if (!cached)
               cached = entry;
            continue;
         }
         if (entry->hash == hash && entry->key_size == key_size &&
             !memcmp(entry->key, &cache_key, key_size)) {
            gfx->render.g17p_direct_color_resolve |=
               entry->direct_color_resolve_variants != 0;
            return entry;
         }
      }
   } else {
      cached = &cmd->g17p_bg_eot_cache[0];
   }

   if (!cached)
      cached = &cmd->g17p_bg_eot_cache[
         cmd->g17p_bg_eot_cache_next++ % HK_G17P_BG_EOT_CACHE_ENTRIES];

   memcpy(cached->key, &cache_key, key_size);
   cached->hash = hash;
   cached->key_size = key_size;
   cached->valid_variants = 0;
   cached->direct_color_resolve_variants = 0;
   cached->dev_entry = NULL;
   cached->valid = true;
   cmd->g17p_bg_eot_cache_used = true;

   /* frg-codegen v4 BG/EOT device cache: one value lookup per new
    * pass. Entries are append-only and published with release ordering, so
    * steady-state hits read without locking dc->lock; misses fall back to the
    * lock to insert a fresh device entry that hk_build_bg_eot() fills. */
   struct hk_g17p_bg_eot_dev_cache *dc = dev->g17p_bg_eot_dev_cache;
   struct hk_g17p_bg_eot_dev_key dkey;
   uint16_t dkey_size = 0;
   if (dc && hk_g17p_bg_eot_dev_key_init(cmd, info, incomplete_render_area,
                                         &dkey, &dkey_size)) {
      const uint64_t dhash = hk_g17p_bg_eot_dev_hash(&dkey, dkey_size);
      struct hk_g17p_bg_eot_dev_entry *de =
         hk_g17p_bg_eot_dev_find(dc, &dkey, dkey_size, dhash);
      if (likely(de != NULL)) {
         const uint8_t state =
            __atomic_load_n(&de->variant_state, __ATOMIC_ACQUIRE);
         const uint8_t valid = state & 0xfu;
         const uint8_t resolve_mask = (state >> 4) & 0xfu;
         for (unsigned v = 0; v < ARRAY_SIZE(de->program); ++v) {
            if (valid & BITFIELD_BIT(v))
               cached->program[v] = de->program[v];
         }
         cached->valid_variants = valid;
         cached->direct_color_resolve_variants = resolve_mask;
         gfx->render.g17p_direct_color_resolve |= resolve_mask != 0;
         cached->dev_entry = de;
      } else {
         simple_mtx_lock(&dc->lock);
         de = hk_g17p_bg_eot_dev_find(dc, &dkey, dkey_size, dhash);
         if (!de && !dc->full)
            de = hk_g17p_bg_eot_dev_insert(dc, &dkey, dkey_size, dhash);
         if (de) {
            const uint8_t state = de->variant_state;
            const uint8_t valid = state & 0xfu;
            const uint8_t resolve_mask = (state >> 4) & 0xfu;
            for (unsigned v = 0; v < ARRAY_SIZE(de->program); ++v) {
               if (valid & BITFIELD_BIT(v))
                  cached->program[v] = de->program[v];
            }
            cached->valid_variants = valid;
            cached->direct_color_resolve_variants = resolve_mask;
            gfx->render.g17p_direct_color_resolve |= resolve_mask != 0;
         }
         cached->dev_entry = de;
         simple_mtx_unlock(&dc->lock);
      }
   }
   return cached;
}

static unsigned
hk_m5_vertex_secondary_storage(const struct agx_linked_shader *linked)
{
   const unsigned staging_B = linked->g17p_compiler_d_valid
                                ? linked->g17p_compiler_d
                                : linked->nr_gprs;

   /* Native setVertexVariant adds ShaderInfo42 and ShaderInfo38 times the
    * descriptor's maxVertexCallStackDepth. Ordinary pipelines default to one;
    * the linked monolithic shader publishes the same staging extent in both
    * fields. This is the staging footprint used by SPECTPR, not UVS output.
    */
   return staging_B * 2;
}


/* The object program of a native mesh draw: the compiled API task shader when
 * one is bound (opt-in, G17S), else the mesh shader's passthrough or
 * predicated object. */
static inline struct hk_shader *
hk_native_mesh_object(struct hk_graphics_state *gfx, bool *task)
{
   /* A G17P software task kernel is a compute program, run ahead of the
    * render; the mesh shader's own object launches the children. */
   if (gfx->shaders[MESA_SHADER_TASK] &&
       gfx->shaders[MESA_SHADER_TASK]->variants[0].b.info.stage !=
          MESA_SHADER_COMPUTE) {
      *task = true;
      return &gfx->shaders[MESA_SHADER_TASK]->variants[0];
   }
   *task = false;
   return &gfx->shaders[MESA_SHADER_MESH]->variants[gfx->mesh.object_params
      ? HK_MESH_VARIANT_PREDICATED_OBJECT : HK_MESH_VARIANT_RAST];
}

static ATTRIBUTE_NOINLINE void
hk_m5_note_render_resources_slow(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *vs = hk_bound_hw_vs(gfx);
   struct hk_linked_shader *linked_vs = vs && vs->only_linked
      ? vs->only_linked : gfx->linked[MESA_SHADER_VERTEX];
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   const bool mesh = gfx->shaders[MESA_SHADER_MESH] != NULL;
   struct hk_shader *fs = hk_bound_fs(cmd);
   hk_m5_accumulate_shader_writes(&cs->m5_shader_writes_memory,
                                  vs && vs->info.writes_external_memory);
   hk_m5_accumulate_shader_writes(&cs->m5_shader_writes_memory,
                                  fs && fs->info.writes_external_memory);
   if (mesh) {
      bool task;
      struct hk_shader *object = hk_native_mesh_object(gfx, &task);
      hk_m5_accumulate_shader_writes(&cs->m5_shader_writes_memory,
                                     object->info.writes_external_memory);
   }
   if (cs->m5_shader_writes_memory || gfx->xfb_enabled ||
       gfx->render.m5_attachments_reach_memory)
      hk_sync_note_memory_write(cmd, cs);
   const bool v2 = dev->dev.params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   struct drm_asahi_render_program_v2 programs[3] = {
      [1] = {
         .legacy = {
            .stage = 1,
            .threadgroup_bytes = cs->tile_resources.threadgroup_bytes,
            .imageblock_bytes = cs->tile_resources.imageblock_bytes,
            .multisample_bytes = cs->tile_resources.multisample_bytes,
         },
      },
   };
   if (linked_vs) {
      programs[0].legacy.primary_bytes = MAX2(linked_vs->b.scratch_size,
                                               linked_vs->b.agx3_spectpr_scratch_size);
      cs->m5_vertex_tps |= programs[0].legacy.primary_bytes != 0 ||
                           (vs && (vs->b.info.scratch_size ||
                                   vs->b.info.preamble_scratch_size));
      programs[0].legacy.secondary_bytes = hk_m5_vertex_secondary_storage(&linked_vs->b);
   }
   if (linked_fs)
      programs[1].legacy.primary_bytes = MAX2(linked_fs->b.scratch_size,
                                               linked_fs->b.agx3_spectpr_scratch_size);
   if (mesh) {
      if (!v2) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      programs[0].legacy.threadgroup_bytes = vs->b.info.local_size;
      programs[0].threads = vs->b.info.workgroup_size[0] *
         vs->b.info.workgroup_size[1] * vs->b.info.workgroup_size[2];
      programs[0].usage_flags = DRM_ASAHI_RENDER_PROGRAM_MESH;
      bool task;
      struct hk_shader *object = hk_native_mesh_object(gfx, &task);
      programs[2].legacy.threadgroup_bytes = object->b.info.local_size;
      programs[2].legacy.primary_bytes =
         MAX2(object->only_linked->b.scratch_size,
              object->only_linked->b.agx3_spectpr_scratch_size);
      cs->m5_vertex_tps |= programs[2].legacy.primary_bytes != 0 ||
                           object->b.info.scratch_size ||
                           object->b.info.preamble_scratch_size;
      programs[2].legacy.secondary_bytes =
         hk_m5_vertex_secondary_storage(&object->only_linked->b);
      programs[2].threads = task ? object->b.info.workgroup_size[0] *
                                   object->b.info.workgroup_size[1] *
                                   object->b.info.workgroup_size[2]
                                 : 3;
      programs[2].usage_flags = DRM_ASAHI_RENDER_PROGRAM_OBJECT;
      /* A task stage compiled for the native object->mesh record asks the
       * kernel for the TA mesh rendering buffer that backs it. That buffer
       * backs the payload too, so a task whose mesh reads no grid
       * (hk_mesh_info::m5_no_grid_record) asks for it the same way. */
      if (task && hk_m5_task_record(dev->dev.params.features))
         programs[2].usage_flags |= DRM_ASAHI_RENDER_PROGRAM_TASK;
   }
   const struct drm_asahi_render_program legacy[2] = {programs[0].legacy, programs[1].legacy};
   const size_t count = mesh ? 3 : 2;
   const void *values = v2 ? (const void *)programs : (const void *)legacy;
   const size_t bytes = v2 ? count * sizeof(programs[0]) : sizeof(legacy);
   static_assert(sizeof(cs->m5_render_resources_last) >= sizeof(programs),
                 "the last entry fits");
   /* Consecutive draws mostly repeat the previous entry. */
   if (cs->m5_render_resources_last_size == bytes &&
       !memcmp(cs->m5_render_resources_last, values, bytes))
      return;
   memcpy(cs->m5_render_resources_last, values, bytes);
   cs->m5_render_resources_last_size = bytes;
   for (size_t off = 0; off + bytes <= cs->render_resources.size; off += v2 ? sizeof(programs[0]) : sizeof(legacy[0])) {
      if (!memcmp((char *)cs->render_resources.data + off, values, bytes))
         return;
   }
   util_dynarray_append_array(&cs->render_resources, uint8_t, values, bytes);
}

static inline void
hk_m5_note_render_resources(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   /* Native AGX3 chips publish no render resources. hk_flush_gfx_state() has
    * already added the memory writes of every bound program to the stream. */
   if (likely(agx_chip_native_agx3(dev->dev.chip))) {
      if (unlikely(cs->m5_shader_writes_memory || gfx->xfb_enabled ||
                   gfx->render.m5_attachments_reach_memory))
         hk_sync_note_memory_write(cmd, cs);
      return;
   }
   if (!agx_chip_g17_m5(dev->dev.chip))
      return;
   hk_m5_note_render_resources_slow(cmd, cs);
}

static bool
hk_m5_has_color(const struct agx_tilebuffer_layout *tib)
{
   for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
      if (tib->logical_format[rt] != PIPE_FORMAT_NONE)
         return true;
   }
   return false;
}

static bool
hk_m5_empty_tile_layout_supported(const struct agx_tilebuffer_layout *tib)
{
   if (hk_m5_has_color(tib) || agx_tilebuffer_spills(tib))
      return false;
   /* A layered pass reserves one eight-byte sample, as native M5 does. */
   if (tib->nr_samples <= 1)
      return tib->sample_size_B == (tib->layered ? 8 : 0) &&
             tib->tile_size == 32 * 32;
   /* Shared tile allocation reserves one eight-byte sample even when only
    * depth/stencil is attached. Keep its allocation and sample geometry. */
   return tib->sample_size_B == 8 &&
          ((tib->nr_samples == 2 && tib->tile_size == 32 * 32) ||
           (tib->nr_samples == 4 && tib->tile_size == 32 * 16) ||
           (tib->nr_samples == 8 && tib->tile_size == 16 * 16));
}

/* Colour tile allocations an image-operation-free tile program can carry:
 * the same SpecLM imageblock geometry every M5 colour program encodes. */
static bool
hk_m5_color_imageblock_supported(const struct agx_tilebuffer_layout *tib)
{
   if (!hk_m5_has_color(tib) || tib->layered || agx_tilebuffer_spills(tib) ||
       !tib->sample_size_B || (tib->sample_size_B & 7) ||
       tib->sample_size_B > 248)
      return false;
   return (tib->nr_samples == 1 && tib->tile_size == 32 * 32) ||
          (tib->nr_samples == 2 && tib->tile_size == 32 * 32) ||
          (tib->nr_samples == 4 && tib->tile_size == 32 * 16) ||
          (tib->nr_samples == 8 && tib->tile_size == 16 * 16);
}

static bool
hk_m5_mrt_tile_layout(const struct hk_rendering_state *render,
                      struct agx_tilebuffer_layout *tile)
{
   *tile = render->tilebuffer;
   for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
      if (tile->spilled[rt]) {
         tile->spilled[rt] = false;
         tile->logical_format[rt] = PIPE_FORMAT_NONE;
      }
   }
   return true;
}

static bool
hk_m5_mrt_layout_supported(const struct hk_rendering_state *render)
{
   const unsigned count = render->color_att_count;
   struct agx_tilebuffer_layout tile;
   if (!hk_m5_mrt_tile_layout(render, &tile))
      return false;
   if (count <= HK_MAX_RTS && render->layer_count == 1 && !render->view_mask &&
       hk_m5_empty_tile_layout_supported(&render->tilebuffer))
      return true;
   if (count > HK_MAX_RTS ||
       (render->tilebuffer.nr_samples != 1 &&
        render->tilebuffer.nr_samples != 2 &&
        render->tilebuffer.nr_samples != 4 &&
        render->tilebuffer.nr_samples != 8) ||
       (render->tilebuffer.tile_size != 32 * 32 &&
        render->tilebuffer.tile_size != 32 * 16 &&
        render->tilebuffer.tile_size != 16 * 16) ||
       agx_tilebuffer_spills(&tile))
      return false;
   unsigned active = 0;
   for (unsigned rt = 0; rt < count; ++rt) {
      const struct hk_image_view *view = render->color_att[rt].iview;
      if (!view)
         continue;
      if (render->tilebuffer.spilled[rt]) continue;
      active++;
      const unsigned selector =
         agx_g17p_mrt_eot_selector(render->tilebuffer.logical_format[rt]);
      if (view->vk.image->samples != render->tilebuffer.nr_samples ||
          (selector != 0x15 && selector != 0x35 && selector != 0x55 &&
           selector != 0x75 && selector != 0x95))
         return false;
      const struct hk_image_view *resolve = render->color_att[rt].resolve_iview;
      if (resolve && (view->vk.image->samples <= 1 ||
                      resolve->vk.image->samples != 1 ||
                      resolve->vk.format != view->vk.format ||
                      !resolve->planes[0].eot_pbe_valid))
         return false;
   }
   if (active > 1 &&
       agx_g17p_classify_mrt(&tile) == AGX_G17P_MRT_NONE)
      return false;
   return true;
}

/* A tile shader is device-owned. Cache only its immutable launch bytes;
 * every pass still allocates and publishes its own program and descriptors.
 * Preserve the normal load schedule and fall back for non-fitting addresses. */
struct hk_m5_tile_template {
   struct hk_m5_tile_template *next;
   struct agx3_g17p_graphics_program_desc desc;
   struct agx3_ioto_uniform_range ranges[HK_G17P_PATCH_MAX_RANGES];
   struct hk_g17p_patch_plan plan;
   bool store;
   uint16_t length;
   uint8_t bytes[];
};

static bool
hk_m5_tile_matches(const struct hk_m5_tile_template *t,
                   const struct agx3_g17p_graphics_program_desc *d, bool store)
{
   const struct agx3_g17p_graphics_program_desc *a = &t->desc;
   if (t->store != store || a->shader_va != d->shader_va ||
       a->shader_binary_size != d->shader_binary_size ||
       a->scratch_size != d->scratch_size || a->nr_gprs != d->nr_gprs ||
       a->compiler_d_valid != d->compiler_d_valid || a->compiler_d != d->compiler_d ||
       a->imageblock.sample_size_B != d->imageblock.sample_size_B ||
       a->imageblock.nr_samples != d->imageblock.nr_samples ||
       a->imageblock.tile_size_px != d->imageblock.tile_size_px ||
       a->uniform_range_count != d->uniform_range_count)
      return false;
   for (unsigned i = 0; i < d->uniform_range_count; ++i)
      if (t->ranges[i].start_halfs != d->uniform_ranges[i].start_halfs ||
          t->ranges[i].size_halfs != d->uniform_ranges[i].size_halfs)
         return false;
   return hk_g17p_patch_plan_fits(&t->plan, d->uniform_ranges);
}

static bool
hk_m5_tile_program_bound(enum agx_chip chip,
                         const struct agx3_ioto_uniform_range *ranges,
                         unsigned range_count, size_t *capacity)
{
   const bool g18 = chip == AGX_CHIP_G18G;
   if (!agx3_g17g_graphics_program_bound(g18 ? AGX_CHIP_G17G : chip, ranges,
                                         range_count, capacity))
      return false;
   if (g18)
      *capacity *= 2;
   return true;
}

/* Per-thread storage for the G18G tile program cache (about 9 KiB). Only a
 * pointer lives in static TLS; the cache is allocated on first use and freed
 * on thread exit through tss_t. libvulkan_asahi builds with the initial-exec
 * TLS model, and a dlopen() only gets glibc's small static TLS surplus, so a
 * large _Thread_local array makes loading fail with "cannot allocate memory
 * in static TLS block". Same scheme as agx3_binder.c. */
static tss_t hk_g18_tile_cache_key;
static once_flag hk_g18_tile_cache_once = ONCE_FLAG_INIT;
static bool hk_g18_tile_cache_key_valid;
static _Thread_local void *hk_g18_tile_cache_tls;

static void
hk_g18_tile_cache_key_init(void)
{
   hk_g18_tile_cache_key_valid =
      tss_create(&hk_g18_tile_cache_key, free) == thrd_success;
}

static void *
hk_g18_tile_cache_get(size_t size)
{
   void *cache = hk_g18_tile_cache_tls;
   if (cache)
      return cache;
   call_once(&hk_g18_tile_cache_once, hk_g18_tile_cache_key_init);
   if (!hk_g18_tile_cache_key_valid)
      return NULL;
   cache = calloc(1, size);
   if (cache && tss_set(hk_g18_tile_cache_key, cache) != thrd_success) {
      free(cache);
      cache = NULL;
   }
   hk_g18_tile_cache_tls = cache;
   return cache;
}

static bool
hk_m5_tile_program(struct hk_device *dev, struct agx_bg_eot_shader *shader,
                   const struct agx3_g17p_graphics_program_desc *d, bool store,
                   struct agx3_g17p_graphics_program *program)
{
   if (dev->dev.chip == AGX_CHIP_G18G) {
      struct g18_tile_cache_key {
         uint64_t shader_va;
         uint32_t shader_binary_size;
         uint32_t scratch_size;
         uint32_t compiler_d;
         uint32_t tib_sample_size_B;
         uint32_t tib_nr_samples;
         uint32_t tib_tile_size;
         uint32_t threadgroup_memory_size_B;
         uint32_t usc_clusters;
         uint16_t nr_gprs;
         uint16_t shader_gprs;
         uint8_t flags;
         uint8_t colour_classes;
         uint8_t store;
         uint8_t range_count;
         uint16_t start_halfs[2];
         uint16_t size_halfs[2];
         uint32_t hi[2];
         int64_t delta01;
      };
      struct g18_tile_cache_entry {
         struct g18_tile_cache_key key;
         uint16_t len;
         uint16_t lo_off[2];
         uint8_t has_lo[2];
         uint8_t valid;
         uint8_t bytes[512];
      };
      struct g18_tile_cache {
         struct g18_tile_cache_entry entries[16];
         unsigned next;
      };
      struct g18_tile_cache *g18_tile_cache = NULL;

      const unsigned range_count = d->uniform_range_count;
      const bool tcache_wanted =
         !d->cprog_inputs && !d->preshader &&
         d->constant_program.code_size == 0 &&
         range_count >= 1 && range_count <= 2 &&
         (uint32_t)d->uniform_ranges[0].address > 0xffffu &&
         (range_count == 1 ||
          (uint32_t)d->uniform_ranges[1].address > 0xffffu);
      if (tcache_wanted)
         g18_tile_cache = hk_g18_tile_cache_get(sizeof(*g18_tile_cache));
      const bool tcache_eligible = g18_tile_cache != NULL;
      struct g18_tile_cache_key tkey;
      if (tcache_eligible) {
         memset(&tkey, 0, sizeof(tkey));
         tkey.shader_va = d->shader_va;
         tkey.shader_binary_size = d->shader_binary_size;
         tkey.scratch_size = d->scratch_size;
         tkey.compiler_d = d->compiler_d;
         tkey.tib_sample_size_B = d->imageblock.sample_size_B;
         tkey.tib_nr_samples = d->imageblock.nr_samples;
         tkey.tib_tile_size = d->imageblock.tile_size_px;
         tkey.threadgroup_memory_size_B = d->threadgroup_memory_size_B;
         tkey.usc_clusters = d->usc_clusters;
         tkey.nr_gprs = d->nr_gprs;
         tkey.shader_gprs = (uint16_t)shader->info.nr_gprs;
         tkey.flags = (d->compiler_d_valid ? 1u : 0u) |
                      (d->fragment ? 2u : 0u) |
                      (d->writes_sample_mask ? 4u : 0u) |
                      (d->preloaded_root ? 8u : 0u) |
                      (d->patchable ? 16u : 0u);
         tkey.colour_classes = d->colour_classes;
         tkey.store = store ? 1 : 0;
         tkey.range_count = (uint8_t)range_count;
         for (unsigned r = 0; r < range_count; ++r) {
            tkey.start_halfs[r] = d->uniform_ranges[r].start_halfs;
            tkey.size_halfs[r] = d->uniform_ranges[r].size_halfs;
            tkey.hi[r] = (uint32_t)(d->uniform_ranges[r].address >> 32);
         }
         tkey.delta01 =
            range_count == 2
               ? (int64_t)(d->uniform_ranges[1].address -
                           d->uniform_ranges[0].address)
               : 0;
         for (unsigned e = 0; e < 16; ++e) {
            const struct g18_tile_cache_entry *ce =
               &g18_tile_cache->entries[e];
            if (ce->valid && ce->len <= sizeof(program->bytes) &&
                !memcmp(&ce->key, &tkey, sizeof(tkey))) {
               memcpy(program->bytes, ce->bytes, ce->len);
               for (unsigned r = 0; r < range_count; ++r) {
                  if (ce->has_lo[r]) {
                     uint32_t lo = (uint32_t)d->uniform_ranges[r].address;
                     memcpy(program->bytes + ce->lo_off[r], &lo, 4);
                  }
               }
               program->length = ce->len;
               return true;
            }
         }
      }

      if (!agx3_g18g_general_tile_program_generate(d, store, program))
         return false;
      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, program->length), program->bytes,
             program->length);
      const struct agx3_transcode_ioto ioto = {
         .api_program = false,
         .shader_gprs = shader->info.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      const bool ok = agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at) &&
                      code.size <= sizeof(program->bytes);
      if (ok) {
         memcpy(program->bytes, code.data, code.size);
         program->length = code.size;
      } else {
         mesa_loge("hk: G18G tile Ioto not re-encoded: %s at +0x%x",
                   why ? why : "longer than program buffer", at);
      }
      util_dynarray_fini(&code);
      if (ok && tcache_eligible &&
          program->length <= sizeof(g18_tile_cache->entries[0].bytes)) {
         uint16_t lo_off[2] = {0, 0};
         uint8_t has_lo[2] = {0, 0};
         bool ok_patch = true;
         for (unsigned r = 0; r < range_count; ++r) {
            uint32_t want = (uint32_t)d->uniform_ranges[r].address;
            const int matches = agx3d_ioto_find_ldimm_u32(
               program->bytes, program->length, want, &lo_off[r]);
            if (matches == 1) {
               has_lo[r] = 1;
            } else if (r == 1 && matches == 0 && has_lo[0] &&
                       tkey.delta01 >= 0 && tkey.delta01 <= 64) {
               has_lo[r] = 0;
            } else {
               ok_patch = false;
               break;
            }
         }
         if (ok_patch && has_lo[0]) {
            struct g18_tile_cache_entry *ce =
               &g18_tile_cache->entries[g18_tile_cache->next++ & 15u];
            ce->key = tkey;
            ce->len = (uint16_t)program->length;
            ce->lo_off[0] = lo_off[0];
            ce->lo_off[1] = lo_off[1];
            ce->has_lo[0] = has_lo[0];
            ce->has_lo[1] = has_lo[1];
            memcpy(ce->bytes, program->bytes, program->length);
            ce->valid = 1;
         }
      }
      return ok;
   }

   if (!d->fragment || d->writes_sample_mask || d->colour_classes ||
       d->preloaded_root || d->patchable || d->threadgroup_memory_size_B ||
       d->constant_program.code_size || (d->cprog_inputs && d->cprog_inputs->count) ||
       d->uniform_range_count > HK_G17P_PATCH_MAX_RANGES)
      return agx3_g17g_tile_program_generate(dev->dev.chip, d, store, program);

   simple_mtx_lock(&dev->bg_eot.lock);
   struct hk_m5_tile_template *selected = NULL;
   unsigned count = 0;
   for (struct hk_m5_tile_template *t = shader->m5_tile_templates; t; t = t->next) {
      ++count;
      if (hk_m5_tile_matches(t, d, store)) {
         selected = t;
         break;
      }
   }
   /* Bound memory even for layouts whose addresses change incompatibly. */
   if (!selected && count < 8) {
      struct agx3_g17p_graphics_program_template *fresh = calloc(1, sizeof(*fresh));
      if (fresh && agx3_g17g_tile_program_template_generate(dev->dev.chip, d, store, fresh)) {
         struct hk_m5_tile_template *t =
            rzalloc_size(shader, sizeof(*t) + fresh->program.length);
         if (t && hk_g17p_patch_plan_init(&t->plan, d->uniform_ranges,
                  d->uniform_range_count, fresh->relocations,
                  fresh->relocation_count, fresh->program.length, false)) {
            t->desc = *d;
            t->desc.uniform_ranges = t->ranges;
            t->desc.cprog_inputs = NULL;
            if (d->uniform_range_count)
               memcpy(t->ranges, d->uniform_ranges,
                      d->uniform_range_count * sizeof(t->ranges[0]));
            t->store = store;
            t->length = fresh->program.length;
            memcpy(t->bytes, fresh->program.bytes, t->length);
            t->next = shader->m5_tile_templates;
            shader->m5_tile_templates = selected = t;
         } else {
            ralloc_free(t);
         }
      }
      free(fresh);
   }
   simple_mtx_unlock(&dev->bg_eot.lock);
   if (!selected)
      return agx3_g17g_tile_program_generate(dev->dev.chip, d, store, program);

   program->length = selected->length;
   memcpy(program->bytes, selected->bytes, selected->length);
   hk_g17p_patch_plan_apply(&selected->plan, d->uniform_ranges, program->bytes);
   if (dev->dev.debug & AGX_DBG_VERIFY) {
      struct agx3_g17p_graphics_program fresh;
      if (!agx3_g17g_tile_program_generate(dev->dev.chip, d, store, &fresh) ||
          fresh.length != program->length ||
          memcmp(fresh.bytes, program->bytes, program->length)) {
         mesa_loge("M5 cached tile launch differs from fresh composition");
         return false;
      }
   }
   return true;
}

static struct hk_bg_eot
hk_build_m5_mrt_bg_eot(struct hk_cmd_buffer *cmd, struct agx_bg_eot_key *key,
                       const VkRenderingInfo *info, bool store,
                       bool partial_render)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const unsigned count = info->colorAttachmentCount;
   unsigned active[HK_MAX_RTS], active_count = 0;
   bool loads = false, clears = false;
   bool resolving = false;
   struct agx_bg_eot_key tile_key = *key;
   struct agx_bg_eot_shader *shader = NULL;
   if (!hk_m5_mrt_tile_layout(render, &tile_key.tib))
      goto unsupported;
   for (unsigned rt = 0; rt < count; ++rt) {
      if (!render->tilebuffer.spilled[rt]) continue;
      tile_key.op[rt] = AGX_BG_EOT_NONE;
   }
   key = &tile_key;
   if (store && !partial_render) {
      bool shader_resolve = false;
      for (unsigned rt = 0; rt < count; ++rt)
         resolving |= render->color_att[rt].resolve_iview != NULL;
      for (unsigned rt = 0; rt < count; ++rt) {
         /* The EOT resolve averages the samples of a tile. Only AVERAGE may
          * use it: SAMPLE_ZERO (every integer resolve, Vulkan 1.4 table
          * "resolve modes") averaged produces values that are neither
          * sample, so it resolves from the stored samples after the pass. */
         shader_resolve |= render->color_att[rt].resolve_iview &&
            (hk_agx3_format_needs_shader_resolve(key->tib.logical_format[rt]) ||
             info->pColorAttachments[rt].storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
             info->pColorAttachments[rt].resolveMode !=
                VK_RESOLVE_MODE_AVERAGE_BIT);
      }
      /* Raw tile words need floating-point arithmetic after the store.
       * Keep all attachments together on the shared shader resolve path. */
      resolving &= !shader_resolve && !agx_tilebuffer_spills(&render->tilebuffer);
   }
   if (count != render->color_att_count || !hk_m5_mrt_layout_supported(render))
      goto unsupported;
   for (unsigned rt = 0; rt < count; ++rt) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[rt];
      if (!render->color_att[rt].iview) {
         if (key->op[rt] != AGX_BG_EOT_NONE)
            goto unsupported;
         continue;
      }
      const bool has_resolve = att->resolveMode != VK_RESOLVE_MODE_NONE;
      /* An attachment the EOT does not store (a final EOT of a DONT_CARE or
       * NONE attachment without resolve) is simply absent from the store:
       * the M5 multi-target EOT numbers its PBEs and offset arguments by
       * stored target only. A partial EOT stores every attachment
       * (key->op), whatever its API store operation. */
      if (store && key->op[rt] == AGX_BG_EOT_NONE)
         continue;
      if (render->tilebuffer.spilled[rt]) continue;
      active[active_count++] = rt;
      /* A final resolve-only EOT writes the single-sample descriptors.
       * Partial EOTs always preserve the multisample source for reload. */
      if ((has_resolve && att->resolveMode != VK_RESOLVE_MODE_AVERAGE_BIT &&
           att->resolveMode != VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) ||
          (resolving && (!has_resolve ||
                         att->storeOp == VK_ATTACHMENT_STORE_OP_STORE)))
         goto unsupported;
      if (store) {
         if (key->op[rt] != AGX_EOT_STORE)
            goto unsupported;
      } else {
         if (key->op[rt] == AGX_BG_EOT_NONE &&
             att->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
            key->op[rt] = AGX_BG_CLEAR;
         if (key->op[rt] != AGX_BG_LOAD && key->op[rt] != AGX_BG_CLEAR)
            goto unsupported;
         loads |= key->op[rt] == AGX_BG_LOAD;
         clears |= key->op[rt] == AGX_BG_CLEAR;
         if (agx_chip_g17_m5(dev->dev.chip) && key->tib.nr_samples == 1) {
            if (key->op[rt] == AGX_BG_CLEAR &&
                agx_m5_packed_clear_rt_ok(&key->tib, rt))
               key->packed_clear_mask |= BITFIELD_BIT(rt);
            if (key->op[rt] == AGX_BG_LOAD &&
                render->color_att[rt].iview->planes[0].background_raw32 &&
                (agx_tilebuffer_offset_B(&key->tib, rt) & 3) == 0)
               key->raw32_load_mask |= BITFIELD_BIT(rt);
         }
      }
   }
   for (unsigned rt = count; rt < HK_MAX_RTS; ++rt) {
      if (key->op[rt] != AGX_BG_EOT_NONE)
         goto unsupported;
   }
   key->mixed_mrt = true;
   key->multisample_store = store && !resolving && key->tib.nr_samples > 1;
   const unsigned clear_base = loads ? 8 : 4;
   if (clears)
      key->reserved_preamble = clear_base + 8 * count;
   shader = hk_get_bg_eot_shader(cmd, key);
   if (!shader || !shader->info.nr_gprs || !shader->info.agx3_staging_known ||
       shader->info.scratch_size || shader->info.has_preamble ||
       shader->info.push_count != key->reserved_preamble ||
       shader->info.uses_txf != loads)
      goto unsupported;

   struct agx3_ioto_uniform_range ranges[3];
   unsigned range_count = 0;
   if (store) {
      struct hk_native_pbe_descriptor descriptors[HK_MAX_RTS];
      uint64_t arguments[1 + HK_MAX_RTS] = {0};
      for (unsigned i = 0; i < active_count; ++i) {
         const unsigned rt = active[i];
         const struct hk_image_view *view = resolving
            ? render->color_att[rt].resolve_iview : render->color_att[rt].iview;
         if (!view || !(key->tib.layered
                           ? view->planes[0].layered_eot_pbe_valid
                           : view->planes[0].eot_pbe_valid))
            goto unsupported;
         descriptors[i] = key->tib.layered ? view->planes[0].layered_eot
                                            : view->planes[0].eot;
         if (resolving && util_format_is_srgb(key->tib.logical_format[rt]) &&
             !(render->color_att[rt].flags &
               VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR))
            ((uint8_t *)&descriptors[i])[15] |= 0x20;
      }
      uint64_t pbes = hk_pool_upload(cmd, descriptors,
                                      active_count * sizeof(descriptors[0]), 32);
      if (!pbes)
         return (struct hk_bg_eot){0};
      /* Genuine builtin ABI: U0 is the contiguous PBE table pointer;
       * U4+4rt carries each tile byte offset. IMGWBLK selects descriptorrt. */
      arguments[0] = pbes;
      for (unsigned i = 0; i < active_count; ++i) {
         const unsigned rt = active[i];
         arguments[1 + i] = agx_tilebuffer_offset_B(&key->tib, rt);
      }
      uint64_t table = hk_pool_upload(cmd, arguments, 8 * (1 + active_count), 16);
      if (!table)
         return (struct hk_bg_eot){0};
      ranges[range_count++] = (struct agx3_ioto_uniform_range){0, 4 * (1 + active_count), table};
   } else {
      if (loads) {
         if (!dev->rodata.bo || !dev->rodata.bo->va)
            goto unsupported;
         struct hk_native_texture_descriptor descriptors[2 * HK_MAX_RTS] = {0};
         for (unsigned rt = 0; rt < count; ++rt) {
            if (key->op[rt] == AGX_BG_LOAD)
               descriptors[2 * rt] = *hk_bg_load_texture_desc(
                  render->color_att[rt].iview, key->tib.layered,
                  (key->raw32_load_mask & BITFIELD_BIT(rt)) != 0);
         }
         uint64_t textures = hk_pool_upload(cmd, descriptors,
            2 * count * sizeof(descriptors[0]), 32);
         if (!textures)
            return (struct hk_bg_eot){0};
         const uint64_t pointers[] = {textures, dev->rodata.bo->va->addr};
         uint64_t table = hk_pool_upload(cmd, pointers, sizeof(pointers), 16);
         if (!table)
            return (struct hk_bg_eot){0};
         ranges[range_count++] = (struct agx3_ioto_uniform_range){0, 4, table};
         ranges[range_count++] = (struct agx3_ioto_uniform_range){4, 4, table + 8};
      }
      if (clears) {
         VkClearColorValue colors[HK_MAX_RTS] = {0};
         for (unsigned rt = 0; rt < count; ++rt) {
            if (key->op[rt] == AGX_BG_CLEAR &&
                info->pColorAttachments[rt].loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
               colors[rt] = (key->packed_clear_mask & BITFIELD_BIT(rt))
                  ? hk_pack_m5_clear_value(key->tib.logical_format[rt],
                                           &info->pColorAttachments[rt].clearValue.color)
                  : info->pColorAttachments[rt].clearValue.color;
            }
         }
         uint64_t table = hk_pool_upload(cmd, colors, 16 * count, 16);
         if (!table)
            return (struct hk_bg_eot){0};
         ranges[range_count++] = (struct agx3_ioto_uniform_range){clear_base, 8 * count, table};
      }
   }
   size_t capacity;
   if (!hk_m5_tile_program_bound(dev->dev.chip, ranges, range_count, &capacity))
      goto unsupported;
   struct hk_ioto_reservation reservation;
   if (!hk_cmd_reserve_ioto_program(cmd, capacity, "M5 MRT tile program", &reservation))
      return (struct hk_bg_eot){0};
   const struct agx3_g17p_graphics_program_desc desc = {
      .usc_clusters = dev->dev.params.num_clusters_total,
      .program_va = reservation.va,
      .shader_va = shader->ptr + shader->info.main_offset,
      .shader_binary_size = shader->info.binary_size,
      .scratch_size = shader->info.scratch_size,
      .nr_gprs = shader->info.nr_gprs,
      .compiler_d_valid = shader->info.agx3_staging_known,
      .compiler_d = (uint32_t)shader->info.agx3_staging_halfs * 2,
      .fragment = true,
      .imageblock = {key->tib.sample_size_B, key->tib.nr_samples, key->tib.tile_size},
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
   };
   struct agx3_g17p_graphics_program program;
   if (!hk_m5_tile_program(dev, shader, &desc, store, &program) ||
       program.length > capacity)
      goto unsupported;
   memcpy(reservation.map, program.bytes, program.length);
   hk_cmd_buffer_retain_bo(cmd, shader->bo);
   uint64_t published = hk_cmd_publish_ioto_program(cmd, &reservation, program.length);
   if (published && resolving)
      cmd->state.gfx.render.g17p_direct_color_resolve = true;
   return (struct hk_bg_eot){
      .usc = published,
      .primary_storage_B = desc.scratch_size,
      .staging_storage_B = desc.compiler_d,
      .rsrc_spec = store ? 0 : loads && key->tib.nr_samples > 1
         ? UINT64_C(0xffff800000000000) : UINT64_C(0xffff800000000040),
   };
unsupported:
   mesa_loge("M5 MRT BG/EOT exceeds supported tile-program profile");
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return (struct hk_bg_eot){0};
}

static struct hk_bg_eot
hk_build_m5_empty_bg_eot(struct hk_cmd_buffer *cmd,
                          struct agx_bg_eot_key *key, bool store,
                          struct hk_g17p_bg_eot_dev_cache *dc,
                          bool *in_device)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (in_device)
      *in_device = false;
   /* A colour tile whose final EOT stores nothing (every attachment
    * DONT_CARE/NONE) ends with the same image-operation-free program; only
    * its launch's imageblock is the colour allocation, as G17P's empty
    * (no-resource) tile program carries key->tib. */
   const bool color = hk_m5_has_color(&key->tib);
   /* The STOP program performs no image operation; a layered pass differs
    * only in its imageblock and in render-command layer state. */
   if (color ? !store || !hk_m5_color_imageblock_supported(&key->tib)
             : !hk_m5_empty_tile_layout_supported(&render->tilebuffer))
      goto unsupported;
   for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
      if (key->op[rt] != AGX_BG_EOT_NONE)
         goto unsupported;
   }
   /* This program has no image operations. Reuse the same STOP shader for
    * every sample count; its launch still carries the real tile allocation. */
   struct agx_bg_eot_key shader_key = *key;
   shader_key.tib.nr_samples = 1;
   shader_key.tib.sample_size_B = 0;
   shader_key.tib.tile_size = 32 * 32;
   shader_key.tib.layered = false;
   struct agx_bg_eot_shader *shader =
      hk_get_bg_eot_shader(cmd, &shader_key);
   if (!shader || shader->info.binary_size != 4 ||
       shader->info.nr_gprs != 2 || !shader->info.agx3_staging_known ||
       shader->info.agx3_staging_halfs || shader->info.scratch_size ||
       shader->info.has_preamble || shader->info.push_count ||
       shader->info.uses_txf)
      goto unsupported;

   size_t capacity;
   if (!hk_m5_tile_program_bound(dev->dev.chip, NULL, 0, &capacity))
      goto unsupported;
   if (dc && capacity > HK_G17P_BG_EOT_DEV_PROGRAM_MAX)
      dc = NULL;
   struct hk_ioto_reservation reservation;
   if (!hk_g17p_bg_eot_reserve(cmd, dc, capacity,
                               "M5 empty tile program", &reservation))
      return (struct hk_bg_eot){0};
   const struct agx3_g17p_graphics_program_desc desc = {
      .usc_clusters = dev->dev.params.num_clusters_total,
      .program_va = reservation.va,
      .shader_va = shader->ptr,
      .shader_binary_size = shader->info.binary_size,
      .nr_gprs = shader->info.nr_gprs,
      .compiler_d_valid = true,
      .fragment = true,
      .imageblock = {key->tib.sample_size_B, MAX2(key->tib.nr_samples, 1),
                     key->tib.tile_size},
   };
   struct agx3_g17p_graphics_program program;
   if (!hk_m5_tile_program(dev, shader, &desc, store, &program) ||
       program.length > capacity)
      goto unsupported;
   memcpy(reservation.map, program.bytes, program.length);
   if (!dc)
      hk_cmd_buffer_retain_bo(cmd, shader->bo);
   uint64_t published =
      hk_g17p_bg_eot_publish(cmd, dc, &reservation, program.length);
   if (published && in_device)
      *in_device = dc != NULL;
   return (struct hk_bg_eot){
      .usc = published,
      .rsrc_spec = store ? 0 : UINT64_C(0xffff800000000040),
   };

unsupported:
   mesa_loge("M5 empty BG/EOT exceeds native no-imageblock profile");
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return (struct hk_bg_eot){0};
}

static struct hk_bg_eot
hk_build_m5_bg_eot(struct hk_cmd_buffer *cmd, struct agx_bg_eot_key *key,
                   const VkRenderingInfo *info, bool store, bool partial_render,
                   struct hk_g17p_bg_eot_dev_cache *dc, bool *in_device)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (in_device)
      *in_device = false;
   if (!hk_m5_has_color(&key->tib))
      return hk_build_m5_empty_bg_eot(cmd, key, store, dc, in_device);
   if (store) {
      bool stores = false;
      for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt)
         stores |= key->op[rt] != AGX_BG_EOT_NONE;
      if (!stores)
         return hk_build_m5_empty_bg_eot(cmd, key, store, dc, in_device);
   }
   /* BG/EOT descriptor slots are dense, independently of fragment output
    * locations. Keep the render state in Vulkan order and compact only this
    * internal program's key and attachment selection. */
   struct agx_bg_eot_key compact_key = *key;
   uint8_t attachment_map[HK_MAX_RTS];
   const unsigned active_count = agx_tilebuffer_compact(
      &key->tib, &compact_key.tib, attachment_map);
   /* Wide multisample colors use the same typed tile program with or without
    * a final resolve. The narrow RT0 loader only covers eight-byte samples. */
   if (active_count > 1 ||
       (key->tib.nr_samples > 1 && key->tib.sample_size_B > 8) ||
       (active_count == 1 && render->color_att[attachment_map[0]].resolve_iview &&
        (agx_g17p_mrt_eot_selector(key->tib.logical_format[attachment_map[0]]) != 0x75 ||
         hk_agx3_format_needs_shader_resolve(
            key->tib.logical_format[attachment_map[0]]))))
      return hk_build_m5_mrt_bg_eot(cmd, key, info, store, partial_render);
   const unsigned logical = attachment_map[0];
   memset(compact_key.op, 0, sizeof(compact_key.op));
   compact_key.op[0] = key->op[logical];
   VkRenderingInfo compact_info = *info;
   compact_info.colorAttachmentCount = 1;
   compact_info.pColorAttachments = &info->pColorAttachments[logical];
   key = &compact_key;
   info = &compact_info;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_image_view *view = cmd->state.gfx.render.color_att[logical].iview;
   struct agx_bg_eot_shader *shader = NULL;
   const bool clear_dont_care = !store && key->op[0] == AGX_BG_EOT_NONE &&
      info->colorAttachmentCount == 1 &&
      info->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   enum agx_bg_eot_op op = clear_dont_care ? AGX_BG_CLEAR : key->op[0];
   const bool multisample =
      ((key->tib.nr_samples == 2 && key->tib.tile_size == 32 * 32) ||
       (key->tib.nr_samples == 4 && key->tib.tile_size == 32 * 16) ||
       (key->tib.nr_samples == 8 && key->tib.tile_size == 16 * 16));
   const bool single_sample = key->tib.nr_samples == 1 &&
                              key->tib.tile_size == 32 * 32;
   /* Four raw 32-bit color lanes use the native 16-byte tile stride. */
   const bool sample_stride = key->tib.sample_size_B == 8 ||
      (single_sample && key->tib.sample_size_B == 16);
   const VkRenderingAttachmentInfo *att = info->colorAttachmentCount == 1
      ? &info->pColorAttachments[0] : NULL;
   struct hk_image_view *resolve =
      cmd->state.gfx.render.color_att[logical].resolve_iview;
   const bool has_resolve = att && att->resolveMode != VK_RESOLVE_MODE_NONE;
   const bool final_resolve = store && !partial_render && has_resolve;
   const bool store_source = att && att->storeOp == VK_ATTACHMENT_STORE_OP_STORE;
   if (!view || info->colorAttachmentCount != 1 || !sample_stride ||
       (has_resolve &&
        (!multisample || att->resolveMode != VK_RESOLVE_MODE_AVERAGE_BIT ||
         agx_g17p_mrt_eot_selector(key->tib.logical_format[0]) != 0x75 || !resolve ||
         resolve->vk.image->samples != 1 || resolve->vk.format != view->vk.format ||
         !(key->tib.layered ? resolve->planes[0].layered_eot_pbe_valid
                            : resolve->planes[0].eot_pbe_valid))) ||
       (store ? op != AGX_EOT_STORE : op != AGX_BG_CLEAR && op != AGX_BG_LOAD) ||
       (!single_sample && !multisample) || agx_tilebuffer_spills(&key->tib) ||
       agx_tilebuffer_offset_B(&key->tib, 0))
      goto unsupported;
   for (unsigned rt = 1; rt < HK_MAX_RTS; ++rt) {
      if (key->op[rt] != AGX_BG_EOT_NONE)
         goto unsupported;
   }
   key->op[0] = op;
   /* Partial EOTs preserve samples for reload. A final EOT can resolve the
    * tile directly, retaining the source as well only when STORE asks for it. */
   if (multisample)
      key->multisample_store = store && (!final_resolve || store_source);
   key->m5_store_and_resolve = final_resolve && store_source;
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   key->packed_clear_mask =
      !store && op == AGX_BG_CLEAR && m5 && single_sample &&
      agx_m5_packed_clear_rt_ok(&key->tib, 0) ? 1u : 0u;
   key->packed_clear =
      !store && op == AGX_BG_CLEAR && !m5 &&
      agx_chip_native_or_m5(dev->dev.chip) &&
      agx_g17p_packed_clear_ok(&key->tib);
   key->raw32_load_mask =
      !store && op == AGX_BG_LOAD && m5 && single_sample &&
      view->planes[0].background_raw32 &&
      (agx_tilebuffer_offset_B(&key->tib, 0) & 3) == 0 ? 1u : 0u;
   if (op == AGX_BG_CLEAR)
      key->reserved_preamble = AGX3_G17P_RT0_CLEAR_PUSH_HALFS;
   shader = hk_get_bg_eot_shader(cmd, key);
   if (!shader || !shader->info.nr_gprs || !shader->info.agx3_staging_known ||
       shader->info.scratch_size || shader->info.has_preamble)
      goto unsupported;

   if (has_resolve)
      dc = NULL;
   struct agx3_ioto_uniform_range ranges[2];
   unsigned range_count = 1;
   if (store) {
      struct hk_image_view *target = final_resolve && !store_source
         ? resolve : view;
      if (view->vk.image->samples != key->tib.nr_samples ||
          !(key->tib.layered ? target->planes[0].layered_eot_pbe_valid
                            : target->planes[0].eot_pbe_valid))
         goto unsupported;
      const struct hk_native_pbe_descriptor *descriptor = key->tib.layered
         ? &target->planes[0].layered_eot : &target->planes[0].eot;
      struct hk_native_pbe_descriptor descriptors[2] = {*descriptor};
      if (key->m5_store_and_resolve)
         descriptors[1] = key->tib.layered ? resolve->planes[0].layered_eot
                                            : resolve->planes[0].eot;
      if (final_resolve && util_format_is_srgb(key->tib.logical_format[0]) &&
          !(render->color_att[logical].flags &
            VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR))
         ((uint8_t *)&descriptors[key->m5_store_and_resolve ? 1 : 0])[15] |= 0x20;
      const unsigned descriptor_count = key->m5_store_and_resolve ? 2 : 1;
      uint64_t pbe = hk_g17p_bg_eot_upload(cmd, dc, descriptors,
         descriptor_count * sizeof(*descriptor), 32);
      if (!pbe)
         return (struct hk_bg_eot){0};
      const uint64_t arguments[] = {
         pbe, 0, key->tib.layered ? 0 : pbe + sizeof(*descriptor),
      };
      uint64_t table = hk_g17p_bg_eot_upload(cmd, dc, arguments,
         (key->m5_store_and_resolve ? 3 : 2) * sizeof(uint64_t), 16);
      if (!table)
         return (struct hk_bg_eot){0};
      ranges[0] = (struct agx3_ioto_uniform_range){
         0, key->m5_store_and_resolve ? 12 : 6, table};
   } else if (op == AGX_BG_CLEAR) {
      if (shader->info.push_count != AGX3_G17P_RT0_CLEAR_PUSH_HALFS ||
          shader->info.uses_txf)
         goto unsupported;
      VkClearColorValue clear_value =
         clear_dont_care ? (VkClearColorValue){0}
                         : info->pColorAttachments[0].clearValue.color;
      if (!clear_dont_care) {
         if (key->packed_clear_mask & 1u)
            clear_value = hk_pack_m5_clear_value(key->tib.logical_format[0],
                                                 &clear_value);
         else if (key->packed_clear)
            clear_value = hk_pack_rgba8_clear_value(&clear_value);
      }
      uint64_t clear = hk_g17p_bg_eot_upload(cmd, dc, &clear_value,
                                             sizeof(clear_value), 16);
      if (!clear)
         return (struct hk_bg_eot){0};
      ranges[0] = (struct agx3_ioto_uniform_range){4, 8, clear};
   } else {
      if (shader->info.push_count || !shader->info.uses_txf ||
          !dev->rodata.bo || !dev->rodata.bo->va)
         goto unsupported;
      const struct hk_native_texture_descriptor *descriptor =
         hk_bg_load_texture_desc(view, key->tib.layered,
                                 (key->raw32_load_mask & 1u) != 0);
      uint64_t texture = hk_g17p_bg_eot_upload(cmd, dc, descriptor,
                                               sizeof(*descriptor), 32);
      if (!texture)
         return (struct hk_bg_eot){0};
      const uint64_t pointers[] = {texture, dev->rodata.bo->va->addr};
      uint64_t table = hk_g17p_bg_eot_upload(cmd, dc, pointers,
                                             sizeof(pointers), 8);
      if (!table)
         return (struct hk_bg_eot){0};
      ranges[0] = (struct agx3_ioto_uniform_range){0, 4, table};
      ranges[1] = (struct agx3_ioto_uniform_range){4, 4, table + 8};
      range_count = 2;
   }
   size_t capacity;
   if (!hk_m5_tile_program_bound(dev->dev.chip, ranges, range_count, &capacity))
      goto unsupported;
   if (dc && capacity > HK_G17P_BG_EOT_DEV_PROGRAM_MAX)
      dc = NULL;
   struct hk_ioto_reservation reservation;
   if (!hk_g17p_bg_eot_reserve(cmd, dc, capacity, "M5 tile program",
                               &reservation))
      return (struct hk_bg_eot){0};
   const struct agx3_g17p_graphics_program_desc desc = {
      .usc_clusters = dev->dev.params.num_clusters_total,
      .program_va = reservation.va,
      .shader_va = shader->ptr + shader->info.main_offset,
      .shader_binary_size = shader->info.binary_size,
      .scratch_size = shader->info.scratch_size,
      .nr_gprs = shader->info.nr_gprs,
      .compiler_d_valid = shader->info.agx3_staging_known,
      .compiler_d = (uint32_t)shader->info.agx3_staging_halfs * 2,
      .fragment = true,
      .imageblock = {key->tib.sample_size_B, key->tib.nr_samples, key->tib.tile_size},
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
   };
   struct agx3_g17p_graphics_program program;
   if (!hk_m5_tile_program(dev, shader, &desc, store, &program) ||
       program.length > capacity)
      goto unsupported;
   memcpy(reservation.map, program.bytes, program.length);
   if (!dc)
      hk_cmd_buffer_retain_bo(cmd, shader->bo);
   uint64_t published =
      hk_g17p_bg_eot_publish(cmd, dc, &reservation, program.length);
   if (published && final_resolve)
      cmd->state.gfx.render.g17p_direct_color_resolve = true;
   if (published && in_device)
      *in_device = dc != NULL;
   return (struct hk_bg_eot){
      .usc = published,
      .primary_storage_B = desc.scratch_size,
      .staging_storage_B = desc.compiler_d,
      .rsrc_spec = store ? 0 : multisample && op == AGX_BG_LOAD
         ? UINT64_C(0xffff800000000000) : UINT64_C(0xffff800000000040),
   };
unsupported:
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return (struct hk_bg_eot){0};
}

static struct hk_bg_eot
hk_build_agx2_bg_eot(struct hk_cmd_buffer *cmd, struct agx_bg_eot_key *key,
                     const VkRenderingInfo *info,
                     bool needs_textures_for_spilled_rts,
                     struct hk_g17p_bg_eot_dev_cache *dc, bool *in_device)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (in_device)
      *in_device = false;

   if (needs_textures_for_spilled_rts)
      dc = NULL;

   const unsigned descriptor_generation =
      agx_chip_descriptor_generation(dev->dev.chip);
   if (!hk_native_pbe_hardware_supported(descriptor_generation)) {
      if (needs_textures_for_spilled_rts) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return (struct hk_bg_eot){0};
      }

      for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
         if (key->op[rt] == AGX_EOT_STORE) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return (struct hk_bg_eot){0};
         }
      }
   }

   /* Begin building the pipeline */
   size_t usc_size = agx_usc_size(3 + HK_MAX_RTS);
   assert(!dc || usc_size <= HK_G17P_BG_EOT_DEV_PROGRAM_MAX);
   struct agx_ptr t =
      dc ? hk_g17p_bg_eot_arena_take(&dc->program, (uint32_t)usc_size, 64)
         : hk_pool_usc_alloc(cmd, usc_size, 64);
   if (!t.cpu)
      return (struct hk_bg_eot){.usc = t.gpu};

   struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);

   bool uses_txf = false;
   unsigned uniforms = 0;
   unsigned nr_tex = 0;

   for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
      const VkRenderingAttachmentInfo *att_info = &info->pColorAttachments[rt];
      struct hk_image_view *iview = render->color_att[rt].iview;

      if (key->op[rt] == AGX_BG_LOAD) {
         uses_txf = true;

         const struct hk_native_texture_descriptor *desc =
            key->tib.layered ? &iview->planes[0].layered_background
                             : &iview->planes[0].background;

         agx_usc_pack(&b, TEXTURE, cfg) {
            /* Shifted to match eMRT indexing, could be optimized */
            cfg.start = rt * 2;
            cfg.count = 1;
            cfg.buffer = hk_g17p_bg_eot_upload(
               cmd, dc, desc,
               hk_texture_descriptor_size(descriptor_generation), 8);
         }

         nr_tex = (rt * 2) + 1;
      } else if (key->op[rt] == AGX_BG_CLEAR) {
         static_assert(sizeof(att_info->clearValue.color) == 16, "fixed ABI");
         uint64_t colour = hk_g17p_bg_eot_upload(
            cmd, dc, &att_info->clearValue.color, 16, 16);

         agx_usc_uniform(&b, 4 + (8 * rt), 8, colour);
         uniforms = MAX2(uniforms, 4 + (8 * rt) + 8);
      } else if (key->op[rt] == AGX_EOT_STORE) {
         if (key->resolve_mask & BITFIELD_BIT(rt))
            iview = render->color_att[rt].resolve_iview;
         const bool valid = key->tib.layered
                               ? iview->planes[0].layered_eot_pbe_valid
                               : iview->planes[0].eot_pbe_valid;
         if (!valid) {
            mesa_loge("render target %u needs an unproven native PBE axis",
                      rt);
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FORMAT_NOT_SUPPORTED);
            return (struct hk_bg_eot){0};
         }

         const struct hk_native_pbe_descriptor *desc =
            key->tib.layered ? &iview->planes[0].layered_eot
                             : &iview->planes[0].eot;

         agx_usc_pack(&b, TEXTURE, cfg) {
            cfg.start = rt;
            cfg.count = 1;
            cfg.buffer = hk_g17p_bg_eot_upload(
               cmd, dc, desc, hk_pbe_descriptor_size(descriptor_generation), 8);
         }

         nr_tex = rt + 1;
      }
   }

   if (needs_textures_for_spilled_rts) {
      hk_usc_upload_spilled_rt_descs(&b, cmd);
      uniforms = MAX2(uniforms, 4);
   }

   if (uses_txf) {
      agx_usc_push_packed(&b, SAMPLER, dev->dev.txf_sampler);
   }

   /* For attachmentless rendering, we don't know the sample count until
    * draw-time. But we have trivial bg/eot programs in that case too.
    */
   if (key->tib.nr_samples >= 1) {
      agx_usc_push_packed(&b, SHARED, &key->tib.usc);
   } else {
      assert(key->tib.sample_size_B == 0);
      agx_usc_shared_none(&b);

      key->tib.nr_samples = 1;
   }

   /* Get the shader */
   key->reserved_preamble = uniforms;
   /* XXX: locking? */
   struct agx_bg_eot_shader *shader = hk_get_bg_eot_shader(cmd, key);
   if (!shader) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return (struct hk_bg_eot){0};
   }

   agx_usc_pack(&b, SHADER, cfg) {
      cfg.code = agx_usc_addr(&dev->dev, shader->ptr);
      cfg.unk_2 = 0;
   }

   agx_usc_pack(&b, REGISTERS, cfg)
      cfg.register_count = shader->info.nr_gprs;

   if (shader->info.has_preamble) {
      agx_usc_pack(&b, PRESHADER, cfg) {
         cfg.code =
            agx_usc_addr(&dev->dev, shader->ptr + shader->info.preamble_offset);
      }
   } else {
      agx_usc_pack(&b, NO_PRESHADER, cfg)
         ;
   }

   struct hk_bg_eot ret = {.usc = t.gpu};

   agx_pack(&ret.counts, COUNTS, cfg) {
      cfg.uniform_register_count = shader->info.push_count;
      cfg.preshader_register_count = shader->info.nr_preamble_gprs;
      cfg.texture_state_register_count = nr_tex;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(uses_txf ? 1 : 0, false);
   }

   if (dc && in_device)
      *in_device = true;

   return ret;
}

/* anatomy_ops: NULL, or HK_MAX_RTS bytes receiving the frame anatomy
 * profiler's per-RT summary of the key this program is built from. */
static struct hk_bg_eot
hk_build_bg_eot_program(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                        bool store, bool partial_render,
                        bool incomplete_render_area,
                        struct hk_g17p_bg_eot_cache_entry *cache,
                        uint8_t *anatomy_ops)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const unsigned variant = (store ? 2 : 0) | (partial_render ? 1 : 0);

   if (likely(!anatomy_ops) && cache &&
       (cache->valid_variants & BITFIELD_BIT(variant))) {
      assert(hk_bg_eot_cache_supported(dev->dev.chip));
      render->g17p_direct_color_resolve |=
         (cache->direct_color_resolve_variants & BITFIELD_BIT(variant)) != 0;
      return cache->program[variant];
   }

   /* Construct the key */
   /* Zero the padding too: the G17P device cache compares keys bytewise. */
   struct agx_bg_eot_key key;
   memset(&key, 0, sizeof(key));
   key.tib = render->tilebuffer;
   static_assert(AGX_BG_EOT_NONE == 0, "default initializer");

   key.tib.layered = (render->cr.layers > 1);

   /* Every background program that reloads a multisample tile reloads it from
    * the multisample surface, per sample. That is the only surface that
    * carries the samples, and the samples are exactly what a reload exists to
    * restore: a resolve has averaged them away and cannot be un-averaged.
    * This holds for loadOp = LOAD, for an incomplete render area, and for the
    * mid-frame reload of a partial render alike, so single_sample_reload is
    * never the right answer here and is left false.
    *
    * Gallium does set it (agx_state.c), and it swaps in the resolve target's
    * surface to match. Honeykrisp once set the flag without swapping the
    * descriptor, which asked a single-sample texture fetch for the
    * multisample attachment -- a surface a direct resolve never writes. A
    * fresh allocation reads as zero, so every sample a partial render carried
    * across a stream boundary came back zero and the tile's whole history,
    * clear included, was lost.
    */
   key.single_sample_reload = false;
   if (store && !partial_render)
      key.resolve_mask = render->agx2_resolve_mask;

   bool needs_textures_for_spilled_rts =
      agx_tilebuffer_spills(&render->tilebuffer) && !partial_render && !store;

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att_info = &info->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE)
         continue;

      /* Partial render programs exist only to store/load the tilebuffer to
       * main memory. When render targets are already spilled to main memory,
       * there's nothing to do.
       */
      if (key.tib.spilled[i] &&
          (partial_render || store || agx_chip_agx3_path(dev->dev.chip)))
         continue;

      if (store) {
         bool should_store = is_attachment_stored(att_info);

         /* Partial renders always need to flush to memory. */
         should_store |= partial_render;

         if (should_store)
            key.op[i] = AGX_EOT_STORE;
      } else {
         bool load = att_info->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
         bool clear = att_info->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;

         /* The background program used for partial renders must always load
          * whatever was stored in the mid-frame end-of-tile program.
          */
         load |= partial_render;

         /* With an incomplete render area, we're forced to load back tiles and
          * then use the 3D pipe for the clear.
          */
         load |= incomplete_render_area;

         /* Don't read back spilled render targets, they're already in memory */
         load &= !key.tib.spilled[i];

         /* This is a very frustrating corner case. From the spec:
          *
          *     VK_ATTACHMENT_STORE_OP_NONE specifies the contents within the
          *     render area are not accessed by the store operation as long as
          *     no values are written to the attachment during the render pass.
          *
          * With VK_ATTACHMENT_STORE_OP_NONE, we suppress stores on the main
          * end-of-tile program. Unfortunately, that's not enough: we also need
          * to preserve the contents throughout partial renders. The easiest way
          * to do that is forcing a load in the background program, so that
          * partial stores for unused attachments will be no-op'd by writing
          * existing contents.
          *
          * Optimizing this would require nontrivial tracking. Fortunately,
          * this is all Android gunk and we don't have to care too much for
          * dekstop games. So do the simple thing.
          */
         bool no_store = (att_info->storeOp == VK_ATTACHMENT_STORE_OP_NONE);
         bool no_store_wa = no_store && !load && !clear;
         if (no_store_wa) {
            perf_debug(cmd, "STORE_OP_NONE workaround");
         }

         load |= no_store_wa;

         /* Don't apply clears for spilled render targets when we clear the
          * render area explicitly after.
          */
         if (key.tib.spilled[i] && incomplete_render_area)
            continue;

         if (load)
            key.op[i] = AGX_BG_LOAD;
         else if (clear)
            key.op[i] = AGX_BG_CLEAR;
      }
   }

   if (store) {
      for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt)
         key.tib.logical_format[rt] =
            hk_eot_key_format(&dev->dev, key.tib.logical_format[rt]);
   }

   if (unlikely(anatomy_ops)) {
      /* Profiler only. The key ops below are what every chip path builds
       * from; the M5 single-RT path additionally treats a DONT_CARE load
       * with no op as a clear, visible in the log as hw '-' with API 'D'. */
      for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
         const VkRenderingAttachmentInfo *att =
            i < info->colorAttachmentCount ? &info->pColorAttachments[i] : NULL;
         const bool present = att && att->imageView != VK_NULL_HANDLE;
         anatomy_ops[i] = hk_frame_anatomy_encode_op(
            present, key.op[i], present ? att->loadOp : 0,
            present ? att->storeOp : 0);
      }
   }

   if (hk_bg_eot_cache_supported(dev->dev.chip)) {
      const bool m5 = agx_chip_g17_m5(dev->dev.chip);
      const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                        AGX_CS_GENERATION_AGX2;
      const uint32_t prog_align = agx2 ? 64 : AGX_IOTO_PROGRAM_ALIGNMENT;
      if (cache && (cache->valid_variants & BITFIELD_BIT(variant))) {
         render->g17p_direct_color_resolve |=
            (cache->direct_color_resolve_variants &
             BITFIELD_BIT(variant)) != 0;
         return cache->program[variant];
      }

      /* frg-codegen v4: build this variant into the device-lifetime entry
       * hk_g17p_bg_eot_cache_get() attached, so every later recording of the
       * same pass reuses it (BG/EOT device cache). */
      struct hk_g17p_bg_eot_dev_cache *dc = dev->g17p_bg_eot_dev_cache;
      struct hk_g17p_bg_eot_dev_entry *de = cache ? cache->dev_entry : NULL;
      struct hk_bg_eot program = {0};
      bool built = false;
      if (dc && de) {
         simple_mtx_lock(&dc->lock);
         const uint8_t state = de->variant_state;
         if (state & BITFIELD_BIT(variant)) {
            program = de->program[variant];
            render->g17p_direct_color_resolve |=
               (state & BITFIELD_BIT(4 + variant)) != 0;
            built = true;
         } else if (hk_g17p_bg_eot_arena_room(
                       dev, dc, &dc->program, true,
                       HK_G17P_BG_EOT_DEV_PROGRAM_MAX, prog_align) &&
                    hk_g17p_bg_eot_arena_room(
                       dev, dc, &dc->data, false,
                       HK_G17P_BG_EOT_DEV_DATA_MAX, 32)) {
            const uint32_t saved_prog_cursor = dc->program.cursor;
            const uint32_t saved_data_cursor = dc->data.cursor;
            const bool prev_direct_resolve = render->g17p_direct_color_resolve;
            render->g17p_direct_color_resolve = false;
            bool in_device = false;
            program = agx2
               ? hk_build_agx2_bg_eot(cmd, &key, info,
                                      needs_textures_for_spilled_rts, dc,
                                      &in_device)
               : m5
               ? hk_build_m5_bg_eot(cmd, &key, info, store, partial_render,
                                    dc, &in_device)
               : hk_build_g17p_bg_eot(cmd, &key, info, store, partial_render,
                                      incomplete_render_area, dc, &in_device);
            const bool built_direct_resolve = render->g17p_direct_color_resolve;
            render->g17p_direct_color_resolve =
               prev_direct_resolve || built_direct_resolve;
            built = true;
            if (program.usc && in_device &&
                !vk_command_buffer_has_error(&cmd->vk)) {
               de->program[variant] = program;
               uint8_t next_state = state | BITFIELD_BIT(variant);
               if (store && !partial_render && built_direct_resolve)
                  next_state |= BITFIELD_BIT(4 + variant);
               __atomic_store_n(&de->variant_state, next_state,
                                __ATOMIC_RELEASE);
            } else if (!program.usc) {
               /* Give the room of a failed build back. A program built outside
                * the device memory may still read arguments uploaded to it. */
               dc->program.cursor = saved_prog_cursor;
               dc->data.cursor = saved_data_cursor;
            }
         } else {
            dc->full = true;
         }
         simple_mtx_unlock(&dc->lock);
      }
      if (!built)
         program = agx2
            ? hk_build_agx2_bg_eot(cmd, &key, info,
                                   needs_textures_for_spilled_rts, NULL, NULL)
            : m5
            ? hk_build_m5_bg_eot(cmd, &key, info, store, partial_render,
                                 NULL, NULL)
            : hk_build_g17p_bg_eot(cmd, &key, info, store, partial_render,
                                   incomplete_render_area, NULL, NULL);
      if (cache && program.usc && !vk_command_buffer_has_error(&cmd->vk)) {
         cache->program[variant] = program;
         cache->valid_variants |= BITFIELD_BIT(variant);
         if (store && !partial_render && render->g17p_direct_color_resolve)
            cache->direct_color_resolve_variants |= BITFIELD_BIT(variant);
      }
      return program;
   }
   if (agx_chip_hal300_path(dev->dev.chip))
      return hk_build_m5_bg_eot(cmd, &key, info, store, partial_render,
                                NULL, NULL);

   return hk_build_agx2_bg_eot(cmd, &key, info, needs_textures_for_spilled_rts,
                               NULL, NULL);
}

static struct hk_bg_eot
hk_build_bg_eot(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                bool store, bool partial_render, bool incomplete_render_area,
                struct hk_g17p_bg_eot_cache_entry *cache)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (likely(!dev->frame_anatomy)) {
      return hk_build_bg_eot_program(cmd, info, store, partial_render,
                                     incomplete_render_area, cache, NULL);
   }

   /* Frame anatomy profiler: carry the per-RT op summary with the program,
    * so a stream reports the main or partial variant it actually uses. */
   uint8_t ops[HK_MAX_RTS] = {0};
   struct hk_bg_eot program = hk_build_bg_eot_program(
      cmd, info, store, partial_render, incomplete_render_area, cache, ops);
   memcpy(program.anatomy_ops, ops, sizeof(ops));
   return program;
}

static void
hk_merge_render_iview(struct hk_rendering_state *render,
                      struct hk_image_view *iview, bool zls)
{
   if (iview) {
      unsigned samples = iview->vk.image->samples;
      /* TODO: is this right for ycbcr? */
      unsigned level = iview->vk.base_mip_level;
      unsigned width = u_minify(iview->vk.image->extent.width, level);
      unsigned height = u_minify(iview->vk.image->extent.height, level);

      assert(render->tilebuffer.nr_samples == 0 ||
             render->tilebuffer.nr_samples == samples);
      render->tilebuffer.nr_samples = samples;

      /* TODO: Is this merging logic sound? Not sure how this is supposed to
       * work conceptually.
       */
      render->cr.width = MAX2(render->cr.width, width);
      render->cr.height = MAX2(render->cr.height, height);

      if (zls) {
         render->cr.zls_width = width;
         render->cr.zls_height = height;
      }
   }
}

static inline void
hk_note_render_footprint(struct hk_cmd_buffer *cmd,
                         const struct hk_image_view *view, VkRect2D area,
                         uint32_t layers, bool preserve_layers,
                         bool preserve_load)
{
   if (!view)
      return;

   const struct vk_image *image = view->vk.image;
   const uint32_t level = view->vk.base_mip_level;
   const uint32_t first_layer = view->vk.base_array_layer;
   hk_sync_pass_footprint(cmd, image, level, first_layer, first_layer + layers,
                          u_minify(image->extent.width, level),
                          u_minify(image->extent.height, level), area,
                          preserve_layers, preserve_load);
}

static void
hk_pack_zls_control(struct agx_zls_control_packed *packed,
                    struct ail_layout *z_layout, struct ail_layout *s_layout,
                    const VkRenderingAttachmentInfo *z,
                    const VkRenderingAttachmentInfo *s,
                    bool incomplete_render_area, bool partial_render)
{
   struct agx_zls zls = {0};

   if (z) {
      /* XXX: Dropping Z stores is wrong if the render pass gets split into
       * multiple control streams (can that ever happen?) We need more ZLS
       * variants. Force || true for now.
       */
      zls.z_store = z->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    z->resolveMode != VK_RESOLVE_MODE_NONE || partial_render ||
                    true;

      zls.z_load = z->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || partial_render ||
                   incomplete_render_area;
   }

   if (s) {
      /* TODO:
       * Fail
       * dEQP-VK.renderpass.dedicated_allocation.formats.d32_sfloat_s8_uint.input.dont_care.store.self_dep_clear_draw_use_input_aspect
       * without the force
       * .. maybe a VkRenderPass emulation bug.
       */
      zls.s_store = s->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    s->resolveMode != VK_RESOLVE_MODE_NONE || partial_render ||
                    true;

      zls.s_load = s->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || partial_render ||
                   incomplete_render_area;
   }

   agx_pack_zls_control(packed, z_layout, s_layout, &zls);
}

/* Precise depth store (AGX3).
 *
 * hk_pack_zls_control() forces the depth store on ("|| true") because a pass
 * split across several of Honeykrisp's own control streams needs every stream
 * but the last to store depth for the next one to reload. That costs one
 * full depth write per tile even for storeOp DONT_CARE: up to 4 B/px of
 * DRAM writes per pass for D32 (less where G17P compresses the depth plane,
 * hk_g17p_compression.h). Only the stream that ends the pass may drop it:
 * the first stream keeps the forced word, middle streams keep the partial
 * word, and EndRendering installs one of these two:
 *
 *  - only: the pass has a single stream: loads per loadOp, depth stores per
 *    storeOp/resolve;
 *  - last: a later stream: loads forced (the earlier stream stored), depth
 *    stores per storeOp/resolve.
 *
 * Suspending passes keep the forced store (a later command buffer reloads).
 * Firmware partial renders (TVB overflow) are unaffected: the G17 kernel
 * derives their ZLS word with both load and store forced
 * (g17_uapi.rs partial_depth_flags). Stencil follows the same rule. The
 * CTS failure in hk_pack_zls_control()'s TODO
 * (renderpass ... d32_sfloat_s8_uint.input.dont_care.store.
 * self_dep_clear_draw_use_input_aspect) is the store of a stream that does
 * not end its pass: its self-dependency splits the pass, and the next stream
 * reads stencil from memory as an input attachment. That stream keeps the
 * forced word; only the stream that ends the pass gets this one.
 *
 * Untouched depth/stencil elision (AGX3).
 *
 * Minecraft opens every full-screen pass with loadOp LOAD / storeOp STORE on
 * its D32 attachment, including passes whose pipelines neither test nor
 * write depth (GUI). Such a pass leaves the attachment's contents exactly as
 * they were, so loading and storing them (up to 2 x 14.9 MB at 2408x1506;
 * less when agx3 compresses the D32 image) is pure traffic. When the pass
 * ends with nothing
 * having touched depth/stencil, drop the attachment from every control
 * stream of the pass: no ZLS load/store, and no depth base for the kernel,
 * whose partial-render word forces Z/S load+store whenever a base is present
 * (g17_uapi.rs partial_depth_flags), which would otherwise store tile depth
 * that was never loaded. Not eligible: CLEAR load ops (the clear itself
 * changes the attachment), resolves, suspended/resumed passes and passes
 * recorded in secondaries. Depth/stencil input-attachment reads inside the
 * pass cannot see the dropped tile contents, but G17P does not expose
 * dynamicRenderingLocalReadDepthStencilAttachments, and a separate subpass
 * reads the (unchanged) image from memory. */

static bool
hk_g17p_zls_attachment_elidable(const VkRenderingAttachmentInfo *att)
{
   return !att || !att->imageView ||
          (att->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
           att->resolveMode == VK_RESOLVE_MODE_NONE);
}

/* A NONE/NONE attachment that no draw touches must retain its memory
 * contents. In particular, a full-area pass must not run the forced ZLS
 * store with an uninitialized tile. Drop such an attachment after recording
 * the pass, including all of its split streams and firmware partial renders.
 * Secondary queues are replayed into the primary by hk_CmdExecuteCommands(),
 * so the same draw/clear tracking observes their depth/stencil use. */
static bool
hk_g17p_zls_attachment_none(const VkRenderingAttachmentInfo *att)
{
   return !att || !att->imageView ||
          (att->loadOp == VK_ATTACHMENT_LOAD_OP_NONE &&
           att->storeOp == VK_ATTACHMENT_STORE_OP_NONE &&
           att->resolveMode == VK_RESOLVE_MODE_NONE);
}

static bool
hk_stencil_face_writes(const struct vk_stencil_test_face_state *face)
{
   return face->write_mask &&
          (face->op.fail != VK_STENCIL_OP_KEEP ||
           face->op.pass != VK_STENCIL_OP_KEEP ||
           face->op.depth_fail != VK_STENCIL_OP_KEEP);
}

static inline void
hk_g17p_note_depth_use(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (likely(!render->g17p_zls_elide_mask))
      return;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   if (dyn->ds.depth.test_enable || dyn->ds.depth.write_enable ||
       dyn->ds.depth.bounds_test.enable)
      render->g17p_zls_touched |= VK_IMAGE_ASPECT_DEPTH_BIT;
   if (dyn->ds.stencil.test_enable)
      render->g17p_zls_touched |= VK_IMAGE_ASPECT_STENCIL_BIT;

   /* Depth is written only with the depth test enabled (Vulkan 1.4, "Depth
    * Test"), stencil only with the stencil test enabled, a nonzero write
    * mask and an operation other than KEEP for a face ("Stencil Test"). */
   if (dyn->ds.depth.test_enable && dyn->ds.depth.write_enable)
      render->g17p_zls_written |= VK_IMAGE_ASPECT_DEPTH_BIT;
   if (dyn->ds.stencil.test_enable &&
       (hk_stencil_face_writes(&dyn->ds.stencil.front) ||
        hk_stencil_face_writes(&dyn->ds.stencil.back)))
      render->g17p_zls_written |= VK_IMAGE_ASPECT_STENCIL_BIT;
}

void
hk_g17p_note_depth_clear(struct hk_cmd_buffer *cmd, VkImageAspectFlags aspects)
{
   cmd->state.gfx.render.g17p_zls_touched |= aspects;
   cmd->state.gfx.render.g17p_zls_written |= aspects;
}

/* Drop each untouched plane independently. Using stencil must not let an
 * intermediate stream store uninitialized depth from a NONE/NONE attachment,
 * and using depth must not do the same to an untouched stencil attachment.
 */
static void
hk_g17p_zls_elide(struct hk_cmd_buffer *cmd, VkImageAspectFlags aspects)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (!aspects || !render->zls_first_cs)
      return;
   bool found = false;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs == render->zls_first_cs)
         found = true;
      if (!found || cs->type != HK_CS_VDM)
         continue;
      agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, control);
      /* An absent attachment must also have zero layer strides. */
      if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         memset(&cs->cr.depth, 0, sizeof(cs->cr.depth));
         control.z_load = control.z_store = false;
         control.z_load_compress = control.z_store_compress = false;
         control.z_load_tiling = control.z_store_tiling = 0;
         control.z_format = 0;
         control.z_resolve = false;
      }
      if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
         memset(&cs->cr.stencil, 0, sizeof(cs->cr.stencil));
         control.s_load = control.s_store = false;
         control.s_load_compress = control.s_store_compress = false;
         control.s_load_tiling = control.s_store_tiling = 0;
         control.s_resolve = false;
      }
      agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg = control;
      }
   }
}

/* An elidable aspect that the pass tested but no draw or clear could have
 * changed holds, at the end of the pass, exactly what the pass loaded or what
 * memory already held: drop its store from every stream. Earlier streams of
 * a split pass then reload from memory that still holds the same values, and
 * a firmware partial render, which forces load and store, writes back the
 * unchanged tile. */
static void
hk_g17p_zls_elide_store(struct hk_cmd_buffer *cmd, VkImageAspectFlags aspects)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (!aspects || !render->zls_first_cs)
      return;
   bool found = false;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs == render->zls_first_cs)
         found = true;
      if (!found || cs->type != HK_CS_VDM)
         continue;
      agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, control);
      if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
         control.z_store = false;
      if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
         control.s_store = false;
      agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg = control;
      }
      cs->render_pack_zls_elided_store |= (uint8_t)aspects;
   }
}

/* G17P and M5: a colour attachment that a single-stream pass loads and stores,
 * but that no draw or clear wrote and no fragment shader read, keeps its
 * memory contents as they are. Its end-of-tile stores, partial-render ones
 * included, are dropped, and the main background program clears its tile
 * instead of loading it: the end-of-tile program then carries no operation for
 * it, as for storeOp DONT_CARE, and the background program a load-op clear, as
 * for loadOp CLEAR. The partial-render background program still reloads it,
 * from the memory no store touched. The rebuild is exact only for attachments
 * without clear or flags, so other passes keep their programs. On M5 that also
 * excludes resolves; a G17P pass without a direct resolve resolves after the
 * pass, from the memory this store would have left unchanged. A continuation
 * of the pass restores the full programs (hk_m5_pass_merge_begin()).
 *
 * A G17P pass with a direct resolve carries that resolve in its end-of-tile
 * programs, which this rebuild would lose, so such a pass keeps them and its
 * stores. Only the main background program of a covered attachment changes
 * (hk_g17p_note_first_draw()): the first draw overwrites every sample before
 * the resolve reads it, so the tile load is dropped. A zink multisample pass
 * that resolves into its blit target and keeps the samples (LOAD/STORE, as GL
 * requires) otherwise reloads the whole multisample tile every frame. */
static void
hk_g17p_elide_untouched_color(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   const bool direct_resolve = !m5 && render->g17p_direct_color_resolve;
   /* The rebuilt programs may drop every colour store; M5 has an empty
    * end-of-tile program only for single-layer, non-spilling colour tiles
    * (hk_build_m5_empty_bg_eot()), multisampled ones included. */
   if (!agx_chip_native_or_m5(dev->dev.chip) ||
       cs != render->zls_first_cs || cmd->in_meta || render->color_read ||
       render->view_mask || render->layer_count > 1 ||
       (m5 ? !hk_m5_color_imageblock_supported(&render->tilebuffer)
           : agx_tilebuffer_spills(&render->tilebuffer)) ||
       (render->flags & (VK_RENDERING_SUSPENDING_BIT |
                         VK_RENDERING_RESUMING_BIT)))
      return;

   const bool incomplete_render_area =
      render->area.offset.x > 0 || render->area.offset.y > 0 ||
      render->area.extent.width < render->cr.width ||
      render->area.extent.height < render->cr.height;
   /* A direct resolve writes whole tiles; outside a partial render area its
    * background program merges the destination (preserve_resolve_outside),
    * which is built from the attachment's own load. */
   if (direct_resolve && incomplete_render_area)
      return;

   VkRenderingAttachmentInfo atts[HK_MAX_RTS], bg_atts[HK_MAX_RTS];
   uint8_t elide = 0, covered = 0;
   for (uint32_t i = 0; i < render->color_att_count; ++i) {
      const struct hk_attachment *att = &render->color_att[i];
      if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR || att->flags ||
          (m5 && att->resolve_mode != VK_RESOLVE_MODE_NONE))
         return;

      atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(att->iview),
         .imageLayout = att->layout,
         /* A resolve after the pass needs the source stored. */
         .resolveMode = att->resolve_mode,
         .resolveImageView = hk_image_view_to_handle(att->resolve_iview),
         .loadOp = att->load_op,
         .storeOp = att->store_op,
      };
      bg_atts[i] = atts[i];
      /* Dropping a store would also drop a direct resolve in the same
       * end-of-tile program. */
      if (!direct_resolve && att->iview &&
          att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
          att->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
          !(render->color_written & BITFIELD_BIT(i))) {
         atts[i].imageView = VK_NULL_HANDLE;
         bg_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         elide |= BITFIELD_BIT(i);
      } else if (att->iview && att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
                 (render->color_covered & BITFIELD_BIT(i))) {
         /* The first draw overwrites every sample before anything reads
          * it (hk_g17p_note_first_draw()): start the tile cleared instead of
          * loading it. The stores, and the partial render's reload of what
          * an earlier tile pass stored, are unchanged. */
         bg_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         covered |= BITFIELD_BIT(i);
      }
   }
   if (!elide && !covered)
      return;

   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = atts,
   };
   VkRenderingInfo bg_info = info;
   bg_info.pColorAttachments = bg_atts;
   const struct hk_bg_eot bg_main = hk_build_bg_eot(
      cmd, &bg_info, false, false, incomplete_render_area, NULL);
   if (direct_resolve || !elide) {
      /* Covered attachments only: the end-of-tile programs and partial-render
       * reload stay as they are. */
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      cs->cr.bg.main = bg_main;
      cs->anatomy_covered = covered;
      perf_debug(cmd, "Dropped loads of covered attachments 0x%x", covered);
      return;
   }
   const struct hk_bg_eot eot_main =
      hk_build_bg_eot(cmd, &info, true, false, incomplete_render_area, NULL);
   const struct hk_bg_eot eot_partial =
      hk_build_bg_eot(cmd, &info, true, true, incomplete_render_area, NULL);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;
   assert(!(render->resumed_in_cb && !m5 && render->g17p_direct_color_resolve));

   cs->render_pack_full_bg_main = cs->cr.bg.main;
   cs->render_pack_full_eot_main = cs->cr.eot.main;
   cs->render_pack_full_eot_partial = cs->cr.eot.partial;
   cs->render_pack_has_full_programs = true;

   cs->cr.bg.main = bg_main;
   cs->cr.eot.main = eot_main;
   cs->cr.eot.partial = eot_partial;
   cs->anatomy_covered = covered;
   cs->render_pack_elided = elide;
   perf_debug(cmd, "Dropped untouched colour attachments 0x%x, loads of "
              "covered attachments 0x%x", elide, covered);
}

/* G17P: a pass whose first draw is a direct, non-indexed, single-instance draw
 * of vertices 0..2, by a vertex shader that places them on a triangle covering
 * the clip-space square (hk_vs_covers_clip_square()), under a viewport and
 * scissor that cover the render area, writes every sample of each colour
 * attachment its fragment shader writes opaquely before anything can read it:
 * no test can reject a fragment, the fragment shader cannot kill one, and the
 * attachment's whole write mask is enabled without blending or logic ops.
 * D3D translation layers load every render target they were not told to clear
 * or discard, so their full-screen post-processing passes otherwise read each
 * target only to overwrite it. hk_g17p_elide_untouched_color() turns the
 * load of those attachments into a clear. */
static void
hk_g17p_note_first_draw(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct agx_draw draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_rendering_state *render = &gfx->render;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   render->first_draw_seen = true;
   render->color_covered = 0;
   if (!agx_chip_native_or_m5(dev->dev.chip) ||
       cmd->in_meta ||
       cs != render->zls_first_cs || cs->stats.cmds || cs->m5_continued_pass ||
       hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                       cmd->conditional_meta) ||
       agx_is_indirect(draw.b) || draw.indexed || draw.b.count[0] != 3 ||
       draw.b.count[1] != 1 || draw.start || draw.start_instance ||
       render->view_mask || render->layer_count > 1 ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] || gfx->shaders[MESA_SHADER_MESH])
      return;

   const struct hk_shader *vs = hk_bound_hw_vs(gfx);
   const struct hk_shader *fs = hk_bound_fs(cmd);
   if (!vs || !vs->info.vs.covers_clip_square || !fs ||
       fs->info.fs.may_kill || fs->b.info.reads_tib)
      return;

   const unsigned samples = MAX2(dyn->ms.rasterization_samples, 1);
   const VkPrimitiveTopology topology = dyn->ia.primitive_topology;
   if ((topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST &&
        topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP &&
        topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) ||
       dyn->rs.rasterizer_discard_enable ||
       dyn->rs.cull_mode != VK_CULL_MODE_NONE ||
       dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL ||
       dyn->ms.alpha_to_coverage_enable || dyn->cb.logic_op_enable ||
       (dyn->ms.sample_mask & BITFIELD_MASK(samples)) != BITFIELD_MASK(samples))
      return;

   if ((render->depth_att.iview &&
        ((dyn->ds.depth.test_enable &&
          dyn->ds.depth.compare_op != VK_COMPARE_OP_ALWAYS) ||
         dyn->ds.depth.bounds_test.enable)) ||
       (render->stencil_att.iview && dyn->ds.stencil.test_enable))
      return;

   const VkRect2D area = render->area;
   const float ax0 = area.offset.x, ay0 = area.offset.y;
   const float ax1 = ax0 + area.extent.width, ay1 = ay0 + area.extent.height;
   if (dyn->vp.viewport_count != 1 || dyn->vp.scissor_count != 1)
      return;
   const VkViewport *vp = &dyn->vp.viewports[0];
   if (MIN2(vp->x, vp->x + vp->width) > ax0 ||
       MAX2(vp->x, vp->x + vp->width) < ax1 ||
       MIN2(vp->y, vp->y + vp->height) > ay0 ||
       MAX2(vp->y, vp->y + vp->height) < ay1)
      return;
   const VkRect2D *sc = &dyn->vp.scissors[0];
   if (sc->offset.x > area.offset.x || sc->offset.y > area.offset.y ||
       (int64_t)sc->offset.x + sc->extent.width < ax1 ||
       (int64_t)sc->offset.y + sc->extent.height < ay1)
      return;

   uint8_t covered = 0;
   for (uint32_t i = 0; i < render->color_att_count; ++i) {
      const struct hk_attachment *att = &render->color_att[i];
      /* A disabled colour write keeps the attachment (preserve_rt in the
       * epilog), so it is not covered even when its write mask is full. */
      if (!att->iview || !(gfx->fast_link_fs.app_color_written & BITFIELD_BIT(i)) ||
          !(dyn->cb.color_write_enables & BITFIELD_BIT(i)) ||
          dyn->cb.attachments[i].blend_enable)
         continue;
      const unsigned channels = util_format_get_nr_components(
         vk_format_to_pipe_format(att->iview->vk.format));
      if ((dyn->cb.attachments[i].write_mask & BITFIELD_MASK(channels)) ==
          BITFIELD_MASK(channels))
         covered |= BITFIELD_BIT(i);
   }
   render->color_covered = covered;
}

static void
hk_pack_zls_control_final(struct agx_zls_control_packed *packed,
                          struct ail_layout *z_layout,
                          struct ail_layout *s_layout,
                          const VkRenderingAttachmentInfo *z,
                          const VkRenderingAttachmentInfo *s,
                          bool incomplete_render_area, bool later_stream)
{
   struct agx_zls zls = {0};

   if (z) {
      zls.z_store = z->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    z->resolveMode != VK_RESOLVE_MODE_NONE;
      zls.z_load = z->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || later_stream ||
                   incomplete_render_area;
   }

   if (s) {
      zls.s_store = s->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    s->resolveMode != VK_RESOLVE_MODE_NONE;
      zls.s_load = s->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || later_stream ||
                   incomplete_render_area;
   }

   agx_pack_zls_control(packed, z_layout, s_layout, &zls);
}

/* The tilebuffer layout for colour attachments of the given formats. G17P's
 * bounded RT0 programs use non-array image operations, so it lays out a
 * single layer unless the rendering is layered. */
static struct agx_tilebuffer_layout
hk_tilebuffer_layout(const struct hk_device *dev, const VkFormat *vk_formats,
                     size_t stride, unsigned count, unsigned samples,
                     bool layered, bool g17p_wide_ms_to_memory,
                     uint8_t resident_mask)
{
   enum pipe_format formats[HK_MAX_RTS] = {0};
   for (unsigned i = 0; i < count; ++i) {
      const VkFormat format =
         *(const VkFormat *)((const uint8_t *)vk_formats + i * stride);
      formats[i] = hk_format_to_pipe_format(format);
      if (agx_chip_native_or_m5(dev->dev.chip)) {
         formats[i] = hk_padded_image_format(formats[i]);
         const enum pipe_format integer = hk_scaled_texture_format(formats[i]);
         if (integer != PIPE_FORMAT_NONE)
            formats[i] = integer;
      }
   }

   /* Storage capacity and raster samples are independent limits. In
    * particular 16x16 at 4x may occupy the full 32 KiB, while 32x32 at 4x
    * exceeds the sample budget even for an eight-byte sample. */
   const bool imageblock = agx_chip_native_imageblock(dev->dev.chip);
   const bool hal300 = agx_chip_hal300_path(dev->dev.chip);
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   if (dev->dev.chip == AGX_CHIP_G18G && samples == 1 && !layered) {
      bool raw32 = true;
      unsigned active = 0;
      for (unsigned rt = 0; rt < count; ++rt) {
         const enum pipe_format f = formats[rt];
         if (f == PIPE_FORMAT_NONE)
            continue;
         raw32 &= f == PIPE_FORMAT_R32G32B32A32_FLOAT ||
                  f == PIPE_FORMAT_R32G32B32A32_SINT ||
                  f == PIPE_FORMAT_R32G32B32A32_UINT;
         active++;
      }
      raw32 &= active >= 2 && active <= 8;
      if (raw32) {
         return agx_build_tilebuffer_layout_resident(
            formats, count, samples, layered, 128, 131072, 1024, resident_mask);
      }
      const bool kernel_native_samples =
         !!(dev->dev.params.features & DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES);
      if (agx_g18g_native_mixed_tile_bytes(formats, count, samples, layered,
                                           kernel_native_samples)) {
         return agx_build_tilebuffer_layout_g18_mixed(formats, count);
      }
   }
   const uint8_t max_sample_size_B =
      m5 ? AGX_MAX_RENDER_TARGETS * 16 :
      hal300 ? (layered ? 32 : 64) :
      !imageblock              ? 0
      : g17p_wide_ms_to_memory ? AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE
                               : AGX_G17P_MAX_BYTES_PER_SAMPLE;
   if (hal300) {
      return agx_build_tilebuffer_layout_resident(
         formats, count, samples, layered, max_sample_size_B,
         (!m5 && layered) ? 32768 : 65536, 2048, resident_mask);
   }
   const unsigned max_samples_per_tile =
      agx_chip_native_agx3(dev->dev.chip) ? 2048 : 0;

   /* A kernel that admits 48 KiB tile buffers lets a 4x layout of 24-byte
    * samples take 32x16 tiles instead of 16x16, with every target resident.
    * Take the larger budget for that shape only. Elsewhere it would mostly
    * keep more targets of a spilling layout resident, in shapes the native
    * background and end-of-tile programs refuse: eight 2x RGBA32 targets
    * would keep six, and they take four.
    */
   if (imageblock &&
       (dev->dev.params.features & DRM_ASAHI_FEATURE_TILE_BUFFER_48K)) {
      const struct agx_tilebuffer_layout wide =
         agx_build_tilebuffer_layout_with_limits_resident(
            formats, count, samples, layered, max_sample_size_B,
            AGX_NATIVE_TILE_BUFFER_48K_BYTES, max_samples_per_tile,
            resident_mask);
      if (wide.nr_samples == 4 && wide.tile_size == 32 * 16 &&
          !agx_tilebuffer_spills(&wide))
         return wide;
   }

   return agx_build_tilebuffer_layout_with_limits_resident(
      formats, count, samples, layered, max_sample_size_B,
      imageblock ? AGX_NATIVE_TILE_BUFFER_BYTES : 0, max_samples_per_tile,
      resident_mask);
}

/* M5 compressed multisample colour attachments stay in the tilebuffer: a
 * spilled attachment is read back during the pass through its texture view,
 * and compressed reads do not observe the pass's own memory stores.
 * Compressed multisample targets are at most eight bytes, so all eight fit
 * the 4x sample budget (64 bytes) and do not spill when allocated first.
 *
 * On native HAL200 (G16G/G17P), spilled compressed colour attachments
 * decompress in place via libagx_agx3_decompress before the render pass.
 * Keeping compressed MSAA targets resident when they fit avoids unnecessary
 * decompression. */
static uint8_t
hk_resident_attachments(const struct hk_device *dev,
                        const struct hk_rendering_state *render)
{
   if (!agx_chip_native_or_m5(dev->dev.chip) ||
       render->tilebuffer.nr_samples <= 1)
      return 0;

   uint8_t mask = 0;
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const struct hk_image_view *view = render->color_att[i].iview;
      if (!view)
         continue;
      const struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);
      if (image->planes[view->planes[0].image_plane].layout.compressed)
         mask |= BITFIELD_BIT(i);
   }
   return mask;
}

/*
 * G17P transfer writes (hk_sync_xfer_write in hk_sync.h): a render pass
 * begin or draw that may access a transfer destination no dependency orders
 * before it waits for the transfer's compute prefix.
 */

/* Make every noted write up to cs visible, close cs to further work and
 * order the prefix before graphics. */
static void
hk_xfer_order(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_sync_state *st = &cmd->sync;

   struct hk_cs *flush[HK_SYNC_XFER_WRITES + 1];
   unsigned n = 0;
   for (unsigned i = 0; i <= st->xfer_write_count; ++i) {
      struct hk_cs *w =
         i < st->xfer_write_count ? st->xfer_writes[i].cs : st->xfer_any;
      if (!w || w->sync.seq > cs->sync.seq)
         continue;
      bool seen = false;
      for (unsigned j = 0; j < n; ++j)
         seen |= flush[j] == w;
      if (!seen)
         flush[n++] = w;
   }

   /* Each launch ends in a weak ordering record; strengthen the last one
    * into a cache flush, as a barrier does (hk_CmdPipelineBarrier2()),
    * including its patch site. */
   const bool alias_scope = hk_cmd_alias_scope(cmd);
   for (unsigned i = 0; i < n; ++i) {
      struct hk_cs *w = flush[i];
      if (hk_cdm_visibility_flush_needed(dev, w, alias_scope)) {
         hk_ensure_cs_has_space(cmd, w, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, w, alias_scope);
      }
      if (!alias_scope)
         hk_cdm_note_alias_site(cmd, w);
   }

   perf_debug(cmd, "Ordering an unsynchronized transfer before graphics");
   if (cmd->current_cs.cs == cs)
      hk_cmd_buffer_end_compute(cmd);
   hk_sync_order_xfer(cmd, cs);
}

static inline struct hk_cs *
hk_xfer_match_image(const struct hk_cmd_buffer *cmd,
                    const struct hk_image_view *iview, struct hk_cs *best)
{
   if (!iview)
      return best;
   uint64_t lo, hi;
   hk_image_va_range(container_of(iview->vk.image, struct hk_image, vk), &lo,
                     &hi);
   return lo < hi ? hk_sync_xfer_match(cmd, lo, hi, best) : best;
}

/* A render pass instance loads, stores and resolves its attachments. */
static void
hk_xfer_check_attachments(struct hk_cmd_buffer *cmd)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_cs *best = NULL;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      best = hk_xfer_match_image(cmd, render->color_att[i].iview, best);
      best = hk_xfer_match_image(cmd, render->color_att[i].resolve_iview, best);
   }
   best = hk_xfer_match_image(cmd, render->depth_att.iview, best);
   best = hk_xfer_match_image(cmd, render->depth_att.resolve_iview, best);
   best = hk_xfer_match_image(cmd, render->stencil_att.iview, best);
   best = hk_xfer_match_image(cmd, render->stencil_att.resolve_iview, best);

   if (best)
      hk_xfer_order(cmd, best);
}

/* The address a Gen9 texture or PBE word at desc points at (Address, bits
 * 64..107, in units of 16 bytes). */
static inline uint64_t
hk_xfer_gen9_texture_address(const uint8_t *desc)
{
   uint64_t word;
   memcpy(&word, desc + 8, sizeof(word));
   return (word & BITFIELD64_MASK(44)) << 4;
}

static inline struct hk_cs *
hk_xfer_match_point(const struct hk_cmd_buffer *cmd, uint64_t addr,
                    struct hk_cs *best)
{
   return addr ? hk_sync_xfer_match(cmd, addr, addr + 1, best) : best;
}

/* Descriptors one check reads at most before treating the bound sets as
 * accessing everything. */
#define HK_XFER_MAX_DESCRIPTORS 1024

/* The latest noted stream the descriptors bound for graphics may access.
 * What recording cannot see (push descriptors, sets that may be updated
 * after binding, mutable or unknown types) may access everything. */
static struct hk_cs *
hk_xfer_match_descriptors(const struct hk_cmd_buffer *cmd, struct hk_cs *best)
{
   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_cs *const latest = cmd->sync.xfer_latest_cs;
   const unsigned sampled_stride = hk_sampled_image_descriptor_layout(9).stride;
   unsigned budget = HK_XFER_MAX_DESCRIPTORS;

   if (!latest || (best && hk_sync_later(best, latest) == best))
      return best;

   if (desc->push_active || desc->buffer_active)
      return hk_sync_xfer_match_all(cmd, best);

   for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
      const struct hk_descriptor_set *set = desc->sets[s];
      if (!set)
         continue;

      const struct hk_descriptor_set_layout *layout = set->layout;
      if (layout->descriptor_generation != 9)
         return hk_sync_xfer_match_all(cmd, best);

      for (unsigned b = 0; b < layout->binding_count; ++b) {
         const struct hk_descriptor_set_binding_layout *bl = &layout->binding[b];
         if (bl->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT)
            return hk_sync_xfer_match_all(cmd, best);

         switch (bl->type) {
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         /* Read from the root below. */
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
            continue;
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
            break;
         default:
            return hk_sync_xfer_match_all(cmd, best);
         }

         if (!bl->stride || bl->offset >= set->size)
            continue;
         const uint32_t count =
            MIN2(bl->array_size, (set->size - bl->offset) / bl->stride);
         if (count > budget)
            return hk_sync_xfer_match_all(cmd, best);
         budget -= count;

         const uint8_t *base = (const uint8_t *)set->mapped_ptr + bl->offset;
         for (uint32_t e = 0; e < count; ++e) {
            const uint8_t *d = base + (size_t)e * bl->stride;
            switch (bl->type) {
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
               /* One record per plane. */
               for (unsigned p = 0; (p + 1) * sampled_stride <= bl->stride; ++p)
                  best = hk_xfer_match_point(
                     cmd, hk_xfer_gen9_texture_address(d + p * sampled_stride),
                     best);
               break;
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
               best = hk_xfer_match_point(
                  cmd, hk_xfer_gen9_texture_address(d), best);
               best = hk_xfer_match_point(
                  cmd, hk_xfer_gen9_texture_address(d + HK_TEXTURE_DESCRIPTOR_AGX3_SIZE),
                  best);
               break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
               best = hk_xfer_match_point(
                  cmd, hk_xfer_gen9_texture_address(d), best);
               if (bl->stride >= AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET +
                                    sizeof(struct hk_g17p_buffer_texture_metadata)) {
                  struct hk_g17p_buffer_texture_metadata meta;
                  memcpy(&meta, d + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
                         sizeof(meta));
                  best = hk_xfer_match_point(cmd, meta.address, best);
               }
               break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
               struct hk_buffer_address addr;
               memcpy(&addr, d, sizeof(addr));
               if (addr.size)
                  best = hk_sync_xfer_match(cmd, addr.base_addr,
                                            addr.base_addr + addr.size, best);
               break;
            }
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
               uint64_t addr;
               memcpy(&addr, d, sizeof(addr));
               best = hk_xfer_match_point(cmd, addr, best);
               break;
            }
            default:
               UNREACHABLE("filtered above");
            }
            if (unlikely(best == latest))
               return best;
         }
      }
   }

   for (unsigned i = 0; i < desc->dynamic_buffer_end; ++i) {
      const struct hk_buffer_address *addr = &desc->root.dynamic_buffers[i];
      if (addr->size) {
         best = hk_sync_xfer_match(cmd, addr->base_addr,
                                   addr->base_addr + addr->size, best);
         if (unlikely(best == latest))
            return best;
      }
   }

   return best;
}

/* Before a draw records anything: whether its graphics work may access a
 * noted transfer write, through the bound descriptors, vertex and index
 * buffers, [extra_lo, extra_hi) (indirect parameters) or the conditional
 * rendering predicate. Shader stores to transform feedback buffers are
 * matched against everything. Non-static for unit tests (hk_cpu_upload_bench). */
void
hk_xfer_check_draw_slow(struct hk_cmd_buffer *cmd, uint64_t extra_lo,
                        uint64_t extra_hi)
{
   struct hk_sync_state *st = &cmd->sync;
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_cs *const latest = st->xfer_latest_cs;
   /* Transfers reachable via device addresses (including through push
    * constants) must always be ordered before graphics. */
   struct hk_cs *best = st->xfer_any;

   if (extra_lo < extra_hi)
      best = hk_sync_xfer_match(cmd, extra_lo, extra_hi, best);
   if (cmd->state.conditional.active)
      best = hk_xfer_match_point(cmd, cmd->state.conditional.address, best);
   if (gfx->xfb_enabled)
      best = hk_sync_xfer_match_all(cmd, best);

   if (best && best == latest) {
      hk_xfer_order(cmd, best);
      return;
   }

   const bool desc_clean =
      st->xfer_clean.desc_valid &&
      st->xfer_clean.desc_version == st->xfer_version &&
      !gfx->descriptors.push_dirty &&
      st->xfer_clean.descriptors == gfx->descriptors.non_push_generation;
   if (!desc_clean) {
      hk_upload_stat(cmd, xfer_desc_walks, 1);
      struct hk_cs *desc_match = hk_xfer_match_descriptors(cmd, NULL);
      st->xfer_clean.desc_valid =
         desc_match == NULL && !gfx->descriptors.push_dirty;
      st->xfer_clean.desc_version = st->xfer_version;
      st->xfer_clean.descriptors = gfx->descriptors.non_push_generation;
      best = hk_sync_later(best, desc_match);
      if (best && best == latest) {
         hk_xfer_order(cmd, best);
         return;
      }
   }

   const bool vb_clean =
      st->xfer_clean.vb_valid &&
      st->xfer_clean.vb_version == st->xfer_version &&
      st->xfer_clean.vertex_buffers == gfx->vertex_buffer_generation;
   if (!vb_clean) {
      struct hk_cs *vb_match = NULL;
      u_foreach_bit(i, gfx->bound_vb_mask) {
         assert(gfx->vb[i].range > 0);
         vb_match = hk_sync_xfer_match(cmd, gfx->vb[i].addr,
                                       gfx->vb[i].addr + gfx->vb[i].range,
                                       vb_match);
         if (unlikely(vb_match == latest))
            break;
      }
      st->xfer_clean.vb_valid = vb_match == NULL;
      st->xfer_clean.vb_version = st->xfer_version;
      st->xfer_clean.vertex_buffers = gfx->vertex_buffer_generation;
      best = hk_sync_later(best, vb_match);
      if (best && best == latest) {
         hk_xfer_order(cmd, best);
         return;
      }
   }

   const bool index_clean =
      st->xfer_clean.index_valid &&
      st->xfer_clean.index_version == st->xfer_version &&
      st->xfer_clean.index_addr == gfx->index.buffer.addr &&
      st->xfer_clean.index_range == gfx->index.buffer.range;
   if (!index_clean) {
      struct hk_cs *index_match = NULL;
      if (gfx->index.buffer.range) {
         index_match = hk_sync_xfer_match(
            cmd, gfx->index.buffer.addr,
            gfx->index.buffer.addr + gfx->index.buffer.range, NULL);
      }
      st->xfer_clean.index_valid = index_match == NULL;
      st->xfer_clean.index_version = st->xfer_version;
      st->xfer_clean.index_addr = gfx->index.buffer.addr;
      st->xfer_clean.index_range = gfx->index.buffer.range;
      best = hk_sync_later(best, index_match);
   }

   if (best)
      hk_xfer_order(cmd, best);
}

static inline void
hk_xfer_check_draw(struct hk_cmd_buffer *cmd, uint64_t extra_lo,
                   uint64_t extra_hi)
{
   if (unlikely(hk_sync_xfer_pending(&cmd->sync)) && !cmd->in_meta)
      hk_xfer_check_draw_slow(cmd, extra_lo, extra_hi);
}

/*
 * AGX3 render pass continuation.
 *
 * Two consecutive render pass instances on the same attachments, where the
 * second loads what the first stored and nothing but state binding and
 * framebuffer-local pipeline barriers is recorded between them, are one tile
 * pass to the hardware. The second instance's draws then continue in the
 * first instance's render stream, which drops the first instance's store and
 * the second instance's reload of every attachment, and one command boundary.
 *
 * Within one render pass instance the attachment writes of earlier draws are
 * visible to the attachment operations of later draws, which is exactly what
 * a framebuffer-local dependency between the two instances asks for: one
 * whose second scope is the fragment-test and colour-output stages with
 * attachment accesses only. A dependency whose first scope does not include
 * the first instance's work (compute, transfer) is a requirement on the
 * merged stream, applied before it continues (hk_sync_merge_rendering()).
 * Any other graphics-to-graphics dependency without a layout transition or
 * queue family transfer, up to ALL_COMMANDS -> ALL_COMMANDS with every memory
 * access, makes the continuation "ordered": it is taken only where the merged
 * pass is memory-equivalent to the two instances by construction
 * (hk_m5_ordered_refusal(), hk_m5_ordered_draw_hazard()). Work recorded
 * between the instances, a timestamp, or a requirement that would order the
 * stream after a later one end the candidacy; those are detected through
 * the stream list, the sync epoch and the stream's own state
 * (hk_m5_pass_merge_begin()).
 */
static const char *
hk_m5_pass_merge_refusal_ex(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                            bool allow_suspend_resume, bool allow_pregfx_heap)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const unsigned samples = render->tilebuffer.nr_samples;
   const bool msaa = samples > 1;
   const bool msaa_enabled =
      msaa && hk_msaa_pass_merge_supported(dev->dev.chip, dev->dev.params.chip_id,
                                           samples,
                                           render->tilebuffer.sample_size_B);

   /* The instance is one ordinary render stream with draws, with no
    * pre/post-graphics streams, heap use or start timestamps attached. An end
    * timestamp stays on the merged stream and latches when the merged pass
    * finishes, which still satisfies Vulkan's after-all-prior-commands rule. */
   const char *why = !agx_chip_native_or_m5(dev->dev.chip) ? "chip"
                     : cmd->in_meta                          ? "meta"
                     : cs->stats.cmds == 0                   ? "no draws"
                     : cmd->sync.pass_vdm != cs              ? "split pass"
                     : (!allow_pregfx_heap && cmd->current_cs.pre_gfx)
                                                             ? "pre-graphics"
                     : (!allow_pregfx_heap && cmd->current_cs.post_gfx)
                                                             ? "post-graphics"
                     : cmd->state.oq_pending_render          ? "occlusion query"
                     : (cmd->uses_heap &&
                        (!allow_pregfx_heap || cs->sync.heap_slot == 0))
                                                             ? "heap"
                     : cs->timestamp.start.handle            ? "start timestamp"
                                                             : NULL;
   if (why) {
      if (msaa_enabled && !allow_pregfx_heap)
         hk_frame_anatomy_note(dev,
            "MSAA pass merge refused: pre=%u post=%u heap=%u draws=%u timestamp=%u",
            cmd->current_cs.pre_gfx != NULL, cmd->current_cs.post_gfx != NULL,
            cmd->uses_heap, cs->stats.cmds,
            cs->timestamp.start.handle != 0);
      return why;
   }

   if (!allow_suspend_resume &&
       (render->flags & (VK_RENDERING_SUSPENDING_BIT |
                         VK_RENDERING_RESUMING_BIT)))
      return "rendering flags";

   /* In-tilebuffer rendering without resolves. Multisample continuation
    * keeps the existing per-sample partial store and reload programs. */
   if (render->view_mask || (msaa && !msaa_enabled) ||
       agx_tilebuffer_spills(&render->tilebuffer) ||
       render->g17p_direct_color_resolve)
      return "multiview, multisampling, spilling or direct resolve";
   /* Compressed attachments continue like uncompressed ones: the merged
    * render keeps the first instance's load and the last instance's store,
    * and a partial render stores and reloads them as a single instance's
    * would. */
   if (msaa && (render->layer_count != 1 || cs->tib.nr_samples != samples))
      return "multisampled layers";

   unsigned attachments = 0;
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         return "resolve";
      if (msaa && render->color_att[i].iview &&
          render->color_att[i].iview->vk.image->samples != samples)
         return "sample count";
      attachments += render->color_att[i].iview != NULL;
   }
   if (render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE ||
       render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      return "resolve";
   if (msaa &&
       ((render->depth_att.iview &&
         render->depth_att.iview->vk.image->samples != samples) ||
        (render->stencil_att.iview &&
         render->stencil_att.iview->vk.image->samples != samples)))
      return "sample count";
   attachments += render->depth_att.iview != NULL;
   attachments += render->stencil_att.iview != NULL;
   return attachments > 0 ? NULL : "no attachments";
}

static const char *
hk_m5_pass_merge_refusal(struct hk_cmd_buffer *cmd, const struct hk_cs *cs)
{
   return hk_m5_pass_merge_refusal_ex(cmd, cs, false, false);
}

static bool
hk_m5_pass_merge_candidate(struct hk_cmd_buffer *cmd, const struct hk_cs *cs)
{
   return !hk_m5_pass_merge_refusal(cmd, cs);
}

/* Whether the attachment of a beginning instance continues the one the
 * ended instance had in the same slot: the same view (or none in both),
 * loaded, with matching store op (or a final STORE -> DONT_CARE discard),
 * unresolved or ending with a final colour resolve over whole attachments,
 * and matching non-resolve flags. */
static const char *
hk_m5_attachment_continues(const VkRenderingAttachmentInfo *info,
                           const struct hk_attachment *att,
                           unsigned expected_samples, bool is_color,
                           bool allow_store_drop, bool prev_whole,
                           uint32_t prev_width, uint32_t prev_height,
                           bool *eot_changed, bool *resolving)
{
   const bool present = info != NULL && info->imageView != VK_NULL_HANDLE;
   if (present != (att->iview != NULL))
      return "presence";
   if (!present)
      return NULL;

   VK_FROM_HANDLE(hk_image_view, iview, info->imageView);
   if (iview != att->iview)
      return "view";
   if (expected_samples > 1) {
      if (iview->vk.image->samples != expected_samples)
         return "sample count";
      if (info->imageLayout != att->layout)
         return "layout";
   }
   if (info->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD)
      return "load op";
   const bool store_drop =
      allow_store_drop &&
      att->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
      info->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE;
   if (info->storeOp != att->store_op && !store_drop)
      return "store op";

   const bool has_resolve = info->resolveMode != VK_RESOLVE_MODE_NONE;
   if (has_resolve) {
      if (!is_color || !prev_whole ||
          info->resolveImageView == VK_NULL_HANDLE)
         return "resolve";
      VK_FROM_HANDLE(hk_image_view, res_iview, info->resolveImageView);
      const unsigned res_level = res_iview->vk.base_mip_level;
      if (u_minify(res_iview->vk.image->extent.width, res_level) !=
             prev_width ||
          u_minify(res_iview->vk.image->extent.height, res_level) !=
             prev_height)
         return "resolve extent";
   }

   VkRenderingAttachmentFlagsKHR flags = vk_get_rendering_attachment_flags(info);
   if (has_resolve)
      flags &= ~VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR;
   if (flags != att->flags)
      return "flags";

   if (store_drop || has_resolve)
      *eot_changed = true;
   if (has_resolve)
      *resolving = true;
   return NULL;
}

static bool hk_m5_image_is_attachment(const struct hk_rendering_state *render,
                                      const struct vk_image *image);
static bool hk_m5_image_aliases_attachment(const struct hk_rendering_state *render,
                                           const struct vk_image *image);

static void
hk_m5_pass_merge_classify(struct hk_cmd_buffer *cmd, const char *what,
                          VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
                          VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access,
                          bool buffer, bool transition,
                          const struct vk_image *image)
{
   struct hk_pass_merge_candidate *m = &cmd->pass_merge;
   if (!m->valid)
      return;

   /* hk performs no work for a layout transition: of an image that is not an
    * attachment of the candidate and cannot alias one, it only orders the
    * image's accesses, as the barrier's scopes describe. A transition of an
    * attachment, or an ownership transfer, changes what the continued
    * instance would load. */
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   if (transition && image &&
       hk_pass_merge_layout_proof_supported(chip) &&
       !hk_m5_image_is_attachment(&m->render, image) &&
       !hk_m5_image_aliases_attachment(&m->render, image))
      transition = false;
   if (m->render.tilebuffer.nr_samples > 1 && transition) {
      m->valid = false;
      hk_frame_anatomy_note(hk_cmd_buffer_device(cmd),
                            "MSAA pass merge ended by a layout or ownership transition");
      return;
   }

   if (hk_m5_pass_merge_non_local_src(src, dst))
      m->non_local_src = true;
   if (hk_m5_barrier_makes_att_visible(src, src_access))
      m->att_available = true;

   switch (hk_m5_pass_merge_dependency(src, dst, dst_access, buffer,
                                       transition)) {
   case HK_M5_MERGE_DEP_LOCAL:
      return;
   case HK_M5_MERGE_DEP_ORDERED:
      if (!m->ordered)
         hk_frame_anatomy_note(hk_cmd_buffer_device(cmd),
                               "pass-merge ordered: %s barrier src=0x%" PRIx64
                               " dst=0x%" PRIx64 " dst_access=0x%" PRIx64,
                               what, (uint64_t)src, (uint64_t)dst,
                               (uint64_t)dst_access);
      m->ordered = true;
      return;
   case HK_M5_MERGE_DEP_END:
      m->valid = false;
      hk_frame_anatomy_note(hk_cmd_buffer_device(cmd),
                            "pass-merge end: %s barrier src=0x%" PRIx64
                            " dst=0x%" PRIx64 " dst_access=0x%" PRIx64
                            " with a layout transition or ownership transfer",
                            what, (uint64_t)src, (uint64_t)dst,
                            (uint64_t)dst_access);
      return;
   }
}

void
hk_m5_pass_merge_barrier(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info)
{
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      hk_m5_pass_merge_classify(cmd, "memory", b->srcStageMask,
                                b->srcAccessMask, b->dstStageMask,
                                b->dstAccessMask, false, false, NULL);
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      hk_m5_pass_merge_classify(
         cmd, "buffer", b->srcStageMask, b->srcAccessMask, b->dstStageMask,
         b->dstAccessMask, true,
         b->srcQueueFamilyIndex != b->dstQueueFamilyIndex, NULL);
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(vk_image, image, b->image);
      hk_m5_pass_merge_classify(
         cmd, "image", b->srcStageMask, b->srcAccessMask, b->dstStageMask,
         b->dstAccessMask, false,
         b->oldLayout != b->newLayout ||
            b->srcQueueFamilyIndex != b->dstQueueFamilyIndex,
         b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ? NULL : image);
   }
}

/* Whether an image has external, imported, exported, or sparse backing whose
 * physical pages could be reached through another GPU virtual address. */
static bool
hk_image_has_external_va(const struct hk_image *image)
{
   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)
      return true;
   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_device_memory *mem = image->planes[p].mem;
      if (!mem || mem->alias_import || mem->alias_fd ||
          mem->vk.export_handle_types != 0)
         return true;
   }
   return false;
}

/* Whether an optimal image's backing memory may also be accessed through a
 * buffer, linear mapping, sparse binding, or external/imported handle. */
static bool
hk_image_mem_may_alias_buffer(const struct hk_image *image)
{
   if (image->swapchain_memory)
      return false;
   if (image->vk.tiling == VK_IMAGE_TILING_LINEAR ||
       (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
      return true;
   if (!(image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT))
      return false;
   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_device_memory *mem = image->planes[p].mem;
      if (!mem || mem->alias_import || mem->alias_fd ||
          mem->vk.export_handle_types != 0 ||
          p_atomic_read(&mem->has_buffer_binding))
         return true;
   }
   return false;
}

/* Whether two images can share physical storage (same image, external/sparse
 * memory, unbound, or overlapping GPU VA ranges). */
static bool
hk_images_va_overlap(const struct hk_image *a, const struct hk_image *b)
{
   if (a == b)
      return true;
   if (hk_image_has_external_va(a) || hk_image_has_external_va(b))
      return true;
   uint64_t alo, ahi, blo, bhi;
   hk_image_va_range(a, &alo, &ahi);
   hk_image_va_range(b, &blo, &bhi);
   if (alo >= ahi || blo >= bhi)
      return true;
   return alo < bhi && blo < ahi;
}

/* Whether `image` may alias any attachment of `render`. */
static bool
hk_m5_image_aliases_attachment(const struct hk_rendering_state *render,
                               const struct vk_image *image)
{
   if (!(image->create_flags &
         (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT)))
      return false;
   if (image->create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)
      return true;
   const struct hk_image *img = container_of(image, struct hk_image, vk);
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].iview &&
          hk_images_va_overlap(
             container_of(render->color_att[i].iview->vk.image, struct hk_image, vk),
             img))
         return true;
   }
   if (render->depth_att.iview &&
       hk_images_va_overlap(
          container_of(render->depth_att.iview->vk.image, struct hk_image, vk),
          img))
      return true;
   if (render->stencil_att.iview &&
       hk_images_va_overlap(
          container_of(render->stencil_att.iview->vk.image, struct hk_image, vk),
          img))
      return true;
   return false;
}

/* Whether the image of an attachment view may hold the attachment's contents
 * through a different resource: an aliased image (only defined across
 * VK_IMAGE_CREATE_ALIAS_BIT) or sparse bindings. */
static bool
hk_m5_attachment_image_aliasable(const struct hk_image_view *iview)
{
   return iview && (iview->vk.image->create_flags &
                    (VK_IMAGE_CREATE_ALIAS_BIT |
                     VK_IMAGE_CREATE_SPARSE_BINDING_BIT));
}

/* Whether an image may be one of the attachments of the open instance. */
static bool
hk_m5_image_is_attachment(const struct hk_rendering_state *render,
                          const struct vk_image *image)
{
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].iview &&
          render->color_att[i].iview->vk.image == image)
         return true;
   }
   return (render->depth_att.iview &&
           render->depth_att.iview->vk.image == image) ||
          (render->stencil_att.iview &&
           render->stencil_att.iview->vk.image == image);
}

/* Whether an attachment of the continuing instance may be in a rendering
 * feedback loop: its contents read through a descriptor during the pass,
 * which only works from memory the first instance has not stored yet. */
static const char *
hk_m5_ordered_attachment_refusal(const VkRenderingAttachmentInfo *info,
                                 const struct hk_attachment *att)
{
   if (!info || info->imageView == VK_NULL_HANDLE)
      return NULL;
   if (info->imageLayout != att->layout)
      return "layout";
   if (info->imageLayout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
      return "feedback loop layout";
   if (att->flags & VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR)
      return "input attachment feedback";
   const VkAttachmentFeedbackLoopInfoEXT *loop = vk_find_struct_const(
      info->pNext, ATTACHMENT_FEEDBACK_LOOP_INFO_EXT);
   if (loop && loop->feedbackLoopEnable)
      return "feedback loop";
   if (hk_m5_attachment_image_aliasable(att->iview))
      return "aliasable image";
   return NULL;
}

/* An image subresource accessed through a descriptor must be in the layout
 * the descriptor was written with, and no sampled-image, combined, storage or
 * input-attachment descriptor may name an attachment-only layout
 * (VkDescriptorImageInfo::imageLayout valid usage). */
static bool
hk_m5_layout_excludes_descriptors(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      return true;
   default:
      return false;
   }
}

/* Whether no descriptor can access an attachment of the instance while it
 * renders: every attachment is in an attachment-only layout. Both instances
 * of a continuation use the same layouts (hk_m5_ordered_attachment_refusal()),
 * so this holds for the merged pass. Taken on G17P and M5. */
static bool
hk_m5_attachments_exclude_descriptors(const struct hk_cmd_buffer *cmd,
                                      const VkRenderingInfo *info)
{
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   if (!hk_pass_merge_layout_proof_supported(chip))
      return false;

   const VkRenderingAttachmentInfo *ds[] = {info->pDepthAttachment,
                                            info->pStencilAttachment};
   for (unsigned i = 0; i < ARRAY_SIZE(ds); ++i) {
      if (ds[i] && ds[i]->imageView &&
          !hk_m5_layout_excludes_descriptors(ds[i]->imageLayout))
         return false;
   }
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      if (att->imageView && !hk_m5_layout_excludes_descriptors(att->imageLayout))
         return false;
   }
   return true;
}

/*
 * An ordered continuation (HK_M5_MERGE_DEP_ORDERED) is memory-equivalent to
 * the two instances when:
 *
 *  - the first instance's stream wrote no memory but its attachments: no
 *    graphics program in it writes external memory (storage buffers and
 *    images, atomics, transform feedback), and it has no pre/post-graphics
 *    streams (hk_m5_pass_merge_candidate()). The second instance's vertex
 *    work, which the tile pass runs before the first instance's fragment
 *    work, then reads what it would have read after it;
 *  - the second instance writes no memory but its attachments either, so
 *    nothing the first instance reads can change under it; every draw of the
 *    continuation is checked (hk_m5_ordered_draw_hazard()) and the stream
 *    ends before one that could;
 *  - no shader of the second instance can read the attachments' memory,
 *    which the first instance's store would have written and the merged
 *    pass writes only at its end: the attachments are in the same layouts in
 *    both instances, none is in a feedback loop, none can alias another
 *    resource, and either every attachment is in an attachment-only layout,
 *    which no descriptor may name (hk_m5_attachments_exclude_descriptors()),
 *    or no descriptor set (whose contents this command buffer cannot see) is
 *    bound for graphics; no graphics push descriptor recorded so far names an
 *    attachment image, and later ones, or later set binds without the layout
 *    proof, end the stream (hk_m5_pass_merge_note_push(),
 *    hk_m5_pass_merge_note_set_bind()).
 *
 * Attachment accesses themselves are ordered by the tile pass, as for a
 * framebuffer-local dependency.
 */
static const char *
hk_m5_ordered_refusal(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                      const struct hk_rendering_state *prev,
                      const struct hk_cs *cs)
{
   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   if (cs->m5_shader_writes_memory)
      return "first instance writes memory";
   if (cmd->state.gfx.xfb_enabled)
      return "transform feedback";
   if (cmd->state.conditional.active)
      return "conditional rendering";

   const char *why =
      hk_m5_ordered_attachment_refusal(info->pDepthAttachment,
                                       &prev->depth_att);
   if (!why)
      why = hk_m5_ordered_attachment_refusal(info->pStencilAttachment,
                                             &prev->stencil_att);
   for (uint32_t i = 0; !why && i < info->colorAttachmentCount; ++i)
      why = hk_m5_ordered_attachment_refusal(&info->pColorAttachments[i],
                                             &prev->color_att[i]);
   if (why)
      return why;

   if (!hk_m5_attachments_exclude_descriptors(cmd, info)) {
      if (desc->buffer_active)
         return "descriptor buffer bound";
      for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
         if (desc->sets[s] && !(desc->push_active & BITFIELD_BIT(s)))
            return "descriptor set bound";
      }
   }

   if (cmd->m5_pushed_images) {
      set_foreach(cmd->m5_pushed_images, entry) {
         if (hk_m5_image_is_attachment(prev, entry->key))
            return "attachment pushed as a descriptor";
      }
   }

   return NULL;
}

void
hk_m5_pass_merge_end_ordered(struct hk_cmd_buffer *cmd, const char *reason)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   if (likely(!cs || !cs->m5_ordered))
      return;

   perf_debug(cmd, "Ending an ordered render continuation: %s", reason);
   cmd->state.m5_ordered_split = false;
   hk_cmd_buffer_end_graphics(cmd);
}

void
hk_m5_pass_merge_note_push(struct hk_cmd_buffer *cmd,
                           struct hk_image_view *iview)
{
   struct vk_image *image = iview->vk.image;
   if (!(image->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       !(image->stencil_usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
      return;

   if (!cmd->m5_pushed_images) {
      cmd->m5_pushed_images = _mesa_pointer_set_create(NULL);
      if (!cmd->m5_pushed_images) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }
   _mesa_set_add(cmd->m5_pushed_images, image);

   struct hk_cs *cs = cmd->current_cs.gfx;
   if (unlikely(cs && cs->m5_ordered) &&
       hk_m5_image_is_attachment(&cmd->state.gfx.render, image))
      cmd->state.m5_ordered_split = true;
}

void
hk_m5_pass_merge_note_set_bind(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   if (unlikely(cs && cs->m5_ordered && !cs->m5_layout_proof))
      cmd->state.m5_ordered_split = true;
}

/* Whether the next draw recorded into an ordered continuation could break
 * its memory equivalence (hk_m5_ordered_refusal()): it ends the stream
 * first, and the draw continues in a new stream ordered after it. */
static const char *
hk_m5_ordered_draw_hazard(struct hk_cmd_buffer *cmd)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (cmd->state.m5_ordered_split)
      return "descriptor update";
   if (gfx->xfb_enabled)
      return "transform feedback";

   /* Software and mesh stages run user programs in pre-graphics compute,
    * ahead of the whole merged pass; adjacency is materialised there too. */
   if (gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_TASK] ||
       gfx->shaders[MESA_SHADER_MESH])
      return "software or mesh stages";
   if (mesa_prim_has_adjacency(vk_topology_to_mesa(
          cmd->vk.dynamic_graphics_state.ia.primitive_topology)))
      return "adjacency";

   for (unsigned stage = 0; stage < ARRAY_SIZE(gfx->shaders); ++stage) {
      struct hk_api_shader *api = gfx->shaders[stage];
      if (!api)
         continue;
      hk_foreach_variant(api, v) {
         if (v->info.writes_external_memory)
            return "shader writes memory";
      }
   }
   return NULL;
}

static uint64_t
hk_image_att_bloom(const struct vk_image *image)
{
   if (!image)
      return 0;

   const struct hk_image *hk_img = container_of(image, struct hk_image, vk);
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   if (hk_img->plane_count == 0 || hk_img->swapchain_memory ||
       image->external_handle_types ||
       (image->create_flags & unsafe_flags) ||
       image->tiling == VK_IMAGE_TILING_LINEAR)
      return UINT64_MAX;

   uint64_t bloom = 0;
   for (uint8_t p = 0; p < hk_img->plane_count; ++p) {
      if (!hk_img->planes[p].addr)
         return UINT64_MAX;
      bloom |= hk_sync_image_bloom(hk_img->planes[p].addr);
   }
   return bloom;
}

/* Continue the ended instance's render stream with the instance beginning
 * with info when everything above holds. Returns false, with the candidacy
 * ended, when the instance begins normally instead. */
static bool
hk_m5_pass_merge_begin(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_pass_merge_candidate *m = &cmd->pass_merge;
   struct hk_cs *cs = m->cs;
   const struct hk_rendering_state *prev = &m->render;
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const char *why = NULL;

   m->valid = false;

   /* Nothing was recorded or ordered since the instance ended: its stream is
    * still the latest, untouched, no stream was created, the open compute
    * stream (if any) did not grow, and no dependency, timestamp or pass
    * bookkeeping changed except through hk_m5_pass_merge_barrier(). */
   if (cmd->in_meta || cmd->state.deferred_clear_count ||
       cmd->current_cs.gfx || cmd->current_cs.pre_gfx ||
       cmd->current_cs.post_gfx || cmd->state.oq_pending_render ||
       cmd->sync.in_pass ||
       cmd->sync.pending_start_ts.handle)
      why = "state";
   else if (list_is_empty(&cmd->control_streams) ||
            list_last_entry(&cmd->control_streams, struct hk_cs, node) != cs)
      why = "later stream";
   else if (cmd->sync.next_seq != m->next_seq ||
            cmd->sync.epoch != m->sync_epoch)
      why = "dependency";
   else if (cmd->current_cs.cs != m->open_cs ||
            (m->open_cs && m->open_cs->current != m->open_cs_current))
      why = "compute";
   else if (cs->current != m->after_current || cs->end != m->end ||
            cs->timestamp.start.handle)
      why = "stream";
   else if (info->flags & (VK_RENDERING_SUSPENDING_BIT |
                           VK_RENDERING_RESUMING_BIT))
      why = "flags";
   else if (memcmp(&info->renderArea, &prev->area, sizeof(info->renderArea)) ||
            info->layerCount != prev->layer_count ||
            info->viewMask != prev->view_mask ||
            info->colorAttachmentCount != prev->color_att_count) {
      hk_frame_anatomy_note(
         dev,
         "pass-merge end: geometry %d,%d %ux%u layers=%u views=0x%x rts=%u -> "
         "%d,%d %ux%u layers=%u views=0x%x rts=%u",
         prev->area.offset.x, prev->area.offset.y, prev->area.extent.width,
         prev->area.extent.height, prev->layer_count, prev->view_mask,
         prev->color_att_count, info->renderArea.offset.x,
         info->renderArea.offset.y, info->renderArea.extent.width,
         info->renderArea.extent.height, info->layerCount, info->viewMask,
         info->colorAttachmentCount);
      return false;
   }

   const char *slot = NULL;
   bool color_eot_changed = false;
   bool zls_changed = false;
   bool any_resolve = false;
   if (!why) {
      slot = "depth";
      why = hk_m5_attachment_continues(
         info->pDepthAttachment, &prev->depth_att, prev->tilebuffer.nr_samples,
         false, prev->zls_precise, prev->cr.whole_attachments, prev->cr.width,
         prev->cr.height, &zls_changed, &any_resolve);
   }
   if (!why) {
      slot = "stencil";
      why = hk_m5_attachment_continues(
         info->pStencilAttachment, &prev->stencil_att,
         prev->tilebuffer.nr_samples, false, prev->zls_precise,
         prev->cr.whole_attachments, prev->cr.width, prev->cr.height,
         &zls_changed, &any_resolve);
   }
   for (uint32_t i = 0; !why && i < info->colorAttachmentCount; ++i) {
      slot = "color";
      why = hk_m5_attachment_continues(
         &info->pColorAttachments[i], &prev->color_att[i],
         prev->tilebuffer.nr_samples, true, true, prev->cr.whole_attachments,
         prev->cr.width, prev->cr.height, &color_eot_changed, &any_resolve);
   }

   if (why) {
      hk_frame_anatomy_note(dev, "pass-merge end: %s%s%s", slot ? slot : "",
                            slot ? " " : "", why);
      return false;
   }

   /* An ordered dependency, or one recorded before an earlier continuation
    * of this stream, needs the merged pass to be memory-equivalent. Keep
    * final-pass resolves out of ordered continuations and out of streams
    * preceded by a barrier whose first scope covers non-attachment graphics
    * stages, so earlier fragment shaders cannot race against the newly added
    * resolve target. */
   const bool ordered = m->ordered || cs->m5_ordered;
   const bool non_local_src = m->non_local_src || cs->m5_non_local_src;
   const bool att_available = m->att_available || cs->m5_att_available;
   if (ordered) {
      why = any_resolve ? "resolve" : hk_m5_ordered_refusal(cmd, info, prev, cs);
      if (why) {
         hk_frame_anatomy_note(dev, "pass-merge end: ordered, %s", why);
         return false;
      }
   }
   if (any_resolve && non_local_src) {
      hk_frame_anatomy_note(dev,
                            "pass-merge end: resolve after non-attachment barrier");
      return false;
   }

   /* A newly added resolve target must not overlap an existing attachment, a
    * pending transfer, or an earlier render pass's tile footprint in this
    * command buffer (whose wait would not be on the already-created stream). */
   if (any_resolve) {
      if (hk_sync_xfer_pending(&cmd->sync)) {
         hk_frame_anatomy_note(dev, "pass-merge end: resolve pending xfer");
         return false;
      }
      for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
         const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
         if (att->imageView == VK_NULL_HANDLE ||
             att->resolveMode == VK_RESOLVE_MODE_NONE)
            continue;
         VK_FROM_HANDLE(hk_image_view, res_iview, att->resolveImageView);
         if (hk_m5_image_is_attachment(prev, res_iview->vk.image)) {
            hk_frame_anatomy_note(dev, "pass-merge end: resolve aliases att");
            return false;
         }
         util_dynarray_foreach(&cmd->sync_pass_records,
                               struct hk_sync_pass_record, rec) {
            if (rec->last && rec->last != cs &&
                rec->fp.image == res_iview->vk.image) {
               hk_frame_anatomy_note(
                  dev, "pass-merge end: resolve target prior pass");
               return false;
            }
         }
      }
   }

   /* Reopen the stream where its draws ended; the terminator is emitted
    * again when the merged instance ends. Until then a continuation stream
    * may follow it, so it takes the partial end-of-tile program back, as a
    * stream has when it is created (hk_cs_init_graphics()). */
   cs->current = m->resume_current;
   cs->cr.eot.main = prev->cr.eot.partial;
   /* EndRendering may also have dropped untouched colour attachments from
    * the tile programs (hk_g17p_elide_untouched_color()). */
   cs->cr.bg = prev->cr.bg;
   cs->cr.eot.partial = prev->cr.eot.partial;
   /* EndRendering may have elided untouched depth/stencil planes or replaced
    * the forced intermediate stores with the final store operations. A later
    * draw in this continued stream can use those planes, and a split can need
    * their stores again. Restore the recording state along with the EOT. The
    * final EndRendering still elides the whole stream if it remains untouched.
    */
   cs->cr.depth = prev->cr.depth;
   cs->cr.stencil = prev->cr.stencil;
   cs->cr.zls_control = prev->cr.zls_control;
   cs->render_pack_elided = 0;
   cs->render_pack_has_full_programs = false;
   cs->render_pack_zls_elided_store = 0;
   cs->g17p_pass_ends = false;
   cs->m5_continued_pass = true;
   cs->m5_ordered = ordered;
   cs->m5_non_local_src = non_local_src;
   cs->m5_att_available = att_available;
   cs->m5_layout_proof = hk_m5_attachments_exclude_descriptors(cmd, info);
   cmd->state.m5_ordered_split = false;
   cmd->current_cs.gfx = cs;

   *render = *prev;
   render->flags = info->flags;
   render->resumed_in_cb = false;

   if (color_eot_changed) {
      render->g17p_direct_color_resolve = false;
      for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
         const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
         if (att->imageView == VK_NULL_HANDLE)
            continue;
         render->color_att[i].store_op = att->storeOp;
         render->color_att[i].flags = vk_get_rendering_attachment_flags(att);
         if (att->resolveMode != VK_RESOLVE_MODE_NONE) {
            VK_FROM_HANDLE(hk_image_view, res_iview, att->resolveImageView);
            render->color_att[i].resolve_mode = att->resolveMode;
            render->color_att[i].resolve_iview = res_iview;
         }
      }

      const bool incomplete_render_area = !render->cr.whole_attachments;
      struct hk_g17p_bg_eot_cache_entry *bg_eot_cache =
         hk_g17p_bg_eot_cache_get(cmd, info, incomplete_render_area);
      render->cr.eot.main =
         hk_build_bg_eot(cmd, info, true, false, incomplete_render_area,
                         bg_eot_cache);
      if (vk_command_buffer_has_error(&cmd->vk)) {
         hk_sync_merge_rendering(cmd, cs);
         return true;
      }

      if (agx_chip_g17_m5(dev->dev.chip)) {
         cs->tile_resources.primary_bytes =
            MAX2(cs->tile_resources.primary_bytes,
                 render->cr.eot.main.primary_storage_B);
         cs->tile_resources.secondary_bytes =
            MAX2(cs->tile_resources.secondary_bytes,
                 render->cr.eot.main.staging_storage_B);
      }

      if (render->g17p_direct_color_resolve) {
         cs->cr.process_empty_tiles = true;
         render->empty_tiles_other = true;

         if (agx_chip_native_or_g18g(dev->dev.chip)) {
            for (uint32_t i = 0; i < render->color_att_count; ++i) {
               struct hk_image_view *res_view =
                  render->color_att[i].resolve_iview;
               if (!res_view)
                  continue;
               struct hk_image *image =
                  container_of(res_view->vk.image, struct hk_image, vk);
               const uint8_t image_plane = res_view->planes[0].image_plane;
               if (image_plane >= image->plane_count) {
                  cs->fragment_attachments.complete = false;
               } else {
                  const struct hk_image_plane *plane =
                     &image->planes[image_plane];
                  const uint64_t size = plane->layout.size_B;
                  if (!plane->addr || !size)
                     cs->fragment_attachments.complete = false;
                  else
                     hk_drm_attachment_set_add(&cs->fragment_attachments,
                                               plane->addr, size);
               }
            }
         }
      }
   }

   if (zls_changed) {
      VkRenderingAttachmentInfo z_info = {0}, s_info = {0};
      const VkRenderingAttachmentInfo *attach_z = NULL, *attach_s = NULL;
      struct ail_layout *z_layout = NULL, *s_layout = NULL;
      if (render->depth_att.iview && info->pDepthAttachment) {
         render->depth_att.store_op = info->pDepthAttachment->storeOp;
         z_info = *info->pDepthAttachment;
         z_info.loadOp = prev->depth_att.load_op;
         attach_z = &z_info;
         struct hk_image *z_img =
            container_of(render->depth_att.iview->vk.image, struct hk_image, vk);
         z_layout = &z_img->planes[0].layout;
      }
      if (render->stencil_att.iview && info->pStencilAttachment) {
         render->stencil_att.store_op = info->pStencilAttachment->storeOp;
         s_info = *info->pStencilAttachment;
         s_info.loadOp = prev->stencil_att.load_op;
         attach_s = &s_info;
         struct hk_image *s_img = container_of(
            render->stencil_att.iview->vk.image, struct hk_image, vk);
         const unsigned s_plane =
            hk_image_aspects_to_plane(s_img, VK_IMAGE_ASPECT_STENCIL_BIT);
         s_layout = &s_img->planes[s_plane].layout;
      }
      const bool incomplete_render_area = !render->cr.whole_attachments;
      hk_pack_zls_control_final(&render->zls_control_only, z_layout, s_layout,
                                attach_z, attach_s, incomplete_render_area,
                                false);
      hk_pack_zls_control_final(&render->zls_control_last, z_layout, s_layout,
                                attach_z, attach_s, incomplete_render_area,
                                true);
      render->pending_zs_store_mask = 0;
   }

   if (any_resolve) {
      bool has_alias_bit = false;
      for (uint32_t i = 0; i < render->color_att_count; ++i) {
         const struct hk_image_view *res_iview =
            render->color_att[i].resolve_iview;
         if (!res_iview)
            continue;
         const struct vk_image *image = res_iview->vk.image;
         const struct hk_image *hk_img =
            container_of(image, struct hk_image, vk);
         render->att_bloom |= hk_image_att_bloom(image);
         if (hk_img->swapchain_memory)
            continue;
         if (image->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) {
            has_alias_bit = true;
         } else if (image->tiling == VK_IMAGE_TILING_LINEAR ||
                    (image->create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) {
            render->m5_attachments_reach_memory = true;
         }
      }
      if (unlikely(has_alias_bit)) {
         uint32_t alias_gen = 0;
         if (!cmd->sync.has_alias_image_render) {
            alias_gen = p_atomic_read(&dev->buffer_alias_mem_gen);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
         }
         for (uint32_t i = 0; i < render->color_att_count; ++i) {
            const struct hk_image_view *res_iview =
               render->color_att[i].resolve_iview;
            if (!res_iview)
               continue;
            const struct vk_image *image = res_iview->vk.image;
            const struct hk_image *hk_img =
               container_of(image, struct hk_image, vk);
            if (!hk_img->swapchain_memory &&
                (image->create_flags & VK_IMAGE_CREATE_ALIAS_BIT)) {
               if (hk_image_mem_may_alias_buffer(hk_img))
                  render->m5_attachments_reach_memory = true;
               else
                  render->m5_attachments_alias_image = true;
            }
         }
         if (render->m5_attachments_alias_image &&
             !render->m5_attachments_reach_memory &&
             !cmd->sync.has_alias_image_render) {
            cmd->sync.has_alias_image_render = true;
            cmd->sync.buffer_alias_mem_gen = alias_gen;
         }
      }
      if (render->m5_attachments_reach_memory) {
         cs->sync.kind |= HK_SYNC_GFX_MEM;
         cs->sync.alias_image_render = false;
      } else if (render->m5_attachments_alias_image) {
         cs->sync.alias_image_render = true;
      }
   }

   hk_sync_merge_rendering(cmd, cs);
   if (render->g17p_direct_color_resolve) {
      const uint32_t pass_layers = render->cr.layers;
      for (uint32_t i = 0; i < render->color_att_count; ++i) {
         const struct hk_image_view *res_iview =
            render->color_att[i].resolve_iview;
         if (!res_iview)
            continue;
         const uint32_t level = res_iview->vk.base_mip_level;
         hk_sync_pass_footprint(
            cmd, res_iview->vk.image, level, res_iview->vk.base_array_layer,
            res_iview->vk.base_array_layer + MAX2(pass_layers, 1),
            u_minify(res_iview->vk.image->extent.width, level),
            u_minify(res_iview->vk.image->extent.height, level), render->area,
            render->view_mask &&
               render->view_mask != BITFIELD64_MASK(pass_layers),
            false);
      }
   }
   hk_sync_first_render_stream(cmd, cs);

   /* The per-instance state hk_begin_rendering() resets. */
   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = info->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);
   hk_cmd_buffer_dirty_render_pass(cmd);

   if (cmd->state.gfx.descriptors.root.draw.view_index != 0) {
      cmd->state.gfx.descriptors.root.draw.view_index = 0;
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);
   }

   hk_frame_anatomy_note(dev, "pass-merge continue: %ux%u draws_before=%u%s",
                         render->cr.width, render->cr.height, cs->stats.cmds,
                         ordered ? " ordered" : "");
   perf_debug(cmd, "Continuing the previous render pass instance");
   return true;
}

static bool
hk_suspended_attachment_matches(const VkRenderingAttachmentInfo *info,
                                const struct hk_attachment *att)
{
   const bool present = info != NULL && info->imageView != VK_NULL_HANDLE;
   if (present != (att->iview != NULL))
      return false;
   if (!present)
      return true;

   VK_FROM_HANDLE(hk_image_view, iview, info->imageView);
   struct hk_image_view *resolve =
      info->resolveImageView != VK_NULL_HANDLE
         ? hk_image_view_from_handle(info->resolveImageView)
         : NULL;
   return iview == att->iview && info->imageLayout == att->layout &&
          info->storeOp == att->store_op &&
          info->resolveMode == att->resolve_mode &&
          resolve == att->resolve_iview &&
          vk_get_rendering_attachment_flags(info) == att->flags;
}

/* Reopen a suspended render pass instance in the same command buffer when the
 * immediately following instance resumes it (for example vkd3d-proton's
 * speculative tiler suspend/resume closing with an empty RESUMING pass). That
 * restores whole-pass end flags, covered-target load elision, precise ZLS
 * stores, and trailing resolve folding without losing any draws in the
 * resuming half. */
static bool
hk_agx3_resume_suspended_pass(struct hk_cmd_buffer *cmd,
                              const VkRenderingInfo *info)
{
   struct hk_pass_merge_candidate *m = &cmd->suspended_pass;
   struct hk_cs *cs = m->cs;
   const struct hk_rendering_state *prev = &m->render;
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   m->valid = false;

   if (!(info->flags & VK_RENDERING_RESUMING_BIT) || cmd->in_meta ||
       cmd->state.deferred_clear_count || cmd->current_cs.gfx ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx ||
       cmd->state.oq_pending_render || cmd->sync.in_pass ||
       cmd->sync.pending_start_ts.handle ||
       list_is_empty(&cmd->control_streams) ||
       list_last_entry(&cmd->control_streams, struct hk_cs, node) != cs ||
       cmd->sync.next_seq != m->next_seq ||
       cmd->sync.epoch != m->sync_epoch || cmd->current_cs.cs != m->open_cs ||
       (m->open_cs && m->open_cs->current != m->open_cs_current) ||
       cs->current != m->after_current || cs->end != m->end ||
       cs->timestamp.start.handle ||
       memcmp(&info->renderArea, &prev->area, sizeof(info->renderArea)) ||
       info->layerCount != prev->layer_count ||
       info->viewMask != prev->view_mask ||
       info->colorAttachmentCount != prev->color_att_count)
      return false;

   if (!hk_suspended_attachment_matches(info->pDepthAttachment,
                                        &prev->depth_att) ||
       !hk_suspended_attachment_matches(info->pStencilAttachment,
                                        &prev->stencil_att))
      return false;

   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      if (!hk_suspended_attachment_matches(&info->pColorAttachments[i],
                                           &prev->color_att[i]))
         return false;
   }

   cs->current = m->resume_current;
   cs->cr.eot.main = prev->cr.eot.partial;
   cs->cr.bg = prev->cr.bg;
   cs->cr.eot.partial = prev->cr.eot.partial;
   cs->cr.depth = prev->cr.depth;
   cs->cr.stencil = prev->cr.stencil;
   cs->cr.zls_control = prev->cr.zls_control;
   cs->render_pack_elided = 0;
   cs->render_pack_has_full_programs = false;
   cs->render_pack_zls_elided_store = 0;
   cs->g17p_pass_ends = false;
   cmd->current_cs.gfx = cs;

   *render = *prev;
   render->flags = hk_agx3_resumed_render_flags(prev->flags, info->flags);
   render->resumed_in_cb = true;

   cmd->render_pack.tail_open = false;
   if (cmd->render_pack.head && cmd->render_pack.head_stream == cs) {
      cmd->render_pack.head_pass.flags = render->flags;
      cmd->render_pack.head_ended = false;
   }

   hk_sync_merge_rendering(cmd, cs);
   hk_sync_first_render_stream(cmd, cs);

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = info->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);
   hk_cmd_buffer_dirty_render_pass(cmd);

   if (cmd->state.gfx.descriptors.root.draw.view_index != 0) {
      cmd->state.gfx.descriptors.root.draw.view_index = 0;
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);
   }

   perf_debug(cmd, "Resuming suspended render pass instance in-buffer");
   return true;
}

/* Submit-time render packing (hk_render_pack.h): how the command buffer's
 * first render pass instance began and how its last one ended. */

static void
hk_render_pack_att_from_info(struct hk_render_pack_att *out,
                             const VkRenderingAttachmentInfo *info)
{
   memset(out, 0, sizeof(*out));
   if (!info || info->imageView == VK_NULL_HANDLE)
      return;

   VK_FROM_HANDLE(hk_image_view, iview, info->imageView);
   out->iview = iview;
   out->image = iview->vk.image;
   out->load_op = info->loadOp;
   out->store_op = info->storeOp;
   out->layout = info->imageLayout;
   out->resolve_mode = info->resolveMode;
   out->flags = vk_get_rendering_attachment_flags(info);
   out->samples = iview->vk.image->samples;
   out->aliasable = hk_m5_attachment_image_aliasable(iview);
   const VkAttachmentFeedbackLoopInfoEXT *loop = vk_find_struct_const(
      info->pNext, ATTACHMENT_FEEDBACK_LOOP_INFO_EXT);
   out->feedback_loop = loop && loop->feedbackLoopEnable;
}

static void
hk_render_pack_att_from_render(struct hk_render_pack_att *out,
                               const struct hk_attachment *att)
{
   memset(out, 0, sizeof(*out));
   if (!att->iview)
      return;

   out->iview = att->iview;
   out->image = att->iview->vk.image;
   out->load_op = att->load_op;
   out->store_op = att->store_op;
   out->layout = att->layout;
   out->resolve_mode = att->resolve_mode;
   out->flags = att->flags;
   out->samples = att->iview->vk.image->samples;
   out->aliasable = hk_m5_attachment_image_aliasable(att->iview);
}

static bool
hk_render_pack_names(const struct hk_render_pack_pass *pass,
                     const struct vk_image *image)
{
   for (unsigned s = 0; s < HK_RENDER_PACK_SLOTS; ++s) {
      if (pass->att[s].image == image)
         return true;
   }
   return false;
}

static bool
hk_render_pack_aliases_va(const struct hk_render_pack_pass *pass,
                          const struct vk_image *image)
{
   const struct hk_image *img = container_of(image, struct hk_image, vk);
   for (unsigned s = 0; s < HK_RENDER_PACK_SLOTS; ++s) {
      if (!pass->att[s].image)
         continue;
      if (hk_images_va_overlap(
             container_of(pass->att[s].image, struct hk_image, vk), img))
         return true;
   }
   return false;
}

static bool
hk_render_pack_names_or_aliases(const struct hk_render_pack_pass *pass,
                                const struct vk_image *image)
{
   if (hk_render_pack_names(pass, image))
      return true;
   if (image->create_flags &
       (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
      return hk_render_pack_aliases_va(pass, image);
   return false;
}

static unsigned
hk_render_pack_samples(const struct hk_render_pack_pass *pass)
{
   unsigned samples = 1;
   for (unsigned s = 0; s < HK_RENDER_PACK_SLOTS; ++s)
      samples = MAX2(samples, pass->att[s].samples);
   return samples;
}

/* The class of a dependency recorded beside a command buffer's first or
 * last render pass instance, for submit-time render packing: as
 * hk_m5_pass_merge_classify() classifies one between two instances of one
 * command buffer, but for layout transitions of the attachments themselves.
 *
 * Borealis performs no work for a layout transition: one that needs any
 * (metadata initialization, decompression, a transition the driver records
 * as work, brl_sync_transition_begin()) records it as a stream, and a
 * command buffer with a stream beside the instance has no head or tail. So
 * where a head or tail survives, a transition between the two instances
 * left the attachment's memory as the first instance stored it, which the
 * second, loading it in the same layout (hk_render_pack_continues()), reads
 * unchanged: in one tile pass it reads the same bytes from tile memory.
 * vkd3d-proton records such a transition after every render pass and its
 * inverse before the next (render-target layout decay). A multisampled
 * instance still ends at a transition, as in one command buffer, and so does
 * an ownership transfer or a transition of an image that may alias.
 *
 * `pass` is the instance beside the dependency (the tail's), or NULL before
 * the first instance begins (the head's): the head remembers the
 * transitioned images in e->transitions until its attachments are known. */
static uint8_t
hk_render_pack_classify(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info,
                        const struct hk_render_pack_pass *pass,
                        struct hk_render_pack_edges *e, bool *msaa_end,
                        bool *non_local_src, bool *att_available,
                        const char **why)
{
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   const bool msaa = pass && hk_render_pack_samples(pass) > 1;
   uint8_t dep = HK_M5_MERGE_DEP_LOCAL;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      *non_local_src |=
         hk_m5_pass_merge_non_local_src(b->srcStageMask, b->dstStageMask);
      if (hk_m5_barrier_makes_att_visible(b->srcStageMask, b->srcAccessMask))
         *att_available = true;
      const uint8_t d = hk_m5_pass_merge_dependency(b->srcStageMask,
                                                    b->dstStageMask,
                                                    b->dstAccessMask, false,
                                                    false);
      dep = MAX2(dep, d);
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      const bool transfer = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex;
      *non_local_src |=
         hk_m5_pass_merge_non_local_src(b->srcStageMask, b->dstStageMask);
      if (hk_m5_barrier_makes_att_visible(b->srcStageMask, b->srcAccessMask))
         *att_available = true;
      const uint8_t d = hk_m5_pass_merge_dependency(b->srcStageMask,
                                                    b->dstStageMask,
                                                    b->dstAccessMask, true,
                                                    transfer);
      if (d == HK_M5_MERGE_DEP_END)
         *why = "buffer ownership transfer";
      dep = MAX2(dep, d);
      *msaa_end |= transfer;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(vk_image, image, b->image);
      const bool transfer = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex;
      const bool transition = b->oldLayout != b->newLayout || transfer;
      const bool alias_bit = (image->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0;
      const bool undef_alias = alias_bit && b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED;
      const bool transparent =
         transition && !transfer && hk_pass_merge_layout_proof_supported(chip) &&
         !(image->create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
         (!undef_alias || !pass || !hk_render_pack_aliases_va(pass, image));
      *non_local_src |=
         hk_m5_pass_merge_non_local_src(b->srcStageMask, b->dstStageMask);
      if (hk_m5_barrier_makes_att_visible(b->srcStageMask, b->srcAccessMask))
         *att_available = true;
      const uint8_t d = hk_m5_pass_merge_dependency(b->srcStageMask,
                                                    b->dstStageMask,
                                                    b->dstAccessMask, false,
                                                    transition && !transparent);
      if (d == HK_M5_MERGE_DEP_END)
         *why = transfer ? "image ownership transfer"
                         : "transition of an image that may alias";
      dep = MAX2(dep, d);
      if (transition && !transparent) {
         *msaa_end = true;
      } else if (transparent && pass) {
         if (msaa && hk_render_pack_names_or_aliases(pass, image)) {
            dep = HK_M5_MERGE_DEP_END;
            *why = "multisampled attachment transition";
         }
      } else if (transparent) {
         /* Remember transitioned images until the head instance's attachments
          * are known (hk_render_pack_begin()): needed for MSAA and for
          * UNDEFINED transitions on ALIAS_BIT images. */
         hk_render_pack_note_image_unique(
            e->transitions, &e->transition_count, ARRAY_SIZE(e->transitions),
            &e->transitions_overflow, &e->head_undef_alias_mask,
            &e->head_undef_alias_overflow, undef_alias, image);
      }
   }
   return dep;
}

/* Whether the command buffer so far contains only clean API compute CDM
 * streams before its first render pass (which merge_control_streams may later
 * coalesce into one pre-render CDM stream). */
static bool
hk_render_pack_leading_buf_compute(const struct hk_cmd_buffer *cmd)
{
   if (cmd->current_cs.gfx || cmd->current_cs.pre_gfx ||
       cmd->current_cs.post_gfx)
      return false;
   if (list_is_empty(&cmd->control_streams))
      return false;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type != HK_CS_CDM || cs->render_pack_compute_internal ||
          cs->stats.calls == 0)
         return false;
   }
   if (cmd->current_cs.cs &&
       cmd->current_cs.cs !=
          list_last_entry(&cmd->control_streams, struct hk_cs, node))
      return false;
   return true;
}

/* A pipeline barrier beside the command buffer's first (head) or last (tail)
 * render pass instance. */
void
hk_render_pack_note_barrier(struct hk_cmd_buffer *cmd,
                            const VkDependencyInfo *info)
{
   struct hk_render_pack_edges *e = &cmd->render_pack;
   if (e->head_open) {
      if (!list_is_empty(&cmd->control_streams) &&
          !hk_render_pack_leading_buf_compute(cmd)) {
         e->head_open = false;
         e->head_why = "stream";
      } else {
         bool att_avail = false;
         const uint8_t d = hk_render_pack_classify(cmd, info, NULL, e,
                                                   &e->head_msaa_end,
                                                   &e->head_non_local_src,
                                                   &att_avail, &e->head_why);
         e->head_att_available |= att_avail;
         if (d == HK_M5_MERGE_DEP_ORDERED) {
            if (e->head_dep < HK_M5_MERGE_DEP_ORDERED)
               e->head_att_not_visible = !e->head_att_available;
            else if (e->head_att_available)
               e->head_att_not_visible = false;
         } else if (e->head_att_available &&
                    e->head_dep == HK_M5_MERGE_DEP_ORDERED) {
            e->head_att_not_visible = false;
         }
         e->head_dep = MAX2(e->head_dep, d);
      }
   }
   if (e->tail_open) {
      bool msaa_end = false;
      bool att_avail = false;
      const char *why = "barrier";
      const uint8_t d = hk_render_pack_classify(cmd, info, &e->tail_pass, e,
                                                &msaa_end,
                                                &e->tail_non_local_src,
                                                &att_avail, &why);
      e->tail_att_available |= att_avail;
      if (d == HK_M5_MERGE_DEP_ORDERED) {
         if (e->tail_dep < HK_M5_MERGE_DEP_ORDERED)
            e->tail_att_not_visible = !e->tail_att_available;
         else if (e->tail_att_available)
            e->tail_att_not_visible = false;
      } else if (e->tail_att_available &&
                 e->tail_dep == HK_M5_MERGE_DEP_ORDERED) {
         e->tail_att_not_visible = false;
      }
      e->tail_dep = MAX2(e->tail_dep, d);
      if (msaa_end && e->tail_msaa)
         why = "multisampled transition";
      if ((msaa_end && e->tail_msaa) || e->tail_dep == HK_M5_MERGE_DEP_END) {
         e->tail_open = false;
         e->tail_why = why;
      }
   }
}

/* The barrier was recorded: what it changed is part of the edges. */
void
hk_render_pack_barrier_done(struct hk_cmd_buffer *cmd)
{
   struct hk_render_pack_edges *e = &cmd->render_pack;
   if (e->head_open)
      e->head_epoch = cmd->sync.epoch;
   if (e->tail_open)
      e->tail_epoch = cmd->sync.epoch;
}

/* Nothing but pipeline barriers (and optionally a single clean buffer-only API
 * compute stream) since vkBeginCommandBuffer. Returns NULL or what was. */
static const char *
hk_render_pack_head_refusal(const struct hk_cmd_buffer *cmd)
{
   const struct hk_render_pack_edges *e = &cmd->render_pack;
   if (cmd->in_meta || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return "meta or secondary";
   const bool has_buf_cs = hk_render_pack_leading_buf_compute(cmd);
   if (!has_buf_cs) {
      if (!list_is_empty(&cmd->control_streams) || cmd->sync.next_seq ||
          cmd->current_cs.cs || cmd->current_cs.gfx ||
          cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx)
         return "stream";
   }
   if (cmd->sync.epoch != e->head_epoch)
      return "dependency";
   if (cmd->state.deferred_clear_count || cmd->sync.pending_start_ts.handle ||
       cmd->sync.stamp_copy_count || cmd->state.uses_events ||
       cmd->state.oq_pending_render || cmd->sync.in_pass)
      return "state";
   return NULL;
}

static void
hk_render_pack_pass_from_render(struct hk_render_pack_pass *p,
                                const struct hk_rendering_state *render)
{
   memset(p, 0, sizeof(*p));
   for (unsigned i = 0; i < render->color_att_count; ++i)
      hk_render_pack_att_from_render(&p->att[i], &render->color_att[i]);
   hk_render_pack_att_from_render(&p->att[HK_RENDER_PACK_DEPTH],
                                  &render->depth_att);
   hk_render_pack_att_from_render(&p->att[HK_RENDER_PACK_STENCIL],
                                  &render->stencil_att);
   p->area = render->area;
   p->layer_count = render->layer_count;
   p->view_mask = render->view_mask;
   p->flags = render->flags;
   p->color_count = render->color_att_count;
}

/* A render pass instance begins: the first one of the command buffer may be
 * its head, and the tail closes (the instance's end opens it again). */
static void
hk_render_pack_begin(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info)
{
   struct hk_render_pack_edges *e = &cmd->render_pack;
   e->tail_open = false;
   if (e->empty_resume || e->empty_suspend) {
      e->empty_resume = false;
      e->empty_suspend = false;
   }
   if (likely(!e->head_open))
      return;
   e->head_open = false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const char *barrier_why = e->head_why;
   const char *why = hk_render_pack_head_refusal(cmd);
   e->head_why = why;
   if (why) {
      hk_frame_anatomy_note(dev, "pass-merge render pack: no head: %s", why);
      return;
   }

   struct hk_render_pack_pass *p = &e->head_pass;
   memset(p, 0, sizeof(*p));
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i)
      hk_render_pack_att_from_info(&p->att[i], &info->pColorAttachments[i]);
   hk_render_pack_att_from_info(&p->att[HK_RENDER_PACK_DEPTH],
                                info->pDepthAttachment);
   hk_render_pack_att_from_info(&p->att[HK_RENDER_PACK_STENCIL],
                                info->pStencilAttachment);
   p->area = info->renderArea;
   p->layer_count = info->layerCount;
   p->view_mask = info->viewMask;
   p->flags = info->flags;
   p->color_count = info->colorAttachmentCount;
   p->layout_proof = hk_m5_attachments_exclude_descriptors(cmd, info);

   /* A multisampled instance ends at a transition of an attachment, or at
    * any the head could not take as transparent. An UNDEFINED transition of
    * an ALIAS_BIT image ends the head if its VA overlaps an attachment. */
   uint8_t dep = e->head_dep;
   if (dep == HK_M5_MERGE_DEP_END)
      why = barrier_why ? barrier_why : "barrier";
   if (dep != HK_M5_MERGE_DEP_END &&
       (e->head_undef_alias_overflow || e->head_undef_alias_mask)) {
      bool aliased = e->head_undef_alias_overflow;
      for (unsigned t = 0; !aliased && t < e->transition_count; ++t) {
         if (e->head_undef_alias_mask & BITFIELD_BIT(t))
            aliased |= hk_render_pack_aliases_va(p, e->transitions[t]);
      }
      if (aliased) {
         dep = HK_M5_MERGE_DEP_END;
         why = "transition of an image that may alias";
      }
   }
   if (dep != HK_M5_MERGE_DEP_END && hk_render_pack_samples(p) > 1) {
      bool transitioned = e->head_msaa_end || e->transitions_overflow;
      for (unsigned t = 0; t < e->transition_count; ++t)
         transitioned |= hk_render_pack_names_or_aliases(p, e->transitions[t]);
      if (transitioned) {
         dep = HK_M5_MERGE_DEP_END;
         why = "multisampled transition";
      }
   }

   e->head_dep = dep;
   e->head = dep != HK_M5_MERGE_DEP_END;
   e->head_stream = NULL;
   e->head_ended = false;
   if (!e->head) {
      e->head_why = why;
      hk_frame_anatomy_note(dev, "pass-merge render pack: no head: %s", why);
   }
}

/* A render pass instance ended in `cs` as a continuation candidate or not
 * (`refusal`): the command buffer's tail opens or stays closed. */
static void
hk_render_pack_end(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                   const struct hk_rendering_state *render,
                   const char *refusal)
{
   struct hk_render_pack_edges *e = &cmd->render_pack;
   e->tail_why = refusal;
   e->tail_open = !refusal;
   if (refusal)
      return;

   hk_render_pack_pass_from_render(&e->tail_pass, render);
   e->tail_msaa = hk_render_pack_samples(&e->tail_pass) > 1;
   /* An ordered dependency recorded before an earlier continuation of the
    * stream counts for a later one too (hk_m5_pass_merge_begin()). */
   e->tail_dep = cs->m5_ordered ? HK_M5_MERGE_DEP_ORDERED
                                : HK_M5_MERGE_DEP_LOCAL;
   e->tail_non_local_src = cs->m5_non_local_src;
   e->tail_att_available = cs->m5_ordered || cs->m5_att_available;
   e->tail_att_not_visible = false;
   e->tail_stream = cs;
   e->tail_seq = cs->sync.seq;
   e->tail_current = cs->current;
   e->tail_end = cs->end;
   e->tail_next_seq = cmd->sync.next_seq;
   e->tail_epoch = cmd->sync.epoch;
}

/* Nothing but pipeline barriers since the tail opened. Returns NULL or what
 * was recorded. */
static const char *
hk_render_pack_tail_moved(const struct hk_cmd_buffer *cmd,
                          const struct hk_cs *cs)
{
   const struct hk_render_pack_edges *e = &cmd->render_pack;
   if (e->tail_stream != cs || e->tail_seq != cs->sync.seq)
      return "later stream";
   if (cmd->in_meta || cmd->state.deferred_clear_count ||
       cmd->current_cs.cs || cmd->current_cs.gfx || cmd->current_cs.pre_gfx ||
       cmd->current_cs.post_gfx || cmd->state.oq_pending_render ||
       cmd->sync.in_pass || cmd->sync.pending_start_ts.handle)
      return "state";
   if (cmd->sync.next_seq != e->tail_next_seq ||
       cmd->sync.epoch != e->tail_epoch)
      return "dependency";
   /* A fragment-end timestamp rides on the merged render's fragment-end stamp
    * (latching no earlier than this member), matching
    * hk_render_pack_member_refusal_streams() and hk_render_pack_add();
    * hk_render_pack_stamps_compatible() enforces slot uniqueness and
    * monotonicity across the run. */
   if (cs->current != e->tail_current || cs->end != e->tail_end ||
       cs->timestamp.start.handle)
      return "stream";
   return NULL;
}

/* vkEndCommandBuffer, after every stream is final: what a submission needs
 * to pack this command buffer with its neighbours. */
void
hk_render_pack_end_cmd(struct hk_cmd_buffer *cmd)
{
   struct hk_render_pack_edges *e = &cmd->render_pack;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool tail_open = e->tail_open;
   e->head_open = false;
   e->tail_open = false;
   e->tail = false;
   e->terminate = NULL;
   e->linked = 0;

   if (!agx_chip_native_or_m5(dev->dev.chip) ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      e->head = false;
      e->empty_resume = false;
      e->empty_suspend = false;
      return;
   }

   const struct hk_cs *cs = hk_render_pack_find_vdm(cmd, NULL, NULL);
   if (!cs) {
      e->head = false;
      if (!list_is_empty(&cmd->control_streams) ||
          cmd->state.deferred_clear_count) {
         e->empty_resume = false;
         e->empty_suspend = false;
      }
      return;
   }
   e->empty_resume = false;
   e->empty_suspend = false;

   /* The head instance must have begun this very stream. */
   if (e->head && (!e->head_ended || e->head_stream != cs ||
                   e->head_seq != cs->sync.seq)) {
      e->head = false;
      e->head_why = "head stream";
   }

   /* The terminate record hk_cmd_buffer_end_graphics() wrote last, with room
    * for a stream link in the stream's chunk (HK_CS_SPACE_PADDING keeps more
    * than that past every record). */
   struct agx_vdm_stream_terminate_core terminate;
   if (agx_vdm_stream_terminate_core_pack(dev->dev.chip, &terminate)) {
      uint8_t *at = (uint8_t *)cs->current - terminate.length;
      if ((uint8_t *)cs->end - at >= AGX_VDM_STREAM_LINK_CORE_LENGTH &&
          !memcmp(at, terminate.bytes, terminate.length))
         e->terminate = at;
   }

   const char *why = !tail_open ? (e->tail_why ? e->tail_why : "candidate")
                                : hk_render_pack_tail_moved(cmd, cs);
   if (why) {
      e->tail_why = why;
      hk_frame_anatomy_note(dev, "pass-merge render pack: no tail: %s", why);
      return;
   }
   e->tail = true;
}

bool
hk_agx3_decompress_image_level(struct hk_cmd_buffer *cmd,
                               const struct hk_image *image, unsigned plane,
                               unsigned level, unsigned layer,
                               uint32_t layer_count, bool reset_only,
                               unsigned barrier)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   assert(plane < image->plane_count);
   struct ail_layout *layout = (struct ail_layout *)&image->planes[plane].layout;
   if (!hk_g17p_decompress_image_type_supported(image->vk.image_type) ||
       !ail_is_level_logically_compressed(layout, level))
      return false;

   const uint64_t base = hk_image_base_address(image, plane);
   if (!base)
      return false;

   const uint16_t width_tl = ail_metadata_width_tl(layout, level);
   const uint16_t height_tl = ail_metadata_height_tl(layout, level);
   const uint64_t metadata =
      base + layout->metadata_offset_B +
      layout->level_offsets_compressed_B[level] +
      ((uint64_t)layer * layout->compression_layer_stride_B);
   const uint64_t tile_uncompressed = ail_tile_mode_uncompressed(layout->format);

   if (reset_only) {
      libagx_reset_compression_metadata(
         cmd, agx_3d(width_tl, height_tl, layer_count), barrier, metadata,
         tile_uncompressed, layout->compression_layer_stride_B / 8, width_tl,
         height_tl, hk_compression_metadata_is_dense(width_tl, height_tl));
      return true;
   }

   uint32_t pack_mode;
   const enum agx_channels channels = ail_pixel_format[layout->format].channels;
   if (layout->tiling != AIL_TILING_GPU || !dev->samplers.table.bo ||
       (layout->sample_count_sa != 1 && layout->sample_count_sa != 2 &&
        layout->sample_count_sa != 4) ||
       !hk_g17p_decompress_pack_mode(channels, &pack_mode))
      return false;

   const bool msaa = layout->sample_count_sa > 1;
   const bool layered = layer_count > 1;
   const unsigned desc_gen = agx_chip_descriptor_generation(dev->dev.chip);
   struct AGX_TEXTURE cfg = {
      AGX_TEXTURE_header,
      .dimension = msaa
                      ? (layered ? AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED
                                 : AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED)
                      : (layered ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                                 : AGX_TEXTURE_DIMENSION_2D),
      .layout = AGX_LAYOUT_GPU,
      .channels = channels,
      .address = base + ail_get_layer_offset_B(layout, layer),
      .first_level = level,
      .last_level = level,
      .unk_mipmapped = layout->levels > 1,
      .compressed = true,
      .extended = true,
      .acceleration_buffer =
         base + layout->metadata_offset_B +
         ((uint64_t)layer * layout->compression_layer_stride_B),
      .page_aligned_layers = layout->page_aligned_layers,
   };
   cfg.width = layout->width_px;
   cfg.height = layout->height_px;
   cfg.depth = layered ? layer_count : 1;
   hk_agx3_decompress_texture_format(desc_gen, channels, &cfg);
   if (msaa)
      cfg.samples = agx_translate_sample_count(layout->sample_count_sa);

   struct hk_native_texture_descriptor tex_desc;
   if (!hk_pack_native_texture(desc_gen, &tex_desc, &cfg))
      return false;

   const uint64_t desc_va =
      hk_pool_upload(cmd, &tex_desc, sizeof(tex_desc.opaque), 64);
   if (!desc_va)
      return false;

   const struct ail_tile tile = layout->tilesize_el[level];
   const uint32_t level_width_px = u_minify(layout->width_px, level);
   const uint32_t level_height_px = u_minify(layout->height_px, level);
   struct agx_grid grid = agx_3d(width_tl * 32, height_tl, layer_count);

   libagx_agx3_decompress(
      cmd, grid, barrier, desc_va, dev->samplers.table.bo->va->addr, metadata,
      base + ail_get_layer_level_B(layout, layer, level), tile_uncompressed,
      layout->layer_stride_B, layout->compression_layer_stride_B / 8,
      align(level_width_px, tile.width_el), level_width_px, level_height_px,
      width_tl, height_tl, tile.width_el, tile.height_el,
      ail_metadata_tile(layout).height_el, 0, pack_mode,
      util_logbase2(layout->sample_count_sa), layered ? 1 : 0);
   return true;
}

static bool
hk_agx3_decompress_attachment(struct hk_cmd_buffer *cmd,
                              const struct hk_rendering_state *render,
                              const struct hk_image *image,
                              unsigned image_plane,
                              unsigned level, unsigned layer,
                              uint32_t layer_count,
                              VkAttachmentLoadOp load_op,
                              VkRenderingFlags rendering_flags,
                              bool incomplete_render_area)
{
   assert(image_plane < image->plane_count);

   /* A resumed dynamic render pass preserves pixels rendered by the suspended
    * pass even when loadOp is CLEAR/DONT_CARE, and a sparse multiview mask
    * leaves untouched layers live, so never drop existing tiles in those cases. */
   const bool sparse_view_mask =
      render->view_mask &&
      render->view_mask != BITFIELD64_MASK(layer_count);
   const bool discard =
      !incomplete_render_area && !sparse_view_mask &&
      !(rendering_flags & VK_RENDERING_RESUMING_BIT) &&
      u_minify(image->vk.extent.width, level) == render->cr.width &&
      u_minify(image->vk.extent.height, level) == render->cr.height &&
      (load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
       load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
   return hk_agx3_decompress_image_level(
      cmd, image, image_plane, level, layer, layer_count, discard,
      AGX_BARRIER_ALL | AGX_PREGFX);
}

/* A 2D block store resolves four tile samples through the destination
 * PBE. A partial render still needs a multisample store to the source for
 * reload, and a subrect resolve must preserve destination pixels outside it.
 */
static uint8_t
hk_agx2_color_resolve_mask(const struct hk_device *dev,
                           const struct hk_rendering_state *render)
{
   if (agx_chip_isa_encoding(dev->dev.chip) != AGX_ISA_ENCODING_AGX2 ||
       agx_chip_command_stream_generation(dev->dev.chip) != AGX_CS_GENERATION_AGX2 ||
       !render->cr.whole_attachments || render->cr.layers != 1 ||
       render->view_mask || render->tilebuffer.nr_samples != 4 ||
       (render->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      return 0;

   uint8_t mask = 0;
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const struct hk_attachment *att = &render->color_att[i];
      const struct hk_image_view *dst = att->resolve_iview;
      enum pipe_format format = render->tilebuffer.logical_format[i];
      if (att->iview && dst && !render->tilebuffer.spilled[i] &&
          att->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
          att->resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT &&
          att->iview->vk.image->samples == VK_SAMPLE_COUNT_4_BIT &&
          (format == PIPE_FORMAT_R8G8B8A8_UNORM ||
           format == PIPE_FORMAT_R16G16B16A16_FLOAT) &&
          dst->vk.view_type == VK_IMAGE_VIEW_TYPE_2D &&
          vk_format_to_pipe_format(dst->vk.format) == format &&
          dst->planes[0].eot_pbe_valid)
         mask |= BITFIELD_BIT(i);
   }
   return mask;
}

static void
hk_begin_rendering(VkCommandBuffer commandBuffer,
                   const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (unlikely(cmd->suspended_pass.valid) &&
       hk_agx3_resume_suspended_pass(cmd, pRenderingInfo))
      return;

   hk_render_pack_begin(cmd, pRenderingInfo);

   if (unlikely(cmd->pass_merge.valid) &&
       hk_m5_pass_merge_begin(cmd, pRenderingInfo))
      return;

   memset(render, 0, sizeof(*render));

   hk_sync_begin_rendering(
      cmd, pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT);

   render->flags = pRenderingInfo->flags;
   /* The preceding suspended instance may have written storage memory. */
   render->barrier_shader_writes =
      (pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT) != 0;
   render->area = pRenderingInfo->renderArea;
   render->view_mask = pRenderingInfo->viewMask;
   render->layer_count = pRenderingInfo->layerCount;
   render->tilebuffer.nr_samples = 0;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   render->color_att_count = pRenderingInfo->colorAttachmentCount;
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      hk_attachment_init(&render->color_att[i],
                         &pRenderingInfo->pColorAttachments[i]);
   }

   hk_attachment_init(&render->depth_att, pRenderingInfo->pDepthAttachment);
   hk_attachment_init(&render->stencil_att, pRenderingInfo->pStencilAttachment);

   /* vkd3d-proton renders without attachments at the Vulkan maximum, layers
    * included, which cannot fit in a tiler allocation. Nothing is stored per
    * layer, so one hardware layer serves all of them (unless a fragment shader
    * on !layer_as_varying hardware reads gl_Layer, handled at draw flush). */
   bool no_attachments = !render->view_mask && !render->depth_att.iview &&
                         !render->stencil_att.iview;
   for (uint32_t i = 0; i < render->color_att_count; i++)
      no_attachments &= !render->color_att[i].iview;
   render->no_attachments = no_attachments;
   if (cmd->state.gfx.descriptors.root.draw.no_attachments != no_attachments) {
      cmd->state.gfx.descriptors.root.draw.no_attachments = no_attachments;
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);
   }

   if (unlikely(dev->frame_anatomy)) {
      /* Frame anatomy profiler: compression state of each colour target. */
      for (uint32_t i = 0; i < render->color_att_count; i++) {
         const struct hk_image_view *view = render->color_att[i].iview;
         if (!view)
            continue;
         const struct hk_image *image =
            container_of(view->vk.image, struct hk_image, vk);
         if (image->planes[view->planes[0].image_plane].layout.compressed)
            render->cr.color_compressed_mask |= BITFIELD_BIT(i);
      }
   }

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      hk_merge_render_iview(render, render->color_att[i].iview, false);
   }

   hk_merge_render_iview(
      render, render->depth_att.iview ?: render->stencil_att.iview, true);

   /* Keep LOAD dependencies even for whole tiles: an earlier attachment
    * clear may have run on compute, and a draw need not touch every sample. */
   const bool preserve_layers =
      render->view_mask && render->view_mask != BITFIELD64_MASK(layer_count);
   const uint32_t footprint_layers = MAX2(layer_count, 1);
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      const struct hk_attachment *att = &render->color_att[i];
      hk_note_render_footprint(cmd, att->iview, render->area, footprint_layers,
                               preserve_layers,
                               att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
      hk_note_render_footprint(cmd, att->resolve_iview, render->area,
                               footprint_layers, preserve_layers, false);
   }

   const struct hk_attachment *depth = &render->depth_att;
   const struct hk_attachment *stencil = &render->stencil_att;
   hk_note_render_footprint(cmd, depth->iview, render->area, footprint_layers,
                            preserve_layers,
                            depth->load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
   hk_note_render_footprint(cmd, stencil->iview, render->area, footprint_layers,
                            preserve_layers,
                            stencil->load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
   hk_sync_pass_footprints_done(cmd);

   /* Infer for attachmentless. samples is inferred at draw-time. */
   render->cr.width =
      MAX2(render->cr.width, render->area.offset.x + render->area.extent.width);

   render->cr.height = MAX2(render->cr.height,
                            render->area.offset.y + render->area.extent.height);

   /* On G17P, zero dimensions are the native inactive-ZLS encoding.  Keep
    * them zero for attachmentless and colour-only rendering; every control
    * stream, including a partial stream, inherits that state from render. */
   if (!render->cr.zls_width && !agx_chip_native_or_m5(dev->dev.chip)) {
      render->cr.zls_width = render->cr.width;
      render->cr.zls_height = render->cr.height;
   }

   render->cr.layers = layer_count;

   /* A G17P multisample tilebuffer wider than eight bytes per sample only
    * keeps a tile's whole sample where colour-writing geometry covered that
    * tile; see AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE. A load-op clear
    * gets that guarantee from the full-area clear draw emitted below, so it
    * stays in the tilebuffer. A reloaded attachment cannot: the background
    * reload is itself the truncating program, and nothing else rewrites the
    * tiles the application does not draw to. (A draw that writes nothing, or
    * blends the reloaded value back, does not help on M4 Pro: the tile it
    * reads is already truncated.) Multiview has a second, separate defect that
    * the clear draw does not cover either. Those two spill, except a reload
    * where the defect does not reach it (M4 Pro at 2x). */
   bool g17p_wide_ms_to_memory = false;
   if (agx_chip_uncovered_tile_ms_defect(dev->dev.chip) &&
       render->tilebuffer.nr_samples > 1) {
      g17p_wide_ms_to_memory = render->view_mask != 0;

      const bool reload_spills = agx_chip_uncovered_tile_ms_reload_defect(
         dev->dev.chip, dev->dev.params.chip_id, render->tilebuffer.nr_samples);
      for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
         const VkRenderingAttachmentInfo *att =
            &pRenderingInfo->pColorAttachments[i];

         g17p_wide_ms_to_memory |= reload_spills &&
                                   att->imageView != VK_NULL_HANDLE &&
                                   att->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
                                   is_attachment_stored(att);
      }
   }
   render->tilebuffer = hk_tilebuffer_layout(
      dev, &render->color_att[0].vk_format, sizeof(render->color_att[0]),
      render->color_att_count, render->tilebuffer.nr_samples,
      !agx_chip_agx3_path(dev->dev.chip) ||
         !hk_agx3_g17p_single_layer_rendering(render->view_mask, layer_count),
      g17p_wide_ms_to_memory, hk_resident_attachments(dev, render));

   const bool suspending_or_resuming =
      (render->flags & (VK_RENDERING_SUSPENDING_BIT |
                        VK_RENDERING_RESUMING_BIT)) != 0;
   if (agx_chip_uncovered_tile_ms_defect(dev->dev.chip) &&
       render->tilebuffer.nr_samples > 1 && !suspending_or_resuming &&
       render->tilebuffer.sample_size_B >
          AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE) {
      uint8_t clear_mask = 0;
      for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
         const VkRenderingAttachmentInfo *att =
            &pRenderingInfo->pColorAttachments[i];
         if (att->imageView != VK_NULL_HANDLE &&
             att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
             is_attachment_stored(att))
            clear_mask |= BITFIELD_BIT(i);
      }
      if (clear_mask) {
         struct agx_tilebuffer_layout cand = render->tilebuffer;
         if (agx_tilebuffer_pack_first_if_fits(
                &cand, clear_mask,
                AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE) &&
             hk_agx3_g17p_rt0_tile_layout_supported(&cand)) {
            render->tilebuffer = cand;
         }
      }
   }

   if (agx_chip_native_or_m5(dev->dev.chip))
      render->g17p_rt0_layout_supported =
         hk_agx3_g17p_rt0_tile_layout_supported(&render->tilebuffer);

   if (agx_chip_native_agx3(dev->dev.chip) &&
       !render->g17p_rt0_layout_supported) {
      mesa_loge_once("G17P tilebuffer layout refused: attachments=%u "
                     "samples=%u sample_size=%u tile_size=%u",
                     render->color_att_count, render->tilebuffer.nr_samples,
                     render->tilebuffer.sample_size_B,
                     render->tilebuffer.tile_size);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   hk_cmd_buffer_dirty_render_pass(cmd);

   /* Determine whether the render area is complete, enabling us to use a
    * fast-clear.
    *
    * TODO: If it is incomplete but tile aligned, it should be possibly to fast
    * clear with the appropriate settings. This is critical for performance.
    */
   bool incomplete_render_area =
      render->area.offset.x > 0 || render->area.offset.y > 0 ||
      render->area.extent.width < render->cr.width ||
      render->area.extent.height < render->cr.height ||
      (render->view_mask &&
       render->view_mask != BITFIELD64_MASK(render->cr.layers));

   render->cr.whole_attachments = !incomplete_render_area;
   for (unsigned i = 0; i < render->color_att_count + 2; ++i) {
      const struct hk_attachment *att =
         i < render->color_att_count ? &render->color_att[i]
         : i == render->color_att_count ? &render->depth_att
                                        : &render->stencil_att;
      const struct hk_image_view *views[] = {att->iview, att->resolve_iview};
      for (unsigned v = 0; v < ARRAY_SIZE(views); ++v) {
         if (!views[v])
            continue;
         const unsigned level = views[v]->vk.base_mip_level;
         if (u_minify(views[v]->vk.image->extent.width, level) !=
                render->cr.width ||
             u_minify(views[v]->vk.image->extent.height, level) !=
                render->cr.height)
            render->cr.whole_attachments = false;
      }
   }

   render->agx2_resolve_mask = hk_agx2_color_resolve_mask(dev, render);

   perf_debug(cmd, "Rendering %ux%ux%u@%u %s%s", render->cr.width,
              render->cr.height, render->cr.layers,
              render->tilebuffer.nr_samples,
              render->view_mask ? " multiview" : "",
              incomplete_render_area ? " incomplete" : "");

   struct hk_g17p_bg_eot_cache_entry *bg_eot_cache =
      hk_g17p_bg_eot_cache_get(cmd, pRenderingInfo,
                               incomplete_render_area);

   if (likely(bg_eot_cache && bg_eot_cache->valid_variants == 0xfu &&
              !dev->frame_anatomy)) {
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      render->cr.bg.main = bg_eot_cache->program[0];
      render->cr.bg.partial = bg_eot_cache->program[1];
      render->cr.eot.main = bg_eot_cache->program[2];
      render->cr.eot.partial = bg_eot_cache->program[3];
      render->g17p_direct_color_resolve |=
         bg_eot_cache->direct_color_resolve_variants != 0;
   } else {
      render->cr.bg.main = hk_build_bg_eot(cmd, pRenderingInfo, false, false,
                                           incomplete_render_area, bg_eot_cache);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      render->cr.bg.partial =
         hk_build_bg_eot(cmd, pRenderingInfo, false, true,
                         incomplete_render_area, bg_eot_cache);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      render->cr.eot.main =
         hk_build_bg_eot(cmd, pRenderingInfo, true, false,
                         incomplete_render_area, bg_eot_cache);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      render->cr.eot.partial =
         hk_build_bg_eot(cmd, pRenderingInfo, true, true,
                         incomplete_render_area, bg_eot_cache);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
   }

   render->cr.isp_bgobjvals = 0x300;

   const VkRenderingAttachmentInfo *attach_z = pRenderingInfo->pDepthAttachment;
   const VkRenderingAttachmentInfo *attach_s =
      pRenderingInfo->pStencilAttachment;

   struct ail_layout *z_layout = NULL, *s_layout = NULL;

   if (attach_z != NULL && attach_z != VK_NULL_HANDLE && attach_z->imageView) {
      struct hk_image_view *view = render->depth_att.iview;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      z_layout = &image->planes[0].layout;

      unsigned level = view->vk.base_mip_level;
      unsigned first_layer = view->vk.base_array_layer;

      const struct util_format_description *desc =
         util_format_description(hk_format_to_pipe_format(view->vk.format));

      assert(desc->format == PIPE_FORMAT_Z32_FLOAT ||
             desc->format == PIPE_FORMAT_Z16_UNORM ||
             desc->format == PIPE_FORMAT_Z16_UNORM_S8_UINT ||
             desc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT);

      render->cr.depth.buffer =
         hk_image_base_address(image, 0) +
         ail_get_layer_level_B(z_layout, first_layer, level);

      /* Main stride in pages */
      assert((z_layout->depth_px == 1 ||
              util_is_aligned(z_layout->layer_stride_B, AIL_PAGESIZE)) &&
             "Page aligned Z layers");

      unsigned stride_pages = z_layout->layer_stride_B / AIL_PAGESIZE;
      render->cr.depth.stride = ((stride_pages - 1) << 14) | 1;
      if (dev->dev.chip == AGX_CHIP_G18G &&
          z_layout->policy == AIL_LAYOUT_POLICY_M5) {
         /* Gallium agx_zls_layer_stride(): an M5-policy layout rendered as one
          * layer has no array stride on G18G either (the M6 vkcube frame sent
          * ((120 - 1) << 14) | 1 for a single-layer D16), and a layered one
          * uses pages or 128-byte cachelines. */
         if (!hk_zls_m5_layer_stride(
                true,
                hk_agx3_g17p_single_layer_rendering(render->view_mask,
                                                    layer_count),
                z_layout->layer_stride_B, &render->cr.depth.stride)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
      }

      /* A compressed single-layer image is not page padded, so a small one
       * has a zero-page layer stride and the expression above underflows.
       * The stride is unused for one layer; Apple's G17P Framebuffer writes
       * 0 for a sub-cacheline layer and cacheline units below one page, a
       * form the G17P kernel's ZLS validation does not accept. Send 0. */
      if (agx_chip_native_or_m5(dev->dev.chip) &&
          stride_pages == 0) {
         assert(z_layout->depth_px == 1);
         render->cr.depth.stride = 0;
      }

      assert(z_layout->tiling != AIL_TILING_LINEAR && "must tile");

      if (z_layout->compressed) {
         render->cr.depth.meta =
            hk_image_base_address(image, 0) + z_layout->metadata_offset_B +
            (first_layer * z_layout->compression_layer_stride_B) +
            z_layout->level_offsets_compressed_B[level];

         /* Meta stride in cache lines */
         assert(util_is_aligned(z_layout->compression_layer_stride_B,
                                AIL_CACHELINE) &&
                "Cacheline aligned Z meta layers");

         unsigned stride_lines =
            z_layout->compression_layer_stride_B / AIL_CACHELINE;
         render->cr.depth.meta_stride = (stride_lines - 1) << 14;
      }

      float clear_depth = attach_z->clearValue.depthStencil.depth;

      if (z_layout->format == PIPE_FORMAT_Z16_UNORM) {
         render->cr.isp_bgobjdepth = _mesa_float_to_unorm(clear_depth, 16);
      } else {
         render->cr.isp_bgobjdepth = fui(clear_depth);
      }
   }

   if (attach_s != NULL && attach_s != VK_NULL_HANDLE && attach_s->imageView) {
      struct hk_image_view *view = render->stencil_att.iview;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      /* Stencil is always the last plane (possibly the only plane) */
      unsigned plane = image->plane_count - 1;
      s_layout = &image->planes[plane].layout;
      assert(s_layout->format == PIPE_FORMAT_S8_UINT);

      unsigned level = view->vk.base_mip_level;
      unsigned first_layer = view->vk.base_array_layer;

      render->cr.stencil.buffer =
         hk_image_base_address(image, plane) +
         ail_get_layer_level_B(s_layout, first_layer, level);

      /* Main stride in pages */
      assert((s_layout->depth_px == 1 ||
              util_is_aligned(s_layout->layer_stride_B, AIL_PAGESIZE)) &&
             "Page aligned S layers");
      unsigned stride_pages = s_layout->layer_stride_B / AIL_PAGESIZE;
      render->cr.stencil.stride = ((stride_pages - 1) << 14) | 1;
      if (dev->dev.chip == AGX_CHIP_G18G &&
          s_layout->policy == AIL_LAYOUT_POLICY_M5 &&
          !hk_zls_m5_layer_stride(
             true,
             hk_agx3_g17p_single_layer_rendering(render->view_mask,
                                                 layer_count),
             s_layout->layer_stride_B, &render->cr.stencil.stride)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      if (agx_chip_native_or_m5(dev->dev.chip) &&
          stride_pages == 0) {
         assert(s_layout->depth_px == 1);
         render->cr.stencil.stride = 0;
      }

      if (s_layout->compressed) {
         render->cr.stencil.meta =
            hk_image_base_address(image, plane) + s_layout->metadata_offset_B +
            (first_layer * s_layout->compression_layer_stride_B) +
            s_layout->level_offsets_compressed_B[level];

         /* Meta stride in cache lines */
         assert(util_is_aligned(s_layout->compression_layer_stride_B,
                                AIL_CACHELINE) &&
                "Cacheline aligned S meta layers");

         unsigned stride_lines =
            s_layout->compression_layer_stride_B / AIL_CACHELINE;

         render->cr.stencil.meta_stride = (stride_lines - 1) << 14;
      }

      render->cr.isp_bgobjvals |= attach_s->clearValue.depthStencil.stencil;
   }

   hk_pack_zls_control(&render->cr.zls_control, z_layout, s_layout, attach_z,
                       attach_s, incomplete_render_area, false);

   hk_pack_zls_control(&render->cr.zls_control_partial, z_layout, s_layout,
                       attach_z, attach_s, incomplete_render_area, true);

   const bool agx3 = agx_chip_native_or_m5(dev->dev.chip);
   render->zls_precise = agx3 && (z_layout != NULL || s_layout != NULL);
   render->g17p_zls_touched = 0;
   render->g17p_zls_written = 0;
   render->m5_attachments_reach_memory = false;
   render->att_bloom = 0;
   render->m5_attachments_alias_image = false;
   {
      const struct hk_image_view *views[2 * HK_MAX_RTS + 4] = {
         render->depth_att.iview, render->stencil_att.iview,
         render->depth_att.resolve_iview, render->stencil_att.resolve_iview};
      for (uint32_t i = 0; i < render->color_att_count; ++i) {
         views[4 + 2 * i] = render->color_att[i].iview;
         views[5 + 2 * i] = render->color_att[i].resolve_iview;
      }
      bool has_alias_bit = false;
      for (unsigned i = 0; i < 4 + 2 * render->color_att_count; ++i) {
         const struct vk_image *image = views[i] ? views[i]->vk.image : NULL;
         if (!image)
            continue;
         const struct hk_image *hk_img =
            container_of(image, struct hk_image, vk);
         render->att_bloom |= hk_image_att_bloom(image);
         if (hk_img->swapchain_memory)
            continue;
         if (image->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) {
            has_alias_bit = true;
         } else if (image->tiling == VK_IMAGE_TILING_LINEAR ||
                    (image->create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) {
            render->m5_attachments_reach_memory = true;
         }
      }
      if (unlikely(has_alias_bit)) {
         uint32_t alias_gen = 0;
         if (!cmd->sync.has_alias_image_render) {
            alias_gen = p_atomic_read(&dev->buffer_alias_mem_gen);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
         }
         for (unsigned i = 0; i < 4 + 2 * render->color_att_count; ++i) {
            const struct vk_image *image = views[i] ? views[i]->vk.image : NULL;
            if (!image)
               continue;
            const struct hk_image *hk_img =
               container_of(image, struct hk_image, vk);
            if (!hk_img->swapchain_memory &&
                (image->create_flags & VK_IMAGE_CREATE_ALIAS_BIT)) {
               if (hk_image_mem_may_alias_buffer(hk_img))
                  render->m5_attachments_reach_memory = true;
               else
                  render->m5_attachments_alias_image = true;
            }
         }
         if (render->m5_attachments_alias_image &&
             !render->m5_attachments_reach_memory &&
             !cmd->sync.has_alias_image_render) {
            cmd->sync.has_alias_image_render = true;
            cmd->sync.buffer_alias_mem_gen = alias_gen;
         }
      }
   }
   render->g17p_zls_elide_mask = 0;
   if (agx3 && !(render->flags & VK_RENDERING_RESUMING_BIT)) {
      if (z_layout && hk_g17p_zls_attachment_elidable(attach_z))
         render->g17p_zls_elide_mask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      if (s_layout && hk_g17p_zls_attachment_elidable(attach_s))
         render->g17p_zls_elide_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
   }
   if (render->zls_precise) {
      hk_pack_zls_control_final(&render->zls_control_only, z_layout,
                                s_layout, attach_z, attach_s,
                                incomplete_render_area, false);
      hk_pack_zls_control_final(&render->zls_control_last, z_layout,
                                s_layout, attach_z, attach_s,
                                incomplete_render_area, true);
   }

   /* A single-stream pass that stores depth and/or stencil may learn later
    * that one or both stores are dead (hk_take_pending_z_store()). */
   render->pending_zs_store_mask = 0;
   if (render->zls_precise) {
      if (z_layout && attach_z && attach_z->imageView &&
          attach_z->storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
          attach_z->resolveMode == VK_RESOLVE_MODE_NONE)
         render->pending_zs_store_mask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      if (s_layout && attach_s && attach_s->imageView &&
          attach_s->storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
          attach_s->resolveMode == VK_RESOLVE_MODE_NONE)
         render->pending_zs_store_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
   }

   /* If multiview is disabled, always read 0. If multiview is enabled,
    * hk_set_view_index will dirty the root each draw.
    */
   if (cmd->state.gfx.descriptors.root.draw.view_index != 0) {
      cmd->state.gfx.descriptors.root.draw.view_index = 0;
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);
   }

   render->bg_live_mask = 0;
   render->bg_clear_fill_rt = 0;
   const bool allow_clear_fill =
      agx_chip_isa(dev->dev.chip) == AGX_ISA_AGX3 && !incomplete_render_area &&
      !(render->flags & VK_RENDERING_RESUMING_BIT) &&
      !agx_tilebuffer_spills(&render->tilebuffer);
   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att_info =
         &pRenderingInfo->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE)
         continue;
      if (att_info->loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE)
         render->bg_live_mask |= BITFIELD_BIT(i);
      if (allow_clear_fill && att_info->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         const enum pipe_format logical =
            hk_format_to_pipe_format(render->color_att[i].vk_format);
         const enum pipe_format padded = hk_padded_image_format(logical);
         if (padded == logical &&
             hk_scaled_texture_format(padded) == PIPE_FORMAT_NONE) {
            uint32_t clear_u32[4];
            memcpy(clear_u32, &att_info->clearValue.color, sizeof(clear_u32));
            const enum agx_epilog_clear_fill cf =
               hk_partial_mrt_classify_clear_value(logical, clear_u32);
            render->bg_clear_fill_rt |= (uint16_t)((uint32_t)cf << (i * 2));
         }
      }
   }

   if (render->flags & VK_RENDERING_RESUMING_BIT)
      return;

   /* G17P: a transfer the application did not order before graphics work
    * may have written an attachment. */
   if (unlikely(hk_sync_xfer_pending(&cmd->sync)) && !cmd->in_meta)
      hk_xfer_check_attachments(cmd);

   /* The first control stream of the render pass is special since it gets
    * the clears. Create it and swap in the clear.
    */
   assert(!cmd->current_cs.gfx && "not already in a render pass");
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
   if (!cs)
      return;

   cs->cr.bg.main = render->cr.bg.main;
   cs->cr.zls_control = render->cr.zls_control;
   cs->g17p_pass_begins = true;
   cs->bg_live_mask = render->bg_live_mask;
   cs->bg_clear_fill_rt = render->bg_clear_fill_rt;
   render->zls_first_cs = cs;

   /* Reordering barrier for post-gfx, in case we had any. */
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   /* The open compute stream sits before this render in the list. It stays
    * open across the pass unless the render was recorded to wait on it: then
    * later compute must not extend what the render waits for. Compute the
    * application records after the pass with no dependency on it may
    * legally run before it (Vulkan 1.3, 7.2: without a dependency, commands
    * may execute in any order). */
   hk_sync_first_render_stream(cmd, cs);

   /* If we spill colour attachments, we need to decompress them. This happens
    * at the start of the render; it is not re-emitted when resuming
    * secondaries. It could be hoisted to the start of the command buffer but
    * we're not that clever yet.
    */
   if (agx_tilebuffer_spills(&render->tilebuffer)) {
      const unsigned descriptor_generation =
         agx_chip_descriptor_generation(dev->dev.chip);
      if (!hk_native_pbe_hardware_supported(descriptor_generation)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      perf_debug(cmd, "eMRT render pass");

      for (unsigned i = 0; i < render->color_att_count; ++i) {
         /* Resident targets retain compression. Only memory-backed targets
          * need their compressed contents converted before shader stores.
          */
         if (!render->tilebuffer.spilled[i])
            continue;

         struct hk_image_view *view = render->color_att[i].iview;
         if (view) {
            if (!view->planes[0].emrt_pbe_valid) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FORMAT_NOT_SUPPORTED);
               return;
            }

            struct hk_image *image =
               container_of(view->vk.image, struct hk_image, vk);

            /* TODO: YCbCr interaction? */
            uint8_t plane = 0;
            uint8_t image_plane = view->planes[plane].image_plane;
            struct ail_layout *layout = &image->planes[image_plane].layout;

            if (ail_is_level_logically_compressed(layout,
                                                  view->vk.base_mip_level)) {

               perf_debug(cmd, "Decompressing in-place");

               unsigned level = view->vk.base_mip_level;
               unsigned layer = view->vk.base_array_layer;
               uint64_t base = hk_image_base_address(image, image_plane);

               /* Native HAL200 decompresses every spilled compressed colour
                * attachment with libagx_agx3_decompress. Gen10 private
                * compression (AGX_CAP_GEN10_2D_COMPRESSION) takes the same
                * program, at its 16x8 metadata tile (ail_metadata_tile()), for
                * the single-sample 16-byte targets an eight-target pass
                * spills; 2x/4x RGBA16F takes libagx_m5_decompress_rgba16f
                * below. */
               if (agx_chip_native_agx3(dev->dev.chip) ||
                   (agx_chip_g17_m5(dev->dev.chip) &&
                    layout->sample_count_sa == 1 &&
                    ail_get_blocksize_B(layout) == 16)) {
                  if (!hk_agx3_decompress_attachment(
                         cmd, render, image, image_plane, level, layer,
                         layer_count,
                         pRenderingInfo->pColorAttachments[i].loadOp,
                         pRenderingInfo->flags, incomplete_render_area)) {
                     mesa_loge_once("AGX3: spilled render pass with a "
                                    "compressed attachment (%s, %ux) is "
                                    "unsupported",
                                    util_format_short_name(layout->format),
                                    layout->sample_count_sa);
                     vk_command_buffer_set_error(&cmd->vk,
                                                 VK_ERROR_FEATURE_NOT_PRESENT);
                     return;
                  }
                  continue;
               }

               const uint16_t width_tl = ail_metadata_width_tl(layout, level);
               const uint16_t height_tl = ail_metadata_height_tl(layout, level);

               struct agx_grid grid =
                  agx_3d(width_tl * 32, height_tl, layer_count);

               const VkAttachmentLoadOp load_op =
                  pRenderingInfo->pColorAttachments[i].loadOp;
               const bool discard =
                  !incomplete_render_area &&
                  u_minify(image->vk.extent.width, level) ==
                     render->cr.width &&
                  u_minify(image->vk.extent.height, level) ==
                     render->cr.height &&
                  (load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
                   load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);

               if (agx_chip_g17_m5(dev->dev.chip)) {
                  if (layout->format != PIPE_FORMAT_R16G16B16A16_FLOAT ||
                      (layout->sample_count_sa != 2 &&
                       layout->sample_count_sa != 4) ||
                      layout->depth_px != 1 || layout->levels != 1 ||
                      !dev->sampled_images.base_va || !dev->samplers.table.bo ||
                      view->planes[plane].emrt_read_heap_index >=
                         dev->sampled_images.alloc) {
                     vk_command_buffer_set_error(&cmd->vk,
                                                 VK_ERROR_FEATURE_NOT_PRESENT);
                     return;
                  }
                  const struct ail_tile tile = layout->tilesize_el[level];
                  libagx_m5_decompress_rgba16f(
                     cmd, grid, AGX_BARRIER_ALL | AGX_PREGFX,
                     dev->sampled_images.base_va,
                     dev->samplers.table.bo->va->addr,
                     base + layout->metadata_offset_B,
                     base + ail_get_layer_level_B(layout, layer, level),
                     view->planes[plane].emrt_read_heap_index,
                     width_tl, height_tl,
                     align(layout->width_px, tile.width_el),
                     tile.width_el, tile.height_el,
                     util_logbase2(layout->sample_count_sa) - 1);
               } else {
                  /* libagx_decompress unpacks AGX2 PBE descriptors and their
                   * software sideband directly; fail closed on non-AGX2
                   * descriptor generations rather than misaddressing. */
                  if (!hk_descriptor_generation_is_agx2(
                         descriptor_generation)) {
                     mesa_loge_once(
                        "spilled compressed attachment decompression requires "
                        "AGX2 descriptors (gen %u, format %s)",
                        descriptor_generation,
                        util_format_short_name(layout->format));
                     vk_command_buffer_set_error(
                        &cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
                     return;
                  }

                  if (discard) {
                     const uint64_t metadata =
                        base + layout->metadata_offset_B +
                        layout->level_offsets_compressed_B[level] +
                        (layer * layout->compression_layer_stride_B);
                     libagx_reset_compression_metadata(
                        cmd, agx_3d(width_tl, height_tl, layer_count),
                        AGX_BARRIER_ALL | AGX_PREGFX, metadata,
                        ail_tile_mode_uncompressed(layout->format),
                        layout->compression_layer_stride_B / 8, width_tl,
                        height_tl,
                        hk_compression_metadata_is_dense(width_tl, height_tl));
                  } else {
                     struct libagx_decompress_images imgs;
                     memcpy(&imgs.compressed, &view->planes[plane].emrt_texture,
                            sizeof(imgs.compressed));
                     memcpy(&imgs.uncompressed, &view->planes[plane].emrt_pbe,
                            sizeof(imgs.uncompressed));
                     libagx_decompress(
                        cmd, grid, AGX_BARRIER_ALL | AGX_PREGFX, layout, layer,
                        level, base,
                        hk_pool_upload(cmd, &imgs, sizeof(imgs), 64));
                  }
               }
            }
         }
      }
   }

   const bool suspending = (render->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   uint32_t clear_count = 0;
   VkClearAttachment clear_att[HK_MAX_RTS + 1];
   bool resolved_clear = false, resolved_clear_z = false,
        resolved_clear_s = false;
   uint32_t max_cleared_end_B = 0;

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *att_info =
         &pRenderingInfo->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE ||
          att_info->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;

      clear_att[clear_count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = i,
         .clearValue = att_info->clearValue,
      };

      render->color_att[i].clear = true;

      static_assert(sizeof(render->color_att[i].clear_colour) ==
                    sizeof(att_info->clearValue));
      memcpy(render->color_att[i].clear_colour, &att_info->clearValue,
             sizeof(att_info->clearValue));

      const bool stored = suspending || is_attachment_stored(att_info);
      if (!render->tilebuffer.spilled[i] && stored) {
         const uint32_t end_B =
            agx_tilebuffer_offset_B(&render->tilebuffer, i) +
            agx_tilebuffer_format_size_B(render->tilebuffer.logical_format[i]);
         max_cleared_end_B = MAX2(max_cleared_end_B, end_B);
      }

      resolved_clear |= stored;
   }

   const uint32_t color_clear_count = clear_count;

   clear_att[clear_count] = (VkClearAttachment){
      .aspectMask = 0,
   };

   if (attach_z && attach_z->imageView != VK_NULL_HANDLE &&
       attach_z->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      clear_att[clear_count].clearValue.depthStencil.depth =
         attach_z->clearValue.depthStencil.depth;

      render->depth_att.clear = true;
      render->depth_att.clear_colour[0] =
         fui(attach_z->clearValue.depthStencil.depth);

      resolved_clear_z = suspending || is_attachment_stored(attach_z);
   }

   if (attach_s != NULL && attach_s->imageView != VK_NULL_HANDLE &&
       attach_s->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
      clear_att[clear_count].clearValue.depthStencil.stencil =
         attach_s->clearValue.depthStencil.stencil;

      render->stencil_att.clear = true;
      render->stencil_att.clear_colour[1] =
         attach_s->clearValue.depthStencil.stencil;

      resolved_clear_s = suspending || is_attachment_stored(attach_s);
   }

   if (clear_att[clear_count].aspectMask != 0)
      clear_count++;

   const bool clear_spills =
      agx_chip_native_or_m5(dev->dev.chip) &&
      agx_tilebuffer_spills(&render->tilebuffer);

   /* A G17P multisample tilebuffer wider than eight bytes per sample cannot
    * survive a tile that no colour-writing geometry covered: see
    * AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE. Emit the load-op clear as
    * an ordinary full-area draw instead whenever any cleared target extends
    * past byte 8 (or conservatively when suspending/resuming). That covers
    * every tile, so the background program only ever runs on a tile the
    * hardware also rasterizes, which keeps the whole sample. The target stays
    * in the tilebuffer.
    *
    * A spilling multisample tilebuffer takes the same full clear on every
    * chip: a draw that clears only the spilled targets makes its epilog
    * preserve the resident ones by reading the tile back, a multisample eMRT
    * shape the packer cannot encode. (On G17P such a tilebuffer is always
    * wider than eight bytes a sample, so this adds nothing there.) */
   const uint32_t wide_ms_cleared_B =
      suspending_or_resuming ? render->tilebuffer.sample_size_B
                             : max_cleared_end_B;
   const bool clear_wide_multisample =
      color_clear_count > 0 && render->tilebuffer.nr_samples > 1 &&
      (clear_spills ||
       (agx_chip_uncovered_tile_ms_defect(dev->dev.chip) &&
        wide_ms_cleared_B > AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE));
   bool clear_draw_skips_zs = false;
   if (clear_spills && !incomplete_render_area && !clear_wide_multisample) {
      unsigned selected = 0;
      for (unsigned i = 0; i < clear_count; ++i) {
         if (clear_att[i].aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
             render->tilebuffer.spilled[clear_att[i].colorAttachment])
            clear_att[selected++] = clear_att[i];
      }
      clear_count = selected;
   } else if (clear_wide_multisample && !incomplete_render_area &&
              clear_count > color_clear_count) {
      /* The uncovered-tile MSAA defect affects only colour tilebuffer bytes
       * beyond byte 8; hardware ZLS clears depth/stencil on empty tiles
       * without needing the clear draw to write Z/S. */
      clear_count = color_clear_count;
      clear_draw_skips_zs = true;
   }
   /* Resolves of loaded samples write the destination even without geometry. */
   bool loaded_resolve = false;
   if (render->g17p_direct_color_resolve) {
      for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; ++i) {
         const VkRenderingAttachmentInfo *att =
            &pRenderingInfo->pColorAttachments[i];
         if (att->imageView != VK_NULL_HANDLE &&
             att->resolveMode != VK_RESOLVE_MODE_NONE &&
             att->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
            loaded_resolve = true;
            break;
         }
      }
   }
   u_foreach_bit(i, render->agx2_resolve_mask)
      loaded_resolve |= render->color_att[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
   const bool process_empty_tiles =
      resolved_clear || resolved_clear_z || resolved_clear_s || loaded_resolve;
   render->empty_tiles_other = resolved_clear || loaded_resolve;
   render->empty_tiles_z = resolved_clear_z;
   render->empty_tiles_s = resolved_clear_s;
   cs->cr.process_empty_tiles = process_empty_tiles;
   if (unlikely(dev->frame_anatomy) && incomplete_render_area)
      cs->anatomy_area = render->area;
   if (clear_count > 0 &&
       (incomplete_render_area || clear_spills || clear_wide_multisample)) {
      const VkClearRect clear_rect = {
         .rect = render->area,
         .baseArrayLayer = 0,
         .layerCount = render->view_mask ? 1 : render->layer_count,
      };

      /* The clear draw covers the whole render area, so every tile it has
       * to clear is non-empty. A tile outside the area takes no draw and has
       * nothing to clear: processing it only loads and stores it back
       * unchanged (and an incomplete render area always loads). On M5 that
       * was a whole-framebuffer load/store round trip, ~50 us for a 1x
       * RGBA8 3024x1964 target, for a clear of a small HUD rectangle. Only
       * a resolve of loaded samples (or Z/S clears left to ZLS when the clear
       * draw is colour-only) still writes its destination from empty tiles. */
      if (agx_chip_agx3_path(dev->dev.chip)) {
         render->empty_tiles_other = loaded_resolve;
         render->empty_tiles_z = clear_draw_skips_zs && resolved_clear_z;
         render->empty_tiles_s = clear_draw_skips_zs && resolved_clear_s;
         cs->cr.process_empty_tiles =
            render->empty_tiles_other || render->empty_tiles_z ||
            render->empty_tiles_s;
      }

      cmd->in_begin_rendering_clear = true;
      hk_CmdClearAttachments(hk_cmd_buffer_to_handle(cmd), clear_count,
                             clear_att, 1, &clear_rect);
      cmd->in_begin_rendering_clear = false;
   } else {
      /* If a tile is empty, we do not want to process it, as the redundant
       * roundtrip of memory-->tilebuffer-->memory wastes a tremendous amount of
       * memory bandwidth. Any draw marks a tile as non-empty, so we only need
       * to process empty tiles if the background+EOT programs have a side
       * effect. This is the case exactly when there is an attachment we are
       * fast clearing and then storing.
       */
      cs->cr.process_empty_tiles = process_empty_tiles;
   }
}

static void hk_take_pending_z_store(struct hk_cmd_buffer *cmd,
                                    const VkRenderingInfo *info);

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   hk_cmd_mark_gfx_used(cmd);
   cmd->state.pending_msaa_resolve.cs = NULL;
   hk_take_pending_z_store(cmd, pRenderingInfo);

   if (likely(!cmd->state.deferred_clear_count)) {
      hk_begin_rendering(commandBuffer, pRenderingInfo);
      return;
   }

   /* Attachments that take a deferred clear as their load-op clear, then
    * the other deferred clears, before the pass (hk_flush_deferred_clears()). */
   VkRenderingInfo info;
   VkRenderingAttachmentInfo color[HK_MAX_RTS], depth, stencil;
   const VkRenderingInfo *taken = hk_take_deferred_clears(
      cmd, pRenderingInfo, &info, color, &depth, &stencil);
   hk_flush_deferred_clears_before_render(cmd);
   hk_begin_rendering(commandBuffer, taken);
}

static inline bool
hk_render_color_resolved(const struct hk_rendering_state *render, unsigned i)
{
   return render->g17p_direct_color_resolve ||
          (render->agx2_resolve_mask & BITFIELD_BIT(i));
}

static bool
hk_render_needs_meta_resolve(const struct hk_rendering_state *render)
{
   if (render->flags & VK_RENDERING_SUSPENDING_BIT)
      return false;

   if (render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE ||
       render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      return true;

   for (unsigned i = 0; i < render->color_att_count; i++) {
      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE &&
          !hk_render_color_resolved(render, i))
         return true;
   }

   return false;
}

static void
hk_meta_resolve_attachment(const struct hk_attachment *att, bool resolved,
                            VkRenderingAttachmentInfo *info,
                            VkRenderingAttachmentFlagsInfoKHR *flags)
{
   *flags = (VkRenderingAttachmentFlagsInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = att->flags,
   };
   *info = (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = flags,
      .imageView = hk_image_view_to_handle(att->iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = resolved ? VK_RESOLVE_MODE_NONE : att->resolve_mode,
      .resolveImageView = hk_image_view_to_handle(att->resolve_iview),
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndRendering2KHR(VkCommandBuffer commandBuffer,
                       const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   /* The last control stream of the render pass is special since it gets its
    * stores dropped. Swap it in.
    */
   struct hk_cs *cs = cmd->current_cs.gfx;

   struct hk_pending_z_store z_pending = {0};
   struct hk_pending_msaa_resolve msaa_resolve_pending = {0};
   cmd->state.pending_msaa_resolve.cs = NULL;

   /* M5: the next instance may continue in this stream, see
    * hk_m5_pass_merge_begin(). Where the draws ended and the chunk they
    * ended in, before the terminator. */
   struct hk_pass_merge_candidate *merge = &cmd->pass_merge;
   merge->valid = false;
   struct hk_pass_merge_candidate *susp = &cmd->suspended_pass;
   susp->valid = false;
   const char *refusal = cs ? hk_m5_pass_merge_refusal(cmd, cs) : "no stream";
   const bool continuable = !refusal;
   const char *rpack_refusal =
      continuable || !cs ? refusal
                         : hk_m5_pass_merge_refusal_ex(cmd, cs, true, true);
   const bool suspend_resumable =
      agx_chip_native_or_m5(hk_cmd_buffer_device(cmd)->dev.chip) &&
      (render->flags & VK_RENDERING_SUSPENDING_BIT) && !cmd->in_meta && cs &&
      cs == render->zls_first_cs && cmd->sync.pass_vdm == cs &&
      cs->stats.cmds > 0 && !cmd->current_cs.pre_gfx &&
      !cmd->current_cs.post_gfx && !cmd->state.oq_pending_render &&
      !cmd->uses_heap && !cs->timestamp.start.handle;

   /* The stream the command buffer's first instance began, for submit-time
    * render packing (hk_render_pack_end_cmd()). */
   if (cmd->render_pack.head && !cmd->render_pack.head_ended) {
      cmd->render_pack.head_ended = true;
      cmd->render_pack.head_stream = cs;
      cmd->render_pack.head_seq = cs ? cs->sync.seq : 0;
   }
   void *const resume_current = cs ? cs->current : NULL;
   void *const end_before = cs ? cs->end : NULL;

   /* Apply after the final control word, including already closed streams. A
    * suspended pass may still resume and touch/write depth or stencil in a
    * later command buffer, so keep its planes intact until the pass ends. */
   const bool suspending_pass =
      (render->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   const VkImageAspectFlags zls_elided =
      suspending_pass ? 0 : render->g17p_zls_elide_mask & ~render->g17p_zls_touched;

   if (cs) {
      if (!suspending_pass)
         cs->cr.eot.main = render->cr.eot.main;
      cs->g17p_pass_ends = !suspending_pass;
      hk_g17p_elide_untouched_color(cmd, cs);

      /* Precise depth store: see hk_pack_zls_control_final(). A
       * suspended pass continues in a later command buffer, which reloads
       * depth, so it keeps the forced store. An elided pass has no
       * depth/stencil to store after the per-aspect elision below. */
      if (render->zls_precise &&
          !(render->flags & VK_RENDERING_SUSPENDING_BIT)) {
         cs->cr.zls_control = cs == render->zls_first_cs
                                 ? render->zls_control_only
                                 : render->zls_control_last;
      }
   }

   /* Apply after the final control word, including already closed streams. */
   const VkImageAspectFlags zls_elided_store =
      suspending_pass ? 0
                      : render->g17p_zls_elide_mask & render->g17p_zls_touched &
                           ~render->g17p_zls_written;
   hk_g17p_zls_elide(cmd, zls_elided);
   hk_g17p_zls_elide_store(cmd, zls_elided_store);

   /* Depth/stencil stores of a single-stream pass on a whole 2D single-mip
    * single-layer image (depth-only, stencil-only, or combined D32S8/D24S8)
    * may turn out dead; see hk_take_pending_z_store(). */
   if (cs && !cmd->in_meta && cs == render->zls_first_cs &&
       cs->stats.cmds > 0 && !render->view_mask &&
       !(render->flags & VK_RENDERING_SUSPENDING_BIT)) {
      const VkImageAspectFlags pending_aspects =
         render->pending_zs_store_mask & ~(zls_elided | zls_elided_store);
      const struct hk_image_view *z_view =
         (pending_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? render->depth_att.iview
                                                       : NULL;
      const struct hk_image_view *s_view =
         (pending_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
            ? render->stencil_att.iview
            : NULL;
      const struct hk_image *z_image =
         z_view ? container_of(z_view->vk.image, struct hk_image, vk) : NULL;
      const struct hk_image *s_image =
         s_view ? container_of(s_view->vk.image, struct hk_image, vk) : NULL;
      const struct hk_image *zs_image = z_image ? z_image : s_image;
      if (pending_aspects && zs_image && (!z_image || !s_image || z_image == s_image) &&
          zs_image->vk.image_type == VK_IMAGE_TYPE_2D &&
          zs_image->vk.mip_levels == 1 && zs_image->vk.array_layers == 1) {
         z_pending = (struct hk_pending_z_store){
            .cs = cs,
            .image = zs_image,
            .aspects = pending_aspects,
            .empty_tiles_other = render->empty_tiles_other,
            .empty_tiles_z =
               render->empty_tiles_z &&
               (pending_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0,
            .empty_tiles_s =
               render->empty_tiles_s &&
               (pending_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0,
         };
      }
   }

   if (cs && !cmd->in_meta && cs == render->zls_first_cs &&
       cs->stats.cmds > 0 && !render->view_mask && render->layer_count == 1 &&
       render->cr.whole_attachments &&
       agx_chip_native_or_m5(hk_cmd_buffer_device(cmd)->dev.chip) &&
       !(render->flags & (VK_RENDERING_SUSPENDING_BIT |
                          VK_RENDERING_RESUMING_BIT)) &&
       render->tilebuffer.nr_samples > 1 &&
       !agx_tilebuffer_spills(&render->tilebuffer) &&
       !render->g17p_direct_color_resolve && !cs->render_pack_elided) {
      unsigned active_count = 0, active_rt = 0;
      for (uint32_t i = 0; i < render->color_att_count; ++i) {
         if (render->color_att[i].iview) {
            active_rt = i;
            active_count++;
         }
      }
      if (active_count == 1) {
         const struct hk_attachment *att = &render->color_att[active_rt];
         const struct hk_image_view *iview = att->iview;
         const struct hk_image *src_image =
            container_of(iview->vk.image, struct hk_image, vk);
         const VkImageCreateFlags unsafe_flags =
            VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
            VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
         if (att->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
             att->resolve_mode == VK_RESOLVE_MODE_NONE &&
             iview->planes[0].eot_pbe_valid &&
             src_image->plane_count == 1 &&
             src_image->vk.image_type == VK_IMAGE_TYPE_2D &&
             src_image->vk.samples == render->tilebuffer.nr_samples &&
             iview->vk.format == src_image->vk.format &&
             !(src_image->vk.create_flags & unsafe_flags)) {
            struct agx_tilebuffer_layout compact_tib = render->tilebuffer;
            bool tib_matches =
               !render->tilebuffer.layered &&
               agx_tilebuffer_offset_B(&render->tilebuffer, active_rt) == 0;
            if (tib_matches && active_rt != 0) {
               compact_tib = hk_tilebuffer_layout(
                  hk_cmd_buffer_device(cmd), &iview->vk.format, 0, 1,
                  render->tilebuffer.nr_samples, false, false, 1);
               tib_matches =
                  !agx_tilebuffer_spills(&compact_tib) &&
                  !compact_tib.layered &&
                  agx_tilebuffer_offset_B(&compact_tib, 0) == 0 &&
                  compact_tib.logical_format[0] ==
                     render->tilebuffer.logical_format[active_rt] &&
                  compact_tib.sample_size_B == render->tilebuffer.sample_size_B &&
                  compact_tib.tile_size == render->tilebuffer.tile_size &&
                  compact_tib.nr_samples == render->tilebuffer.nr_samples &&
                  compact_tib.native_imageblock ==
                     render->tilebuffer.native_imageblock;
            }
            if (tib_matches) {
               const struct hk_image *z_img =
                  render->depth_att.iview
                     ? container_of(render->depth_att.iview->vk.image,
                                    struct hk_image, vk)
                     : NULL;
               const struct hk_image *s_img =
                  render->stencil_att.iview
                     ? container_of(render->stencil_att.iview->vk.image,
                                    struct hk_image, vk)
                     : NULL;
               msaa_resolve_pending = (struct hk_pending_msaa_resolve){
                  .cs = cs,
                  .src_image = src_image,
                  .z_image = z_img,
                  .s_image = s_img,
                  .src_eot_pbe = iview->planes[0].eot,
                  .tib = compact_tib,
                  .src_format = src_image->vk.format,
                  .src_load_op = att->load_op,
                  .src_mip_level = iview->vk.base_mip_level,
                  .src_base_layer = iview->vk.base_array_layer,
               };
            }
         }
      }
   }

   const VkRenderingFlags sr_flags =
      render->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT);
   const bool empty_fixup_cand =
      !cmd->in_meta && cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
      !cmd->state.deferred_clear_count && !cmd->render_pack.empty_resume &&
      !cmd->render_pack.empty_suspend &&
      (sr_flags == VK_RENDERING_RESUMING_BIT ||
       sr_flags == VK_RENDERING_SUSPENDING_BIT);
   struct hk_render_pack_pass empty_fixup_pass;
   if (empty_fixup_cand)
      hk_render_pack_pass_from_render(&empty_fixup_pass, render);

   perf_debug(cmd, "End rendering");
   if (!hk_cmd_buffer_end_graphics(cmd))
      cs = NULL;

   if (continuable || !rpack_refusal)
      merge->render = *render;
   if (suspend_resumable)
      susp->render = *render;

   const bool need_resolve = hk_render_needs_meta_resolve(render);
   VkRenderingAttachmentInfo vk_color_att[HK_MAX_RTS], vk_depth_att, vk_stencil_att;
   VkRenderingAttachmentFlagsInfoKHR vk_color_flags[HK_MAX_RTS];
   VkRenderingAttachmentFlagsInfoKHR vk_depth_flags, vk_stencil_flags;
   VkRenderingInfo vk_render;

   if (need_resolve) {
      if (!render->color_att_count)
         vk_color_att[0].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      for (unsigned i = 0; i < render->color_att_count; i++) {
         hk_meta_resolve_attachment(&render->color_att[i],
                                     hk_render_color_resolved(render, i),
                                     &vk_color_att[i], &vk_color_flags[i]);
      }
      hk_meta_resolve_attachment(&render->depth_att, false, &vk_depth_att,
                                  &vk_depth_flags);
      hk_meta_resolve_attachment(&render->stencil_att, false, &vk_stencil_att,
                                  &vk_stencil_flags);
      vk_render = (VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = render->area,
         .layerCount = render->layer_count,
         .viewMask = render->view_mask,
         .colorAttachmentCount = render->color_att_count,
         .pColorAttachments = vk_color_att,
         .pDepthAttachment = &vk_depth_att,
         .pStencilAttachment = &vk_stencil_att,
      };
   }

   memset(render, 0, sizeof(*render));

   hk_sync_end_rendering(cmd, suspending_pass);

   /* Classic upstream submits each render after its predecessor. In
    * particular, coherent advanced blending in a later render pass must
    * load the earlier pass's stored colour without an application barrier.
    * The native dependency tracker otherwise permits full-tile passes to
    * overlap. Retain fragment/attachment pass ordering on AGX2 (including
    * across command buffers/submissions through the tracker's prior
    * requirements) while leaving pre-rasterization (tiling) free to overlap
    * under queue->sync.stage_overlap when no explicit vertex dependency
    * exists. M5 and G18G schedule their render passes like native AGX3. */
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   if (!agx_chip_native_or_m5(chip) && chip != AGX_CHIP_G18G)
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

   if (suspend_resumable && cs && cs->end == end_before &&
       !vk_command_buffer_has_error(&cmd->vk)) {
      susp->cs = cs;
      susp->resume_current = resume_current;
      susp->after_current = cs->current;
      susp->end = cs->end;
      susp->next_seq = cmd->sync.next_seq;
      susp->sync_epoch = cmd->sync.epoch;
      susp->open_cs = cmd->current_cs.cs;
      susp->open_cs_current =
         cmd->current_cs.cs ? cmd->current_cs.cs->current : NULL;
      susp->ordered = false;
      susp->non_local_src = false;
      susp->valid = true;
   }

   /* hk_cmd_buffer_end_graphics() may have destroyed an empty VDM stream via
    * hk_optimize_empty_vdm() or emitted a trailing post-graphics heap-reset
    * stream. Keep strict last-stream candidacy for intra-CB pass merge, and
    * allow a matching post-graphics heap reset for cross-CB render packing. */
   const bool cs_alive =
      cs && !list_is_empty(&cmd->control_streams) &&
      list_last_entry(&cmd->control_streams, struct hk_cs, node) == cs;
   const bool cs_deferred = cmd->state.deferred_clear_count != 0;
   if (continuable && !need_resolve && cs_alive && !cs_deferred &&
       cs->end == end_before && !vk_command_buffer_has_error(&cmd->vk)) {
      merge->cs = cs;
      merge->resume_current = resume_current;
      merge->after_current = cs->current;
      merge->end = cs->end;
      merge->next_seq = cmd->sync.next_seq;
      merge->sync_epoch = cmd->sync.epoch;
      merge->open_cs = cmd->current_cs.cs;
      merge->open_cs_current =
         cmd->current_cs.cs ? cmd->current_cs.cs->current : NULL;
      merge->ordered = false;
      merge->non_local_src = false;
      merge->att_available = false;
      merge->valid = true;
   }
   const bool rpack_cs_alive =
      cs_alive || hk_render_pack_tail_cs_alive(cmd, cs);
   /* The render state is cleared by now; the candidate kept a copy. */
   hk_render_pack_end(cmd, rpack_cs_alive ? cs : NULL, &merge->render,
                      rpack_refusal                 ? rpack_refusal
                      : need_resolve                ? "resolve"
                      : !rpack_cs_alive             ? "no draws"
                      : cs_deferred                 ? "deferred clear"
                      : cs->end != end_before ||
                            vk_command_buffer_has_error(&cmd->vk)
                         ? "stream"
                         : NULL);
   if (empty_fixup_cand && !need_resolve &&
       list_is_empty(&cmd->control_streams) &&
       !cmd->state.deferred_clear_count &&
       !vk_command_buffer_has_error(&cmd->vk)) {
      cmd->render_pack.empty_resume = sr_flags == VK_RENDERING_RESUMING_BIT;
      cmd->render_pack.empty_suspend = sr_flags == VK_RENDERING_SUSPENDING_BIT;
      cmd->render_pack.empty_pass = empty_fixup_pass;
   }

   if (need_resolve) {
      perf_debug(cmd, "Resolving render pass, colour store op %u",
                 vk_color_att[0].storeOp);

      /* The resolve is a render of the driver's own that reads what this
       * pass stored: it waits on the pass, and it is graphics work for every
       * later dependency, like the resolve operation of the pass itself
       * (Vulkan 1.3, 8.4: resolves are part of the render pass instance in
       * the COLOR_ATTACHMENT_OUTPUT stage). */
      hk_sync_resolve_begin(cmd);
      hk_meta_resolve_rendering(cmd, &vk_render);
      hk_sync_resolve_end(cmd);
      z_pending.cs = NULL;
      msaa_resolve_pending.cs = NULL;
   }

   if (msaa_resolve_pending.cs &&
       (!cs || cs->end != end_before || vk_command_buffer_has_error(&cmd->vk)))
      msaa_resolve_pending.cs = NULL;
   if (msaa_resolve_pending.cs)
      msaa_resolve_pending.next_seq = cmd->sync.next_seq;

   cmd->state.pending_z_store = z_pending;
   cmd->state.pending_msaa_resolve = msaa_resolve_pending;
}

static struct hk_bg_eot
hk_build_agx3_store_and_resolve_eot(
   struct hk_cmd_buffer *cmd, const struct hk_pending_msaa_resolve *p,
   const struct hk_native_pbe_descriptor *dst_pbe_in, bool skip_srgb)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_native_pbe_descriptor pbe_arguments[2] = {
      p->src_eot_pbe,
      *dst_pbe_in,
   };
   const enum pipe_format logical = p->tib.logical_format[0];
   if (util_format_is_srgb(logical) && !skip_srgb)
      ((uint8_t *)&pbe_arguments[1])[15] |= 0x20;

   struct agx_bg_eot_key key = {0};
   key.tib = p->tib;
   key.op[0] = AGX_EOT_STORE;
   key.multisample_store = true;

   if (agx_chip_native_agx3(dev->dev.chip)) {
      const struct hk_agx3_g17p_store_and_resolve_target fused = {
         .color_attachment_count = 1,
         .final_store = true,
         .whole_attachments = true,
         .store_source = true,
         .has_resolve_target = true,
         .average_resolve = true,
         .source_samples = p->src_image->vk.samples,
         .resolve_samples = 1,
         .resolve_format_matches = true,
         .source_pbe_valid = true,
         .resolve_pbe_valid = true,
      };
      if (!hk_agx3_g17p_multisample_store_supported(
             &key.tib, 1, true, p->src_image->vk.samples) ||
          !hk_agx3_g17p_store_and_resolve_supported(&key.tib, &fused))
         return (struct hk_bg_eot){0};

      const unsigned descriptor_generation =
         agx_chip_descriptor_generation(dev->dev.chip);
      if (hk_pbe_descriptor_size(descriptor_generation) !=
          AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE)
         return (struct hk_bg_eot){0};

      key.store_and_resolve = true;
      struct agx_bg_eot_shader *shader =
         hk_get_bg_eot_shader(cmd, &key);
      if (!hk_g17p_bg_eot_shader_supported(shader))
         return (struct hk_bg_eot){0};

      struct hk_ioto_reservation program_reservation;
      if (!hk_g17p_bg_eot_reserve(cmd, NULL,
                                  AGX_IOTO_G17P_OCTA_EOT_PROGRAM_MAX_SIZE,
                                  "G17P folded resolve EOT Ioto program",
                                  &program_reservation))
         return (struct hk_bg_eot){0};

      const uint64_t pbe_argument_va = hk_g17p_bg_eot_upload(
         cmd, NULL, pbe_arguments, 2 * AGX_IOTO_G17P_RT0_PBE_ARGUMENT_SIZE, 32);
      if (!pbe_argument_va)
         return (struct hk_bg_eot){0};

      const struct agx3_g17p_rt0_eot_program_desc desc = {
         .program_va = program_reservation.va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .pbe_argument_va = pbe_argument_va,
         .imageblock_offset_B = agx_tilebuffer_offset_B(&key.tib, 0),
         .attachment_count = 2,
         .mixed_mrt = true,
         .imageblock_offset1_B = agx_tilebuffer_offset_B(&key.tib, 0),
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .staging_halfs =
            shader->info.agx3_staging_known ? shader->info.agx3_staging_halfs : 0,
         .imageblock = {
            .sample_size_B = key.tib.sample_size_B,
            .nr_samples = key.tib.nr_samples,
            .tile_size_px = key.tib.tile_size,
         },
      };
      struct agx3_g17p_rt0_eot_program program;
      if (!agx3_g17p_rt0_eot_program_generate(dev->dev.chip, &desc, &program))
         return (struct hk_bg_eot){0};

      memcpy(program_reservation.map, program.bytes, program.length);
      const uint64_t published = hk_g17p_bg_eot_publish(
         cmd, NULL, &program_reservation, program.length);
      if (!published)
         return (struct hk_bg_eot){0};

      return (struct hk_bg_eot){
         .usc = published,
         .rsrc_spec = AGX_IOTO_G17P_EOT_RESOURCE_SPEC,
      };
   }

   if (agx_chip_g17_m5(dev->dev.chip)) {
      const bool multisample =
         ((key.tib.nr_samples == 2 && key.tib.tile_size == 32 * 32) ||
          (key.tib.nr_samples == 4 && key.tib.tile_size == 32 * 16) ||
          (key.tib.nr_samples == 8 && key.tib.tile_size == 16 * 16));
      if (!multisample || key.tib.sample_size_B != 8 ||
          agx_g17p_mrt_eot_selector(logical) != 0x75 ||
          hk_agx3_format_needs_shader_resolve(logical))
         return (struct hk_bg_eot){0};

      key.m5_store_and_resolve = true;
      struct agx_bg_eot_shader *shader =
         hk_get_bg_eot_shader(cmd, &key);
      if (!shader || !shader->info.nr_gprs ||
          !shader->info.agx3_staging_known || shader->info.scratch_size ||
          shader->info.has_preamble)
         return (struct hk_bg_eot){0};

      const uint64_t pbe = hk_g17p_bg_eot_upload(
         cmd, NULL, pbe_arguments, sizeof(pbe_arguments), 32);
      if (!pbe)
         return (struct hk_bg_eot){0};
      const uint64_t arguments[3] = {
         pbe, 0, pbe + sizeof(pbe_arguments[0]),
      };
      const uint64_t table = hk_g17p_bg_eot_upload(
         cmd, NULL, arguments, sizeof(arguments), 16);
      if (!table)
         return (struct hk_bg_eot){0};

      const struct agx3_ioto_uniform_range ranges[1] = {{0, 12, table}};
      size_t capacity;
      if (!hk_m5_tile_program_bound(dev->dev.chip, ranges, 1, &capacity))
         return (struct hk_bg_eot){0};

      struct hk_ioto_reservation reservation;
      if (!hk_g17p_bg_eot_reserve(cmd, NULL, capacity,
                                  "M5 folded resolve EOT program",
                                  &reservation))
         return (struct hk_bg_eot){0};

      const struct agx3_g17p_graphics_program_desc desc = {
         .program_va = reservation.va,
         .shader_va = shader->ptr + shader->info.main_offset,
         .shader_binary_size = shader->info.binary_size,
         .scratch_size = shader->info.scratch_size,
         .nr_gprs = shader->info.nr_gprs,
         .compiler_d_valid = shader->info.agx3_staging_known,
         .compiler_d = (uint32_t)shader->info.agx3_staging_halfs * 2,
         .fragment = true,
         .imageblock = {key.tib.sample_size_B, key.tib.nr_samples,
                        key.tib.tile_size},
         .uniform_ranges = ranges,
         .uniform_range_count = 1,
      };
      struct agx3_g17p_graphics_program program;
      if (!hk_m5_tile_program(dev, shader, &desc, true, &program) ||
          program.length > capacity)
         return (struct hk_bg_eot){0};

      memcpy(reservation.map, program.bytes, program.length);
      hk_cmd_buffer_retain_bo(cmd, shader->bo);
      const uint64_t published =
         hk_g17p_bg_eot_publish(cmd, NULL, &reservation, program.length);
      if (!published)
         return (struct hk_bg_eot){0};

      return (struct hk_bg_eot){
         .usc = published,
         .primary_storage_B = desc.scratch_size,
         .staging_storage_B = desc.compiler_d,
         .rsrc_spec = 0,
      };
   }

   return (struct hk_bg_eot){0};
}

bool
hk_try_fold_msaa_resolve(struct hk_cmd_buffer *cmd,
                         const VkResolveImageInfo2 *info)
{
   struct hk_pending_msaa_resolve p = cmd->state.pending_msaa_resolve;
   cmd->state.pending_msaa_resolve.cs = NULL;
   if (likely(!p.cs))
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *cs = p.cs;

   if (cmd->in_meta || cmd->state.deferred_clear_count ||
       cmd->state.uses_events ||
       cmd->current_cs.gfx || cmd->current_cs.pre_gfx ||
       cmd->current_cs.post_gfx || cmd->state.oq_pending_render ||
       cmd->sync.in_pass || cmd->sync.pending_start_ts.handle ||
       cmd->sync.stamp_copy_count ||
       hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                       cmd->conditional_meta) ||
       list_is_empty(&cmd->control_streams) ||
       list_last_entry(&cmd->control_streams, struct hk_cs, node) != cs ||
       cmd->sync.next_seq != p.next_seq ||
       cs->timestamp.start.handle || cs->timestamp.end.handle ||
       hk_resolve_fold_fs_hazard(cs->fs_reads_images, p.fs_barrier_seen) ||
       info->regionCount != 1)
      return false;

   VK_FROM_HANDLE(hk_image, src_image, info->srcImage);
   VK_FROM_HANDLE(hk_image, dst_image, info->dstImage);
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   if (src_image != p.src_image || dst_image == src_image ||
       dst_image == p.z_image || dst_image == p.s_image ||
       dst_image->plane_count != 1 ||
       dst_image->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst_image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst_image->vk.format != p.src_format ||
       vk_format_is_int(p.src_format) ||
       !vk_format_is_color(p.src_format) ||
       (dst_image->vk.create_flags & unsafe_flags))
      return false;

   bool skip_srgb = false;
   const VkResolveImageModeInfoKHR *mode_info =
      vk_find_struct_const(info->pNext, RESOLVE_IMAGE_MODE_INFO_KHR);
   if (mode_info) {
      if (mode_info->resolveMode != VK_RESOLVE_MODE_AVERAGE_BIT ||
          (mode_info->flags &
           ~(VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR |
             VK_RESOLVE_IMAGE_ENABLE_TRANSFER_FUNCTION_BIT_KHR)))
         return false;
      skip_srgb =
         (mode_info->flags & VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR) != 0;
   }

   const VkImageResolve2 *region = &info->pRegions[0];
   if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       region->srcSubresource.mipLevel != p.src_mip_level ||
       region->srcSubresource.baseArrayLayer != p.src_base_layer ||
       vk_image_subresource_layer_count(&src_image->vk,
                                        &region->srcSubresource) != 1 ||
       vk_image_subresource_layer_count(&dst_image->vk,
                                        &region->dstSubresource) != 1 ||
       region->srcOffset.x != 0 || region->srcOffset.y != 0 ||
       region->srcOffset.z != 0 || region->dstOffset.x != 0 ||
       region->dstOffset.y != 0 || region->dstOffset.z != 0 ||
       region->extent.width != cs->cr.width ||
       region->extent.height != cs->cr.height || region->extent.depth != 1)
      return false;

   const uint32_t dst_level = region->dstSubresource.mipLevel;
   const uint32_t dst_layer = region->dstSubresource.baseArrayLayer;
   const VkExtent3D dst_extent =
      vk_image_mip_level_extent(&dst_image->vk, dst_level);
   if (dst_extent.width != cs->cr.width || dst_extent.height != cs->cr.height ||
       dst_extent.depth != 1)
      return false;

   if (agx_chip_native_or_g18g(dev->dev.chip) &&
       (!dst_image->planes[0].addr || !dst_image->planes[0].layout.size_B))
      return false;

   struct hk_native_pbe_descriptor dst_pbe;
   if (!hk_image_pack_eot_pbe(dev, dst_image, dst_level, dst_layer, &dst_pbe))
      return false;

   struct hk_bg_eot eot =
      hk_build_agx3_store_and_resolve_eot(cmd, &p, &dst_pbe, skip_srgb);
   if (!eot.usc || vk_command_buffer_has_error(&cmd->vk))
      return false;

   memcpy(eot.anatomy_ops, cs->cr.eot.main.anatomy_ops, sizeof(eot.anatomy_ops));
   cs->cr.eot.main = eot;
   if (agx_chip_g17_m5(dev->dev.chip)) {
      cs->tile_resources.primary_bytes =
         MAX2(cs->tile_resources.primary_bytes, eot.primary_storage_B);
      cs->tile_resources.secondary_bytes =
         MAX2(cs->tile_resources.secondary_bytes, eot.staging_storage_B);
   }
   if (p.src_load_op != VK_ATTACHMENT_LOAD_OP_CLEAR)
      cs->cr.process_empty_tiles = true;

   if (agx_chip_native_or_g18g(dev->dev.chip)) {
      hk_drm_attachment_set_add(&cs->fragment_attachments,
                                dst_image->planes[0].addr,
                                dst_image->planes[0].layout.size_B);
   }

   hk_sync_fold_resolve(cmd, cs, dst_image, dst_level, dst_layer,
                        region->extent.width, region->extent.height);

   cmd->pass_merge.valid = false;
   if (cmd->render_pack.head && cmd->render_pack.head_stream == cs) {
      cmd->render_pack.head = false;
      cmd->render_pack.head_why = "resolve";
   }
   cmd->render_pack.tail_open = false;
   cmd->render_pack.tail_why = "resolve";
   perf_debug(cmd, "Folded trailing vkCmdResolveImage2 into render pass EOT");
   return true;
}

static bool
hk_pending_zs_att_overwrites(const VkRenderingAttachmentInfo *att,
                             const struct hk_image *image)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
      return false;
   if (att->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
       att->loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE)
      return false;
   const VkRenderingAttachmentFlagsInfoKHR *flags =
      vk_find_struct_const(att->pNext, RENDERING_ATTACHMENT_FLAGS_INFO_KHR);
   if (flags && flags->flags)
      return false;

   VK_FROM_HANDLE(hk_image_view, iview, att->imageView);
   return iview->vk.image == &image->vk;
}

/*
 * Dead depth/stencil stores (AGX3).
 *
 * Applications often store depth and/or stencil attachments that are cleared
 * again before anything reads them; Minecraft stores its depth image at the
 * end of every pass and clears the whole image with vkCmdClearDepthStencilImage
 * before the next one (hk_defer_clear() kills the pending store there), and
 * modern D3D11/D3D12/Vulkan engines use combined D32S8 attachments the same
 * way. When the next pass begins with that whole image as its depth and/or
 * stencil attachment, cleared or with undefined contents, over its whole area,
 * and nothing recorded between the two passes could read the image, those
 * overwritten aspect stores are unobservable: drop them, and with them any
 * empty tiles they alone required.
 */
static void
hk_take_pending_z_store(struct hk_cmd_buffer *cmd,
                        const VkRenderingInfo *info)
{
   struct hk_pending_z_store *p = &cmd->state.pending_z_store;
   if (likely(!p->cs))
      return;

   const struct hk_image *image = p->image;
   if (!(info->flags & VK_RENDERING_RESUMING_BIT) && !info->viewMask &&
       info->renderArea.offset.x == 0 && info->renderArea.offset.y == 0 &&
       info->renderArea.extent.width >= image->vk.extent.width &&
       info->renderArea.extent.height >= image->vk.extent.height) {
      VkImageAspectFlags kill = 0;
      if (hk_pending_zs_att_overwrites(info->pDepthAttachment, image))
         kill |= VK_IMAGE_ASPECT_DEPTH_BIT;
      if (hk_pending_zs_att_overwrites(info->pStencilAttachment, image))
         kill |= VK_IMAGE_ASPECT_STENCIL_BIT;
      if (kill)
         hk_kill_pending_z_store_aspects(cmd, kill);
   }

   p->cs = NULL;
}

static bool
hk_heap_ring_enabled(const struct hk_device *dev)
{
   return agx_chip_native_or_m5(dev->dev.chip);
}

static uint64_t
hk_heap_base(const struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct agx_bo *bo =
      __atomic_load_n(&dev->heap_slots[cmd->heap_slot], __ATOMIC_ACQUIRE);
   assert(bo && "heap consumers require checked preparation/admission");
   return bo->va->addr;
}

static size_t
hk_heap_size(const struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct agx_bo *bo =
      __atomic_load_n(&dev->heap_slots[cmd->heap_slot], __ATOMIC_ACQUIRE);
   assert(bo && "heap consumers require checked preparation/admission");
   return bo->size;
}

static VkResult
hk_device_alloc_geometry_heap_slot_locked(struct hk_device *dev, uint8_t slot)
{
   simple_mtx_assert_locked(&dev->heap_lock);
   assert(slot < HK_HEAP_SLOTS && !dev->heap_slots[slot]);

   perf_debug_dev(&dev->dev, "Allocating geometry heap slot %u", slot);

   const size_t size = HK_GEOMETRY_HEAP_SIZE_B;
   struct agx_bo *heap =
      agx_bo_create(&dev->dev, size, 0, 0, "Geometry heap");
   if (!heap)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   /* The geometry state buffer is initialized here and then is treated by
    * the CPU as rodata, even though the GPU uses it for scratch internally.
    * A slot allocated again after a trim gets its new address here; no
    * command buffer holds it, so the GPU is not using its descriptor.
    */
   struct poly_heap *map = agx_bo_map(dev->rodata.heap_bo);
   if (!map) {
      agx_bo_unreference(&dev->dev, heap);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   map[slot] = (struct poly_heap){
      .base = heap->va->addr,
      .size = size,
   };
   __atomic_store_n(&dev->heap_slots[slot], heap, __ATOMIC_RELEASE);
   return VK_SUCCESS;
}

/*
 * Allocating the geometry heap is a 128 MB agx_bo_create(), measured at 15.5 ms
 * on G17P: the kernel has to find and zero the pages.  Every consumer of the
 * heap is reached from a draw, so pre-warming slot 0 on pipeline creation
 * avoids stalling in the middle of the first draw that needs it. Additional
 * ring slots are allocated lazily when selected.
 */
VkResult
hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   if (likely(__atomic_load_n(&dev->heap_slots[0], __ATOMIC_ACQUIRE) != NULL))
      return VK_SUCCESS;

   simple_mtx_lock(&dev->heap_lock);
   VkResult result = dev->heap_slots[0]
                        ? VK_SUCCESS
                        : hk_device_alloc_geometry_heap_slot_locked(dev, 0);
   simple_mtx_unlock(&dev->heap_lock);
   return result;
}

bool
hk_device_has_single_heap_queue(struct hk_device *dev)
{
   const struct hk_physical_device *pdev = hk_device_physical(dev);
   const struct vk_queue *heap_backing = NULL;

   vk_foreach_queue(iter, &dev->vk) {
      if (iter->queue_family_index >= pdev->queue_family_count)
         continue;

      const struct hk_queue_family *family =
         &pdev->queue_families[iter->queue_family_index];
      if (!(family->queue_flags & VK_QUEUE_GRAPHICS_BIT) ||
          iter->index_in_family >= family->queue_count)
         continue;

      const struct vk_queue *backing =
         vk_queue_is_emulated(iter) ? iter->real_queue : iter;
      if (!backing || (heap_backing && heap_backing != backing))
         return false;
      heap_backing = backing;
   }

   return heap_backing != NULL;
}

static VkResult
hk_cmd_next_heap_slot(struct hk_device *dev, uint8_t *slot_out)
{
   simple_mtx_lock(&dev->heap_lock);
   uint8_t slot = dev->heap_next_slot;
   dev->heap_next_slot = (slot + 1) % HK_HEAP_SLOTS;

   VkResult result = VK_SUCCESS;
   if (!dev->heap_slots[slot])
      result = hk_device_alloc_geometry_heap_slot_locked(dev, slot);
   simple_mtx_unlock(&dev->heap_lock);

   /* Preserve the round-robin ring's slot-0 fallback on allocation failure. */
   if (result != VK_SUCCESS && slot != 0) {
      slot = 0;
      result = hk_device_ensure_geometry_heap(dev);
   }

   *slot_out = slot;
   return result;
}

/* Slots other than 0 idle this long are released. The BO cache keeps a
 * released BO about a second more (agx_bo.c), so a slot needed again soon is
 * a cache hit rather than a new 128 MiB allocation. */
#define HK_HEAP_SLOT_IDLE_NS (1000ll * 1000 * 1000)

/* heap_idle_extra counts exactly the allocated, unleased slots other than 0,
 * and each of those has the time its last lease ended. */
static void
hk_device_check_heap_slots_locked(struct hk_device *dev)
{
#ifndef NDEBUG
   simple_mtx_assert_locked(&dev->heap_lock);
   assert(dev->heap_slot_reuse_enabled);
   uint32_t idle = 0;
   for (unsigned s = 1; s < HK_HEAP_SLOTS; ++s) {
      if (dev->heap_slots[s] && !dev->heap_leases[s]) {
         assert(dev->heap_idle_ns[s] != 0);
         idle++;
      }
   }
   assert(idle == p_atomic_read(&dev->heap_idle_extra));
#endif
}

static void
hk_device_trim_heap_slots_locked(struct hk_device *dev, int64_t now_ns)
{
   simple_mtx_assert_locked(&dev->heap_lock);

   /* Work of a lost device or VM in sticky error may still run after its
    * command buffers are freed (hk_cmd_pending_retain_lost()). */
   if (hk_device_lost_or_vm_error(dev))
      return;

   for (unsigned s = 1; s < HK_HEAP_SLOTS; ++s) {
      if (dev->heap_slots[s] && !dev->heap_leases[s] &&
          now_ns - dev->heap_idle_ns[s] > HK_HEAP_SLOT_IDLE_NS) {
         struct agx_bo *bo = dev->heap_slots[s];
         __atomic_store_n(&dev->heap_slots[s], NULL, __ATOMIC_RELEASE);
         agx_bo_unreference(&dev->dev, bo);
         dev->heap_idle_ns[s] = 0;
         p_atomic_dec(&dev->heap_idle_extra);
      }
   }
   hk_device_check_heap_slots_locked(dev);
}

/*
 * On a single backing graphics queue, a command buffer leases each slot it
 * uses until reset or free, when its recorded commands can no longer run.
 * Prefer an idle allocated slot, then a new slot. If all slots are leased
 * or an allocation fails, pick an allocated slot in ring order starting
 * past the previous claim. hk_sync_heap_slot_used() orders reuse within
 * the backing queue.
 */
static VkResult
hk_cmd_lease_heap_slot(struct hk_cmd_buffer *cmd, uint8_t *slot_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VkResult result = VK_SUCCESS;
   int slot = -1;

   simple_mtx_lock(&dev->heap_lock);
   for (unsigned s = 0; s < HK_HEAP_SLOTS && slot < 0; ++s) {
      if (dev->heap_slots[s] && !dev->heap_leases[s])
         slot = s;
   }
   for (unsigned s = 0; s < HK_HEAP_SLOTS && slot < 0; ++s) {
      if (!dev->heap_slots[s]) {
         result = hk_device_alloc_geometry_heap_slot_locked(dev, s);
         if (result == VK_SUCCESS)
            slot = s;
         break;
      }
   }
   const unsigned start = dev->heap_next_slot % HK_HEAP_SLOTS;
   for (unsigned i = 0; i < HK_HEAP_SLOTS && slot < 0; ++i) {
      unsigned s = (start + i) % HK_HEAP_SLOTS;
      if (dev->heap_slots[s])
         slot = s;
   }
   if (slot >= 0) {
      dev->heap_next_slot = (slot + 1) % HK_HEAP_SLOTS;
      if (!(cmd->heap_leased & BITFIELD_BIT(slot))) {
         if (dev->heap_leases[slot]++ == 0 && dev->heap_idle_ns[slot]) {
            dev->heap_idle_ns[slot] = 0;
            if (slot > 0)
               p_atomic_dec(&dev->heap_idle_extra);
         }
         cmd->heap_leased |= BITFIELD_BIT(slot);
      }
   }
   hk_device_check_heap_slots_locked(dev);
   simple_mtx_unlock(&dev->heap_lock);

   if (slot < 0)
      return result;
   *slot_out = slot;
   return VK_SUCCESS;
}

void
hk_cmd_release_heap_slots(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->heap_slot_reuse_enabled ||
       (!cmd->heap_leased && !p_atomic_read(&dev->heap_idle_extra)))
      return;

   simple_mtx_lock(&dev->heap_lock);
   const int64_t now_ns = os_time_get_nano();
   u_foreach_bit(s, cmd->heap_leased) {
      assert(dev->heap_leases[s] > 0);
      if (--dev->heap_leases[s] == 0) {
         dev->heap_idle_ns[s] = now_ns;
         if (s > 0)
            p_atomic_inc(&dev->heap_idle_extra);
      }
   }
   cmd->heap_leased = 0;
   hk_device_trim_heap_slots_locked(dev, now_ns);
   simple_mtx_unlock(&dev->heap_lock);
}

bool
hk_cmd_ensure_geometry_heap(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!cmd->heap_slot_assigned) {
      uint8_t slot = 0;
      VkResult result;
      if (!hk_heap_ring_enabled(dev))
         result = hk_device_ensure_geometry_heap(dev);
      else if (dev->heap_slot_reuse_enabled)
         result = hk_cmd_lease_heap_slot(cmd, &slot);
      else
         result = hk_cmd_next_heap_slot(dev, &slot);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return false;
      }
      cmd->heap_slot = slot;
      cmd->heap_slot_assigned = true;
   }
   return true;
}

static uint64_t
hk_heap(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   assert(cmd->heap_slot_assigned &&
          __atomic_load_n(&dev->heap_slots[cmd->heap_slot], __ATOMIC_ACQUIRE) &&
          "heap consumers require checked preparation/admission");

   /* We need to free all allocations after each command buffer execution */
   if (!cmd->uses_heap) {
      perf_debug(cmd, "Freeing heap");
      const uint8_t slot = cmd->heap_slot;
      const uint64_t addr =
         dev->rodata.heap + (uint64_t)slot * sizeof(struct poly_heap);
      if (hk_heap_ring_enabled(dev)) {
         hk_sync_heap_slot_used(cmd, slot);
         hk_queue_reset_heap(cmd, addr);
      } else {
         /* One device-wide bump allocator: every pass that uses it runs after
          * every earlier stream and its free runs after the pass. */
         hk_sync_heap_used(cmd);

         /* Zeroing the allocated index frees everything */
         hk_queue_reset_heap(cmd, addr);
      }

      cmd->uses_heap = true;
   }

   return dev->rodata.heap + (uint64_t)cmd->heap_slot * sizeof(struct poly_heap);
}

static uint64_t
hk_index_buffer(uint64_t index_buffer, uint size_el, uint offset_el,
                uint elsize_B)
{
   if (offset_el < size_el)
      return index_buffer + (offset_el * elsize_B);
   else
      return AGX_ZERO_PAGE_ADDRESS;
}

static uint64_t
hk_upload_vertex_params(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   const uint32_t wg_size[3] = {64, 1, 1};

   struct poly_vertex_params params;
   poly_vertex_params_init(&params, 0, wg_size);

   /* XXX: We should deduplicate this logic */
   bool indirect = agx_is_indirect(draw.b) || draw.restart;

   if (!indirect)
      poly_vertex_params_set_draw(&params, draw.b.count[0], draw.b.count[1]);

   if (draw.indexed) {
      unsigned index_size_B = agx_index_size_to_B(draw.index_size);
      unsigned range_el = agx_draw_index_range_el(draw);

      params.index_buffer = hk_index_buffer(agx_draw_index_buffer(draw),
                                            range_el, 0, index_size_B);

      params.index_size_B = index_size_B;
      params.index_buffer_range_el = range_el;
   }

   if (gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY]) {

      struct hk_shader *vs = hk_bound_sw_vs(gfx);
      params.outputs = vs->b.info.outputs;

      if (!indirect) {
         uint32_t verts = draw.b.count[0], instances = draw.b.count[1];
         unsigned vb_size =
            poly_tcs_in_size(verts * instances, vs->b.info.outputs);

         /* Allocate if there are any outputs, or use the null sink to trap
          * reads if there aren't. Those reads are undefined but should not
          * fault. Affects:
          *
          *    dEQP-VK.pipeline.monolithic.no_position.explicit_declarations.basic.single_view.v0_g1
          */
         params.output_buffer = vb_size ? hk_pool_alloc(cmd, vb_size, 4).gpu
                                        : AGX_SCRATCH_PAGE_ADDRESS;
      }
   }

   desc->root.draw.vertex_outputs = params.outputs;

   return hk_pool_upload(cmd, &params, sizeof(params), 8);
}

static enum mesa_prim
hk_gs_in_prim(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];

   if (tes != NULL)
      return gfx->tess.prim;
   else
      return vk_topology_to_mesa(dyn->ia.primitive_topology);
}

static enum mesa_prim
hk_rast_prim(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   if (gs != NULL) {
      return gs->variants[HK_GS_VARIANT_RAST].info.gs.mode;
   } else {
      switch (dyn->ia.primitive_topology) {
      case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
         return MESA_PRIM_LINES;
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
         return MESA_PRIM_TRIANGLES;
      default:
         return hk_gs_in_prim(cmd);
      }
   }
}

static uint64_t
hk_upload_geometry_params(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct hk_shader *fs = hk_bound_fs(cmd);
   struct hk_shader *count = hk_count_gs_variant(gs);

   /* XXX: We should deduplicate this logic */
   bool indirect = agx_is_indirect(draw.b) ||
                   gfx->shaders[MESA_SHADER_TESS_EVAL] || draw.restart;
   enum mesa_prim mode = hk_gs_in_prim(cmd);

   if (draw.restart) {
      mode = u_decomposed_prim(mode);
   }

   const uint32_t wg_size[3] = {64, 1, 1};

   struct poly_geometry_params params;
   poly_geometry_params_init(&params, mode, wg_size);

   params.flat_outputs = fs->info.fs.interp.flat;

   if (gfx->xfb_enabled) {
      for (unsigned i = 0; i < ARRAY_SIZE(gfx->xfb); ++i) {
         params.xfb_base_original[i] = gfx->xfb[i].addr;
         params.xfb_size[i] = gfx->xfb[i].range;
         params.xfb_offs_ptrs[i] = gfx->xfb_offsets + i * sizeof(uint32_t);
      }
   } else {
      for (unsigned i = 0; i < ARRAY_SIZE(gfx->xfb); ++i) {
         params.xfb_offs_ptrs[i] = AGX_ZERO_PAGE_ADDRESS;
         params.xfb_base_original[i] = AGX_ZERO_PAGE_ADDRESS;
         params.xfb_size[i] = 0;
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(gfx->xfb_query); ++i) {
      uint64_t q = gfx->xfb_query[i];

      if (q) {
         params.xfb_prims_generated_counter[i] = q;
         params.prims_generated_counter[i] = q + sizeof(uint64_t);
      } else {
         params.xfb_prims_generated_counter[i] = AGX_SCRATCH_PAGE_ADDRESS;
         params.prims_generated_counter[i] = AGX_SCRATCH_PAGE_ADDRESS;
      }

      const uint64_t generated = hk_prims_generated_addr(cmd, i);
      params.query_prims_generated_counter[i] =
         generated ? generated : AGX_SCRATCH_PAGE_ADDRESS;

      /* TODO: Optimize out? */
      params.xfb_overflow[i] = AGX_SCRATCH_PAGE_ADDRESS;
   }

   /* TODO: Optimize out? */
   params.xfb_any_overflow = AGX_SCRATCH_PAGE_ADDRESS;

   /* Calculate input primitive count for direct draws, and allocate the vertex
    * & count buffers. GPU calculates and allocates for indirect draws.
    */
   params.count_buffer_stride = count->info.gs.count_words * 4;

   if (!count->info.gs.prefix_sum && params.count_buffer_stride) {
      struct agx_ptr T = hk_pool_alloc(cmd, 16, 4);
      memset(T.cpu, 0, 16);
      params.count_buffer = T.gpu;
   }

   struct poly_gs_info *gsi = &count->info.gs;

   if (indirect) {
      if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         /* Need to allocate heap if we haven't yet */
         hk_heap(cmd);

         cmd->geom_index_buffer = hk_heap_base(cmd);
         cmd->geom_index_count = hk_heap_size(cmd);
      } else {
         cmd->geom_index_count =
            poly_gs_rast_vertices(gsi->shape, gsi->max_indices, 1, 0);
      }
   } else {
      poly_geometry_params_set_draw(&params, mode, gsi->shape, gsi->max_indices,
                                    draw.b.count[0], draw.b.count[1]);

      unsigned size = params.input_primitives * params.count_buffer_stride;
      if (count->info.gs.prefix_sum && size) {
         params.count_buffer = hk_pool_alloc(cmd, size, 4).gpu;
      }

      cmd->geom_index_count = params.draw.index_count;
      cmd->geom_instance_count = params.draw.instance_count;

      if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         params.output_index_buffer =
            hk_pool_alloc(cmd, cmd->geom_index_count * 4, 4).gpu;

         cmd->geom_index_buffer = params.output_index_buffer;
      }
   }

   if (gsi->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      cmd->geom_index_buffer =
         hk_pool_upload(cmd, count->info.gs.topology, gsi->max_indices * 4, 4);
   }

   return hk_pool_upload(cmd, &params, sizeof(params), 8);
}

static void
hk_init_tess_params(struct hk_cmd_buffer *cmd, struct poly_tess_params *out)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *tcs = hk_only_variant(gfx->shaders[MESA_SHADER_TESS_CTRL]);

   enum poly_tess_partitioning partitioning =
      gfx->tess.info.spacing == TESS_SPACING_EQUAL
         ? POLY_TESS_PARTITIONING_INTEGER
      : gfx->tess.info.spacing == TESS_SPACING_FRACTIONAL_ODD
         ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
         : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;

   *out = (struct poly_tess_params){
      .heap = hk_heap(cmd),
      .tcs_stride_el = tcs->info.tess.tcs_output_stride / 4,
      .statistic = hk_pipeline_stat_addr(
         cmd,
         VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT),

      .input_patch_size = dyn->ts.patch_control_points,
      .output_patch_size = tcs->info.tess.tcs_output_patch_size,
      .tcs_patch_constants = tcs->info.tess.tcs_nr_patch_outputs,
      .tcs_per_vertex_outputs = tcs->info.tess.tcs_per_vertex_outputs,
      .partitioning = partitioning,
      .points_mode = gfx->tess.info.points,
      .isolines = gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES,
   };

   if (!out->points_mode && gfx->tess.info.mode != TESS_PRIMITIVE_ISOLINES) {
      out->ccw = gfx->tess.info.ccw;
      out->ccw ^=
         dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
   }

   /* heap is allocated by hk_heap */
   out->patch_coord_buffer = hk_heap_base(cmd);
}

static void
hk_upload_tess_params(struct hk_cmd_buffer *cmd, struct poly_tess_params *out,
                      struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   hk_init_tess_params(cmd, out);

   uint32_t draw_stride_el = 5;
   size_t draw_stride_B = draw_stride_el * sizeof(uint32_t);

   if (!agx_is_indirect(draw.b)) {
      unsigned in_patches = draw.b.count[0] / out->input_patch_size;
      unsigned unrolled_patches = in_patches * draw.b.count[1];

      uint32_t alloc = 0;
      uint32_t tcs_out_offs = alloc;
      alloc += unrolled_patches * out->tcs_stride_el * sizeof(uint32_t);

      uint32_t patch_coord_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      uint32_t count_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      /* Single API draw */
      uint32_t draw_offs = alloc;
      alloc += draw_stride_B;

      struct agx_ptr blob = hk_pool_alloc(cmd, alloc, 4);
      out->tcs_buffer = blob.gpu + tcs_out_offs;
      out->patches_per_instance = in_patches;
      out->coord_allocs = blob.gpu + patch_coord_offs;
      out->nr_patches = unrolled_patches;
      out->out_draws = blob.gpu + draw_offs;
      out->counts = blob.gpu + count_offs;
   } else {
      /* Allocate 3x indirect global+local grids for VS/TCS/tess */
      uint32_t grid_stride = sizeof(uint32_t) * 6;
      gfx->tess.grids = hk_pool_alloc(cmd, grid_stride * 3, 4).gpu;

      out->out_draws = hk_pool_alloc(cmd, draw_stride_B, 4).gpu;
   }

   gfx->tess.out_draws = out->out_draws;
}

static struct hk_api_shader *
hk_build_meta_shader_locked(struct hk_device *dev, struct hk_internal_key *key,
                            hk_internal_builder_t builder, VkResult *result)
{
   /* Try to get the cached shader */
   struct hash_entry *ent = _mesa_hash_table_search(dev->kernels.ht, key);
   if (ent)
      return ent->data;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, NULL);
   builder(&b, key->key);

   const struct vk_pipeline_robustness_state rs = {
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
   };

   struct vk_shader_compile_info info = {
      .stage = b.shader->info.stage,
      .nir = b.shader,
      .robustness = &rs,
   };

   hk_preprocess_nir_internal(dev->vk.physical, b.shader);

   struct hk_api_shader *s;
   *result = hk_compile_shader(dev, &info, NULL, NULL, NULL, &s);
   if (*result != VK_SUCCESS)
      return NULL;

   /* ..and cache it before we return. The key is on the stack right now, so
    * clone it before using it as a hash table key. The clone is logically owned
    * by the hash table.
    */
   size_t total_key_size = sizeof(*key) + key->key_size;
   void *cloned_key = ralloc_memdup(dev->kernels.ht, key, total_key_size);

   _mesa_hash_table_insert(dev->kernels.ht, cloned_key, s);
   return s;
}

/* On failure returns NULL and sets *result to the compile error, which can be
 * an out-of-memory error under memory pressure.
 */
struct hk_api_shader *
hk_meta_shader(struct hk_device *dev, hk_internal_builder_t builder, void *data,
               size_t data_size, VkResult *result)
{
   *result = VK_SUCCESS;
   size_t total_key_size = sizeof(struct hk_internal_key) + data_size;

   struct hk_internal_key *key = alloca(total_key_size);
   memset(key, 0, total_key_size);
   key->builder = builder;
   key->key_size = data_size;

   if (data_size)
      memcpy(key->key, data, data_size);

   simple_mtx_lock(&dev->kernels.lock);
   struct hk_api_shader *s =
      hk_build_meta_shader_locked(dev, key, builder, result);
   simple_mtx_unlock(&dev->kernels.lock);

   return s;
}

static struct agx_draw
hk_draw_as_indexed_indirect(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   assert(draw.indexed);

   if (agx_is_indirect(draw.b))
      return draw;

   VkDrawIndexedIndirectCommand desc = {
      .indexCount = draw.b.count[0],
      .instanceCount = draw.b.count[1],
      .firstIndex = draw.start,
      .vertexOffset = draw.index_bias,
      .firstInstance = draw.start_instance,
   };

   return agx_draw_indexed_indirect(
      hk_pool_upload(cmd, &desc, sizeof(desc), 4), draw.index_buffer,
      draw.index_buffer_range_B, draw.index_size, draw.restart);
}

static struct agx_draw
hk_draw_without_restart(struct hk_cmd_buffer *cmd, struct agx_draw draw,
                        uint32_t draw_count)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   perf_debug(cmd, "Unrolling primitive restart due to GS/XFB");

   /* The unroll kernel assumes an indirect draw. Synthesize one if needed */
   draw = hk_draw_as_indexed_indirect(cmd, draw);

   /* Next, we unroll the index buffer used by the indirect draw */
   enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);

   assert(draw_count == 1 && "TODO: multidraw");

   struct libagx_unroll_restart_args ia = {
      .heap = hk_heap(cmd),
      .index_buffer = draw.index_buffer,
      .in_draw = draw.b.ptr,
      .out_draw = hk_pool_alloc(cmd, 5 * sizeof(uint32_t) * draw_count, 4).gpu,
      .max_draws = 1 /* TODO: MDI */,
      .restart_index = dyn->ia.primitive_restart_index,
      .index_buffer_size_el = agx_draw_index_range_el(draw),
      .index_size_log2 = draw.index_size,
      .flatshade_first =
         dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
   };

   libagx_unroll_restart_struct(cmd, agx_1d(1024 * draw_count),
                                AGX_BARRIER_ALL | AGX_PREGFX, ia,
                                poly_compact_prim(prim));

   return agx_draw_indexed_indirect(ia.out_draw, hk_heap_base(cmd),
                                    hk_heap_size(cmd), draw.index_size,
                                    false /* restart */);
}

static struct hk_cs *
hk_refresh_pre_gfx_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (hk_cmd_buffer_device(cmd)->dev.chip != AGX_CHIP_G18G)
      return cs;
   return hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
}

static __attribute__((hot)) struct agx_draw
hk_launch_gs_prerast(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     struct agx_draw draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct agx_grid grid_vs, grid_gs;

   struct hk_shader *vs = hk_bound_sw_vs_before_gs(gfx);
   struct hk_shader *main = hk_main_gs_variant(gs);
   struct hk_shader *count = hk_count_gs_variant(gs);
   struct hk_shader *pre_gs = hk_pre_gs_variant(gs);

   uint64_t vertex_params = desc->root.draw.vertex_params;
   uint64_t geometry_params = desc->root.draw.geometry_params;
   unsigned count_words = count->info.gs.count_words;
   struct agx_workgroup wg = agx_workgroup(64, 1, 1);

   if (false /* TODO */)
      perf_debug(cmd, "Transform feedbck");
   else if (count_words)
      perf_debug(cmd, "Geometry shader with counts");
   else
      perf_debug(cmd, "Geometry shader without counts");

   enum mesa_prim mode = hk_gs_in_prim(cmd);

   if (draw.restart) {
      draw = hk_draw_without_restart(cmd, draw, 1);
      mode = u_decomposed_prim(mode);
   }

   /* Setup grids */
   if (agx_is_indirect(draw.b)) {
      struct libagx_gs_setup_indirect_args gsi = {
         .heap = hk_heap(cmd),
         .index_buffer = draw.index_buffer,
         .draw = draw.b.ptr,
         .vp = desc->root.draw.vertex_params,
         .p = desc->root.draw.geometry_params,
         .vs_outputs = vs->b.info.outputs,
         .prim = mode,
         .is_prefix_summing = count->info.gs.prefix_sum,
         .max_indices = count->info.gs.max_indices,
         .shape = count->info.gs.shape,
      };

      if (draw.indexed) {
         gsi.index_size_B = agx_index_size_to_B(draw.index_size);
         gsi.index_buffer_range_el = agx_draw_index_range_el(draw);
      }

      libagx_gs_setup_indirect_struct(cmd, agx_1d(1),
                                      AGX_BARRIER_ALL | AGX_PREGFX, gsi);

      grid_vs = agx_grid_indirect_local(
         vertex_params + offsetof(struct poly_vertex_params, grid));

      grid_gs = agx_grid_indirect_local(
         geometry_params + offsetof(struct poly_geometry_params, grid));
   } else {
      grid_vs = grid_gs = draw.b;
      grid_gs.count[0] = u_decomposed_prims_for_vertices(mode, draw.b.count[0]);
   }

   /* A TES with native ray queries is launched with a direct grid bounding
    * the tessellator's output; the kernel skips threads past the real count
    * (hk_nir_lower_tes_variant()). See hk_tes_direct_query_threads(). */
   if (gfx->shaders[MESA_SHADER_TESS_EVAL] && gfx->tess.tes_direct_threads &&
       vs->b.info.uses_ray_traversal)
      grid_vs = agx_1d(gfx->tess.tes_direct_threads);

   /* Launch the vertex shader first */
   if (agx_chip_agx3_path(dev->dev.chip)) {
      cs = hk_refresh_pre_gfx_cs(cmd, cs);
      if (!cs)
         return (struct agx_draw){0};
      hk_dispatch_with_local_size(cmd, cs, vs, grid_vs, wg);
   } else {
      hk_reserve_scratch(cmd, cs, vs);
      hk_dispatch_with_usc(
         dev, cs, &vs->b.info,
         hk_upload_usc_words(cmd, vs,
                             vs->info.stage == MESA_SHADER_VERTEX
                                ? gfx->linked[MESA_SHADER_VERTEX]
                                : vs->only_linked),
         grid_vs, wg);
   }

   /* Transform feedback and various queries require extra dispatching,
    * determine if we need that here.
    */
   VkQueryPipelineStatisticFlagBits gs_queries =
      VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT |
      VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |
      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;

   struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
   bool xfb_or_queries =
      main->info.gs.xfb || (root->draw.pipeline_stats_flags & gs_queries) ||
      hk_prims_generated_active(cmd);

   if (xfb_or_queries) {
      /* If we need counts, launch the count shader and prefix sum the results. */
      if (count_words) {
         perf_debug(dev, "Geometry shader count");
         cs = hk_refresh_pre_gfx_cs(cmd, cs);
         if (!cs)
            return (struct agx_draw){0};
         hk_dispatch_with_local_size(cmd, cs, count, grid_gs, wg);
      }

      if (count->info.gs.prefix_sum) {
         perf_debug(dev, "Geometry shader transform feedback prefix sum");
         libagx_prefix_sum_geom(cmd, agx_1d(1024 * count_words),
                                AGX_BARRIER_ALL | AGX_PREGFX, geometry_params);
      }

      /* Transform feedback / query program */
      perf_debug(dev, "Transform feedback / geometry query");
      cs = hk_refresh_pre_gfx_cs(cmd, cs);
      if (!cs)
         return (struct agx_draw){0};
      hk_dispatch_with_local_size(cmd, cs, pre_gs, agx_1d(1),
                                  agx_workgroup(1, 1, 1));
   }

   /* Pre-rast geometry shader */
   cs = hk_refresh_pre_gfx_cs(cmd, cs);
   if (!cs)
      return (struct agx_draw){0};
   hk_dispatch_with_local_size(cmd, cs, main, grid_gs, wg);

   if (poly_gs_indexed(count->info.gs.shape)) {
      enum agx_index_size index_size =
         agx_translate_index_size(poly_gs_index_size(count->info.gs.shape));

      if (agx_is_indirect(draw.b)) {
         return agx_draw_indexed_indirect(
            geometry_params + offsetof(struct poly_geometry_params, draw),
            cmd->geom_index_buffer, cmd->geom_index_count, index_size, true);
      } else {
         return agx_draw_indexed(cmd->geom_index_count,
                                 cmd->geom_instance_count, 0, 0, 0,
                                 cmd->geom_index_buffer,
                                 cmd->geom_index_count * 4, index_size, true);
      }
   } else {
      if (agx_is_indirect(draw.b)) {
         return agx_draw_indirect(geometry_params +
                                  offsetof(struct poly_geometry_params, draw));
      } else {
         return (struct agx_draw){
            .b = agx_3d(cmd->geom_index_count, cmd->geom_instance_count, 1),
         };
      }
   }
}

/*
 * On G17P, TES ray queries read back zero both from the post-tessellation
 * vertex program (an indexed indirect draw) and from Poly's TES-before-GS
 * kernel (an indirect dispatch), even with a null acceleration structure.
 * Queries issued from direct draws and dispatches (VS, TCS, GS, compute)
 * work, and no other launch property distinguishes the TES. Give the TES
 * kernel a direct grid: the tessellator decides the invocation count on the
 * GPU, but every patch emits at most HK_TES_MAX_PATCH_INDICES of them, and
 * the kernel skips invocations past the count it is given. Indirect API
 * draws keep the indirect grid.
 */
#define HK_TES_MAX_PATCH_INDICES (4u * 64u * 64u * 3u)
#define HK_TES_DIRECT_QUERY_MAX_THREADS (1u << 24)

static uint32_t
hk_tes_direct_query_threads(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *tes = hk_bound_sw_vs_before_gs(gfx);
   const uint32_t patch_size =
      cmd->vk.dynamic_graphics_state.ts.patch_control_points;

   if (!tes || !tes->compiled || !tes->info.agx3_gen1_fragment_rq ||
       !hk_tes_ray_queries_in_compute(hk_cmd_buffer_device(cmd)) ||
       agx_is_indirect(draw.b) || !patch_size)
      return 0;

   const uint64_t threads = (uint64_t)(draw.b.count[0] / patch_size) *
                            draw.b.count[1] * HK_TES_MAX_PATCH_INDICES;
   return threads && threads <= HK_TES_DIRECT_QUERY_MAX_THREADS ? threads : 0;
}

static __attribute__((hot)) struct agx_draw
hk_launch_tess(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
               struct agx_draw draw, uint64_t c_prims, uint64_t c_inv,
               uint64_t prims_generated, bool batch)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct agx_grid grid_vs, grid_tcs, grid_tess;

   struct hk_shader *vs = hk_bound_sw_vs(gfx);
   struct hk_shader *tcs = hk_only_variant(gfx->shaders[MESA_SHADER_TESS_CTRL]);

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t input_patch_size = dyn->ts.patch_control_points;
   uint64_t state = gfx->descriptors.root.draw.tess_params;
   struct hk_tess_info info = gfx->tess.info;

   perf_debug(cmd, "Tessellation");

   uint64_t tcs_stat = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT);

   /* Setup grids */
   if (agx_is_indirect(draw.b)) {
      perf_debug(cmd, "Indirect tessellation");

      struct libagx_tess_setup_indirect_args args = {
         .p = state,
         .grids = gfx->tess.grids,
         .indirect = draw.b.ptr,
         .vp = gfx->descriptors.root.draw.vertex_params,
         .vertex_outputs = vs->b.info.outputs,
         .tcs_statistic = hk_pipeline_stat_addr(
            cmd,
            VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT),
      };

      if (draw.indexed) {
         args.in_index_buffer = draw.index_buffer;
         args.in_index_size_B = agx_index_size_to_B(draw.index_size);
         args.in_index_buffer_range_el = agx_draw_index_range_el(draw);
      }

      libagx_tess_setup_indirect_struct(cmd, agx_1d(1),
                                        AGX_BARRIER_ALL | AGX_PREGFX, args);

      uint32_t grid_stride = sizeof(uint32_t) * 6;
      grid_vs = agx_grid_indirect_local(gfx->tess.grids + 0 * grid_stride);
      grid_tcs = agx_grid_indirect_local(gfx->tess.grids + 1 * grid_stride);
      grid_tess = agx_grid_indirect_local(gfx->tess.grids + 2 * grid_stride);
   } else {
      uint32_t patches = draw.b.count[0] / input_patch_size;
      grid_vs = grid_tcs = draw.b;

      grid_tcs.count[0] = patches * tcs->info.tess.tcs_output_patch_size;
      grid_tess = agx_1d(patches * draw.b.count[1]);

      /* TCS invocation counter increments once per-patch */
      if (hk_stat_enabled(tcs_stat)) {
         perf_debug(cmd, "Direct TCS statistic");
         libagx_increment_statistic(
            cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, tcs_stat, patches);
      }
   }

   if (batch) {
      hk_launch_tess_batched(cmd, vs, tcs, grid_vs, grid_tcs, grid_tess, info,
                             state);
   } else if (agx_chip_agx3_path(dev->dev.chip)) {
      cs = hk_refresh_pre_gfx_cs(cmd, cs);
      if (!cs)
         return (struct agx_draw){0};
      hk_dispatch_with_local_size(cmd, cs, vs, grid_vs,
                                  agx_workgroup(64, 1, 1));
      cs = hk_refresh_pre_gfx_cs(cmd, cs);
      if (!cs)
         return (struct agx_draw){0};
      hk_dispatch_with_local_size(
         cmd, cs, tcs, grid_tcs,
         agx_workgroup(tcs->info.tess.tcs_output_patch_size, 1, 1));
   } else {
      /* Legacy launches do not reserve scratch in hk_dispatch_with_usc(). */
      hk_reserve_scratch(cmd, cs, vs);
      hk_reserve_scratch(cmd, cs, tcs);
      hk_dispatch_with_usc(
         dev, cs, &vs->b.info,
         hk_upload_usc_words(cmd, vs, gfx->linked[MESA_SHADER_VERTEX]),
         grid_vs, agx_workgroup(64, 1, 1));

      hk_dispatch_with_usc(
         dev, cs, &tcs->b.info,
         hk_upload_usc_words(cmd, tcs, tcs->only_linked), grid_tcs,
         agx_workgroup(tcs->info.tess.tcs_output_patch_size, 1, 1));
   }

   /* First generate counts, then prefix sum them, and then tessellate. */
   if (!batch) {
      libagx_tessellate(cmd, grid_tess, AGX_BARRIER_ALL | AGX_PREGFX,
                        info.mode, POLY_TESS_MODE_COUNT, state);
      libagx_prefix_sum_tess(cmd, agx_1d(1024),
                             AGX_BARRIER_ALL | AGX_PREGFX, state, c_prims,
                             c_inv, prims_generated,
                             c_prims || c_inv || prims_generated);
      libagx_tessellate(cmd, grid_tess, AGX_BARRIER_ALL | AGX_PREGFX,
                        info.mode, POLY_TESS_MODE_WITH_COUNTS, state);
   }

   return agx_draw_indexed_indirect(gfx->tess.out_draws, hk_heap_base(cmd),
                                    hk_heap_size(cmd), AGX_INDEX_SIZE_U32,
                                    false);
}

__attribute__((hot)) /* G17P and M5: a mesh shader that spills its output arena
 * (hk_mesh_info::spill_B) holds a slot of the command buffer's pool while a
 * workgroup runs its API body (agx_mesh_spill_claim()). The pool has a slot
 * for every mesh workgroup the GPU runs at once, as the kernel reports it, so
 * a claim normally finds one free at once. Draws recorded earlier keep the
 * pool they were given; a shader with larger slots gets a new one. */
static void
hk_cmd_bind_mesh_spill(struct hk_cmd_buffer *cmd, uint32_t spill_B)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (spill_B > gfx->mesh_spill.stride_B) {
      const uint32_t slots = dev->dev.params.max_mesh_workgroups;
      const uint32_t stride = align(spill_B, 64);
      const uint64_t size = (uint64_t)slots * (stride + 4);
      /* The cache identity keeps spilling shaders to kernels that report
       * the bound; the size check stops a bound too large to allocate. */
      if (!slots || size > UINT32_MAX) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return;
      }
      struct agx_ptr pool = hk_pool_alloc(cmd, size, 64);
      if (!pool.cpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      /* Pool memory is recycled from earlier command buffers: every slot's
       * lock word starts free. */
      memset((uint8_t *)pool.cpu + (size_t)slots * stride, 0, 4 * slots);
      gfx->mesh_spill = (struct agx_mesh_spill_root){
         .pool = pool.gpu, .slots = slots, .stride_B = stride,
      };
   }
   struct hk_descriptor_state *desc = &gfx->descriptors;
   if (memcmp(&desc->root.mesh_spill, &gfx->mesh_spill, sizeof(gfx->mesh_spill))) {
      desc->root.mesh_spill = gfx->mesh_spill;
      hk_root_mark_dirty(desc);
   }
}

void
hk_cmd_bind_graphics_shader(struct hk_cmd_buffer *cmd,
                            const mesa_shader_stage stage,
                            struct hk_api_shader *shader)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   hk_cmd_mark_gfx_used(cmd);

   /* Null fragment shaders are annoying to handle, because we may still need an
    * actual fragment shader to attach a prolog to. Rather than adding special
    * cases, we just bind an empty fragment shader instead of NULL to make
    * everything work correctly.
    */
   if (stage == MESA_SHADER_FRAGMENT && shader == NULL) {
      shader = dev->null_fs;
   }

   /* An M5 shader compiled without sparse-buffer guards is replaced by its
    * guarded twin once the device has created a sparse-residency buffer. */
   if (shader && unlikely(shader->sparse_bda_source) &&
       p_atomic_read(&hk_device_physical(dev)->sparse_bda_residency)) {
      struct hk_api_shader *twin = hk_sparse_bda_twin(dev, shader);
      if (twin)
         shader = twin;
      else
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* A shader compiled without image-view minLod emulation is replaced by its
    * emulating twin once the device has created a view with minLod > base. */
   if (shader && unlikely(shader->min_lod_source) &&
       p_atomic_read(&hk_device_physical(dev)->min_lod_emulation)) {
      struct hk_api_shader *twin = hk_min_lod_twin(dev, shader);
      if (twin)
         shader = twin;
      else
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* A shader compiled without custom-border emulation is replaced by its
    * emulating twin once the device has created a sampler that needs it. */
   if (shader && unlikely(shader->border_source) &&
       p_atomic_read(&hk_device_physical(dev)->border_emulation)) {
      struct hk_api_shader *twin = hk_border_twin(dev, shader);
      if (twin)
         shader = twin;
      else
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   assert(stage < ARRAY_SIZE(cmd->state.gfx.shaders));
   if (cmd->state.gfx.shaders[stage] == shader)
      return;

   if (shader && shader->border_source)
      cmd->state.gfx.border_free_stages |= BITFIELD_BIT(stage);
   else
      cmd->state.gfx.border_free_stages &= ~BITFIELD_BIT(stage);

   if (shader && shader->min_lod_source)
      cmd->state.gfx.min_lod_free_stages |= BITFIELD_BIT(stage);
   else
      cmd->state.gfx.min_lod_free_stages &= ~BITFIELD_BIT(stage);

   if (shader && shader->sparse_bda_source)
      cmd->state.gfx.sparse_bda_free_stages |= BITFIELD_BIT(stage);
   else
      cmd->state.gfx.sparse_bda_free_stages &= ~BITFIELD_BIT(stage);

   /* Any direct stage replacement (shader objects, meta restore, or an
    * internal passthrough GS) invalidates the common runtime's redundant
    * pipeline-bind identity.  A complete pipeline bind sets it again only
    * after every stage and static dynamic state have been restored. */
   cmd->vk.last_graphics_pipeline = NULL;

   cmd->state.gfx.shaders[stage] = shader;

   if (stage == MESA_SHADER_MESH && shader &&
       hk_main_mesh_variant(shader)->info.mesh.spill_B)
      hk_cmd_bind_mesh_spill(cmd, hk_main_mesh_variant(shader)->info.mesh.spill_B);

   /* Whether a bound graphics program writes memory, for render pass
    * continuation (hk_m5_ordered_refusal()). */
   bool writes = false;
   for (unsigned s = 0; s < ARRAY_SIZE(cmd->state.gfx.shaders); ++s) {
      struct hk_api_shader *api = cmd->state.gfx.shaders[s];
      if (!api)
         continue;
      hk_foreach_variant(api, v)
         writes |= v->info.writes_external_memory;
   }
   cmd->state.gfx.shaders_write_memory = writes;
   cmd->state.gfx.shaders_dirty |= BITFIELD_BIT(stage);
   hk_agx3_direct_draw_fast_drop(&cmd->state.gfx);
   cmd->state.gfx.direct_draw_fast.unsupported_linked_vs = NULL;

   if (stage == MESA_SHADER_FRAGMENT)
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
}

/* A G17P fragment shader compiled without its mesh shader draws with the
 * twin built for that mesh shader's per-primitive records. */
static void
hk_select_mesh_fs(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *fs =
      gfx->fbl_fs ? gfx->fbl_fs : gfx->shaders[MESA_SHADER_FRAGMENT];
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];
   struct hk_api_shader *twin = NULL;

   /* A twin compiles custom-border emulation in, so it has no border twin. */
   if (fs->mesh_source && mesh) {
      VkResult result =
         hk_mesh_fs_twin(dev, fs, hk_main_mesh_variant(mesh), &twin);
      /* vkEndCommandBuffer may only report memory errors or VK_ERROR_UNKNOWN;
       * the refusal itself was logged by vk_error. */
      if (result != VK_SUCCESS)
         vk_command_buffer_set_error(
            &cmd->vk, result == VK_ERROR_OUT_OF_HOST_MEMORY ||
                            result == VK_ERROR_OUT_OF_DEVICE_MEMORY
                         ? result
                         : VK_ERROR_UNKNOWN);
   }

   if (gfx->mesh_fs != twin) {
      gfx->mesh_fs = twin;
      gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   }
}

/* A fragment shader whose depth/stencil feedback loop is dynamic draws with
 * its zs_self_dep twin while the loop includes depth or stencil, as a
 * pipeline created with the depth/stencil feedback-loop flag would. */
static void
hk_select_fbl_fs(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *fs = gfx->shaders[MESA_SHADER_FRAGMENT];
   struct hk_api_shader *twin = NULL;

   if (fs->fbl_source &&
       (cmd->vk.dynamic_graphics_state.feedback_loops &
        (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
      twin = hk_fbl_twin(hk_cmd_buffer_device(cmd), fs);
      if (!twin)
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (gfx->fbl_fs != twin) {
      gfx->fbl_fs = twin;
      gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   }
}

static void
hk_flush_shaders(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if ((gfx->shaders_dirty & BITFIELD_BIT(MESA_SHADER_FRAGMENT)) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE))
      hk_select_fbl_fs(cmd);

   if (gfx->shaders_dirty & (BITFIELD_BIT(MESA_SHADER_FRAGMENT) |
                             BITFIELD_BIT(MESA_SHADER_MESH)))
      hk_select_mesh_fs(cmd);

   struct hk_api_shader *fs_obj = hk_bound_fs_obj(gfx);
   const bool sample_variant_dirty = fs_obj->g17p_sample_variants &&
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   if (gfx->shaders_dirty == 0 && !sample_variant_dirty)
      return;

   if (sample_variant_dirty)
      gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);

   /* A multisample variant of a dynamic-sample-count fragment shader is
    * built on its first draw. */
   if (fs_obj->sample_source && IS_SHADER_DIRTY(FRAGMENT)) {
      VkResult result = hk_fs_build_sample_variant(
         hk_cmd_buffer_device(cmd), fs_obj,
         cmd->vk.dynamic_graphics_state.ms.rasterization_samples);
      if (result != VK_SUCCESS)
         vk_command_buffer_set_error(&cmd->vk, result);
   }

   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   /* Geometry shading overrides the restart index, reemit on rebind */
   if (IS_SHADER_DIRTY(GEOMETRY)) {
      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];

      const bool api_gs = gs && !gs->is_passthrough;
      if (desc->root.draw.api_gs != api_gs) {
         desc->root.draw.api_gs = api_gs;
         hk_root_mark_dirty(desc);
      }
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE);
   }

   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *fs = hk_bound_fs(cmd);

   /* A new VS/FS pair or sample-count variant may change interpolation. This
    * assignment does not depend on the fast linked shaders.
    */
   gfx->g17p_smooth_memo.valid = false;
   agx_assign_uvs(&gfx->linked_varyings, &hw_vs->info.uvs,
                  fs->info.fs.interp.flat,
                  fs->info.fs.interp.linear);

   /* The root holds one byte per varying slot while agx_varyings_vs::slots
    * holds unsigned ints, so the table has to be narrowed element by element;
    * a byte copy of the first VARYING_SLOT_MAX bytes of the unsigned array
    * left every slot past POS at the wrong UVS index for any vertex stage
    * that reads its varying placement from the root (shader objects,
    * graphics pipeline libraries). */
   bool uvs_index_changed = false;
   for (unsigned i = 0; i < VARYING_SLOT_MAX; ++i) {
      assert(gfx->linked_varyings.slots[i] <= UINT8_MAX);
      const uint8_t slot = gfx->linked_varyings.slots[i];
      uvs_index_changed |= desc->root.draw.uvs_index[i] != slot;
      desc->root.draw.uvs_index[i] = slot;
   }
   if (uvs_index_changed)
      hk_root_mark_dirty(desc);

   /* Shader replacement changes the logical root only if the selected
    * immutable data address actually changes.  In particular, equivalent
    * shader objects must not clone the root and invalidate both native IOTO
    * programs merely because their API handles differ. */
   const uint64_t vs_constant_data_addr = hk_cmd_upload_constants(
      cmd, hk_any_variant(gfx->shaders[MESA_SHADER_VERTEX]), MESA_SHADER_VERTEX);
   const uint64_t fs_constant_data_addr =
      hk_cmd_upload_constants(cmd, fs, MESA_SHADER_FRAGMENT);
   if (desc->root.draw.vs_constant_data_addr != vs_constant_data_addr) {
      desc->root.draw.vs_constant_data_addr = vs_constant_data_addr;
      hk_root_mark_dirty(desc);
   }
   if (desc->root.draw.fs_constant_data_addr != fs_constant_data_addr) {
      desc->root.draw.fs_constant_data_addr = fs_constant_data_addr;
      hk_root_mark_dirty(desc);
   }
}

static void build_g17p_fs_epilog(nir_builder *b, const void *key_);
static void build_g18_msaa4_fs_epilog(nir_builder *b, const void *key_);
static void build_g18_msaa4_fs_epilog_ex(nir_builder *b,
                                         const struct agx_fs_epilog_key *key,
                                         struct agx_fs_epilog_result *res);
static void build_fs_prolog(nir_builder *b, const void *key);

/* Prolog/epilog parts persist in the device's disk cache. The in-memory
 * table above is per process, so without it every launch would compile each
 * part again on the render thread at the first bind or draw that needed it
 * (~87 compiles for Minecraft even with a warm pipeline cache). The disk key
 * names the builder by a stable id and covers every input of the compile
 * below; the cache identity already carries the build, the GPU and the
 * codegen flags/environment. */

static uint8_t
hk_prolog_epilog_builder_id(hk_internal_builder_t builder)
{
   if (builder == agx_nir_vs_prolog_raw)
      return 1;
   if (builder == agx_nir_vs_prolog)
      return 2;
   if (builder == build_fs_prolog)
      return 3;
   if (builder == build_g17p_fs_epilog)
      return 4;
   if (builder == agx_nir_fs_epilog)
      return 5;
   if (builder == build_g18_msaa4_fs_epilog)
      return 6;
   return 0;
}

static bool
hk_prolog_epilog_disk_key(struct hk_device *dev, const struct hk_internal_key *key,
                          bool preprocess_nir, bool stop, unsigned cf_base,
                          const BITSET_WORD *g17p_tile_partitions,
                          unsigned nr_samples, cache_key out)
{
   struct disk_cache *cache = dev->vk.physical->disk_cache;
   const uint8_t builder = hk_prolog_epilog_builder_id(key->builder);
   if (!cache || !builder)
      return false;

   const struct agx_device_key dk = agx_gather_device_key(&dev->dev);
   struct {
      char magic[8];
      uint32_t builder, stop, preprocess, cf_base, nr_samples, key_size;
      uint32_t chip, encoding, g13x_coherency, soft_fault;
      BITSET_WORD partitions[ARRAY_SIZE(((struct agx_shader_key *)0)->g17p_tile_partitions)];
   } h;
   memset(&h, 0, sizeof(h));
   memcpy(h.magic, "hkpe-v2", 8);
   h.builder = builder;
   h.stop = stop;
   h.preprocess = preprocess_nir;
   h.cf_base = cf_base;
   h.nr_samples = nr_samples;
   h.key_size = key->key_size;
   h.chip = dk.chip;
   h.encoding = dk.encoding;
   h.g13x_coherency = dk.needs_g13x_coherency;
   h.soft_fault = dk.soft_fault;
   if (g17p_tile_partitions)
      memcpy(h.partitions, g17p_tile_partitions, sizeof(h.partitions));

   const size_t size = sizeof(h) + key->key_size;
   uint8_t *buf = alloca(size);
   memcpy(buf, &h, sizeof(h));
   memcpy(buf + sizeof(h), key->key, key->key_size);
   disk_cache_compute_key(cache, buf, size, out);
   return true;
}

struct agx_shader_part *
hk_part_from_blob(const uint8_t *data, size_t size, void *mem_ctx)
{
   struct agx_shader_part *part = NULL;
   struct agx_shader_info info;
   if (size >= sizeof(info)) {
      memcpy(&info, data, sizeof(info));
      /* Subtract: the sum could wrap where size_t is 32 bits. */
      if (info.binary_size == size - sizeof(info) && info.binary_size &&
          agx_shader_part_info_valid(&info)) {
         part = rzalloc(mem_ctx, struct agx_shader_part);
         void *binary = part ? malloc(info.binary_size) : NULL;
         if (binary) {
            part->info = info;
            memcpy(binary, data + sizeof(info), info.binary_size);
            part->binary = binary;
         } else {
            ralloc_free(part);
            part = NULL;
         }
      }
   }
   return part;
}

static struct agx_shader_part *
hk_part_disk_get(struct hk_device *dev, const cache_key disk_key, void *mem_ctx)
{
   size_t size = 0;
   uint8_t *data = disk_cache_get(dev->vk.physical->disk_cache, disk_key, &size);
   if (!data)
      return NULL;

   struct agx_shader_part *part = hk_part_from_blob(data, size, mem_ctx);
   free(data);
   return part;
}

static void
hk_part_disk_put(struct hk_device *dev, const cache_key disk_key,
                 const struct agx_shader_part *part)
{
   const size_t size = sizeof(part->info) + part->info.binary_size;
   uint8_t *data = malloc(size);
   if (!data)
      return;
   memcpy(data, &part->info, sizeof(part->info));
   memcpy(data + sizeof(part->info), part->binary, part->info.binary_size);
   disk_cache_put(dev->vk.physical->disk_cache, disk_key, data, size, NULL);
   free(data);
}

static bool
hk_prolog_epilog_insert(struct hk_device *dev, const struct hk_internal_key *key,
                        struct agx_shader_part *part)
{
   /* The key is on the caller's stack, so clone it before using it as a hash
    * table key. The clone is logically owned by the hash table. */
   size_t total_key_size = sizeof(*key) + key->key_size;
   void *cloned_key = ralloc_memdup(dev->prolog_epilog.ht, key, total_key_size);
   if (!cloned_key)
      return false;

   _mesa_hash_table_insert(dev->prolog_epilog.ht, cloned_key, part);
   return true;
}

static unsigned
hk_g17p_count_intrinsics(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
   }
   return count;
}

static struct agx_shader_part *
hk_get_prolog_epilog_locked(struct hk_device *dev, struct hk_internal_key *key,
                            hk_internal_builder_t builder, bool preprocess_nir,
                            bool stop, unsigned cf_base,
                            const BITSET_WORD *g17p_tile_partitions,
                            unsigned nr_samples)
{
   /* Try to get the cached shader */
   struct hash_entry *ent = _mesa_hash_table_search(dev->prolog_epilog.ht, key);
   if (ent)
      return ent->data;

   cache_key disk_key;
   const bool disk =
      hk_prolog_epilog_disk_key(dev, key, preprocess_nir, stop, cf_base,
                                g17p_tile_partitions, nr_samples, disk_key);
   struct agx_shader_part *cached =
      disk ? hk_part_disk_get(dev, disk_key, dev->prolog_epilog.ht) : NULL;
   if (cached) {
      if (hk_prolog_epilog_insert(dev, key, cached))
         return cached;
      free(cached->binary);
      ralloc_free(cached);
      return NULL;
   }

   nir_builder b = nir_builder_init_simple_shader(0, &agx_nir_options, NULL);
   struct agx_fs_epilog_result epilog_res = {0};
   if (builder == build_g17p_fs_epilog)
      agx_nir_fs_epilog_g17p_ex(
         &b, (const struct agx_fs_epilog_key *)key->key, &epilog_res);
   else if (builder == build_g18_msaa4_fs_epilog)
      build_g18_msaa4_fs_epilog_ex(
         &b, (const struct agx_fs_epilog_key *)key->key, &epilog_res);
   else if (builder == agx_nir_fs_epilog)
      agx_nir_fs_epilog_ex(
         &b, (const struct agx_fs_epilog_key *)key->key, &epilog_res);
   else
      builder(&b, key->key);

   if (preprocess_nir)
      agx_preprocess_nir(b.shader);

   /* A pixel-shaded multisample epilog that reads the tile (blending, for
    * one) is wrapped in the sample loop, which preprocessing unrolls --
    * depth/stencil write included. Each sample's
    * Z/S write then sits between the colour transactions of the samples
    * around it, a shape the G17P pixel protocol cannot express, and the
    * epilog fails to compile (any 2x/4x draw that blends and writes
    * FragDepth or FragStencilRef: VK_ERROR_FEATURE_NOT_PRESENT at
    * vkEndCommandBuffer). The same unrolling clones an API sample mask's
    * coverage update into every sample, and each clone takes class 1 again
    * after the colour classes are held, which hangs the 3D pipeline under
    * concurrency (agx_nir_hoist_g17p_zs_writes). The sample-shaded epilog
    * hoists its per-sample writes and kills into the one leading class-1
    * transaction; do the same here for every epilog left with several. */
   if (builder == build_g17p_fs_epilog &&
       !((const struct agx_fs_epilog_key *)key->key)->link.sample_shading &&
       (hk_g17p_count_intrinsics(b.shader, nir_intrinsic_store_zs_agx) > 1 ||
        hk_g17p_count_intrinsics(b.shader, nir_intrinsic_sample_mask_agx) > 1))
      NIR_PASS(_, b.shader, agx_nir_hoist_g17p_zs_writes);

   struct agx_shader_key backend_key = {
      .dev = agx_gather_device_key(&dev->dev),
      .fs.nr_samples = nr_samples,
      .secondary = true,
      .no_stop = !stop,
   };
   if (builder == build_g17p_fs_epilog)
      backend_key.g17p_emrt =
         ((const struct agx_fs_epilog_key *)key->key)->native_spills;
   if (agx_chip_has_cap(dev->dev.chip, AGX_CAP_NATIVE_MIXED_EPILOG) &&
       (builder == agx_nir_fs_epilog || builder == build_g17p_fs_epilog ||
        builder == build_g18_msaa4_fs_epilog))
      backend_key.g18_native_mixed =
         ((const struct agx_fs_epilog_key *)key->key)->g18_native_mixed;
   if (builder == build_g18_msaa4_fs_epilog) {
      NIR_PASS(_, b.shader, agx_nir_lower_g18_tile_samples, nr_samples);
   } else if (builder == build_g17p_fs_epilog ||
              (agx_chip_g17_m5(dev->dev.chip) &&
               builder == agx_nir_fs_epilog && nr_samples > 1)) {
      /* Preprocessing can unroll any multisample epilog, not only eMRT.
       * Its induction masks then become literals. Materialize the native
       * coverage operands after that transformation, before binary packing. */
      NIR_PASS(_, b.shader, agx_nir_lower_g17p_tile_samples, nr_samples);
   }
   if (backend_key.g17p_emrt) {
      /* Only the image accesses may be conditional. Every resident tile
       * operation must execute on every path through the epilog; an epilog
       * that has a conditional one is compiled without eMRT, which is
       * correct, only slower. */
      nir_metadata_require(b.impl, nir_metadata_dominance);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if ((op == nir_intrinsic_store_local_pixel_agx ||
                 op == nir_intrinsic_load_local_pixel_agx) &&
                !nir_block_dominates(block, nir_impl_last_block(b.impl)))
               backend_key.g17p_emrt = false;
         }
      }

      if (!backend_key.g17p_emrt)
         perf_debug_dev(&dev->dev, "G17P eMRT disabled for an epilog with "
                                   "conditional resident tile access");
   }
   if (g17p_tile_partitions) {
      memcpy(backend_key.g17p_tile_partitions, g17p_tile_partitions,
             sizeof(backend_key.g17p_tile_partitions));
   }

   /* We always use dynamic sample shading in the GL driver. Indicate that. */
   if (b.shader->info.stage == MESA_SHADER_FRAGMENT) {
      backend_key.fs.cf_base = cf_base;

      if (b.shader->info.fs.uses_sample_shading)
         backend_key.fs.inside_sample_loop = true;
   }

   struct agx_shader_part *part =
      rzalloc(dev->prolog_epilog.ht, struct agx_shader_part);
   if (!part) {
      ralloc_free(b.shader);
      return NULL;
   }

   const bool compiled = agx_compile_shader_nir(b.shader, &backend_key, part);

   ralloc_free(b.shader);
   if (!compiled) {
      /* A rejected backend instruction leaves an empty part. Caching that
       * as success lets fast-link silently omit required output/blend code. */
      ralloc_free(part);
      return NULL;
   }

   part->info.translucent_only_for_unwritten_rts =
      epilog_res.translucent_only_for_unwritten_rts;
   part->info.color_rts_written = epilog_res.color_rts_written;

   /* ..and cache it before we return. */
   if (!hk_prolog_epilog_insert(dev, key, part)) {
      free(part->binary);
      ralloc_free(part);
      return NULL;
   }

   if (disk)
      hk_part_disk_put(dev, disk_key, part);
   return part;
}

static struct agx_shader_part *
hk_get_prolog_epilog(struct hk_device *dev, void *data, size_t data_size,
                     hk_internal_builder_t builder, bool preprocess_nir,
                     bool stop, unsigned cf_base,
                     const BITSET_WORD *g17p_tile_partitions,
                     unsigned nr_samples)
{
   /* Build the meta shader key */
   size_t total_key_size = sizeof(struct hk_internal_key) + data_size;

   struct hk_internal_key *key = alloca(total_key_size);
   memset(key, 0, total_key_size);
   key->builder = builder;
   key->key_size = data_size;
   key->stop = stop;

   if (data_size)
      memcpy(key->key, data, data_size);

   simple_mtx_lock(&dev->prolog_epilog.lock);

   struct agx_shader_part *part =
      hk_get_prolog_epilog_locked(dev, key, builder, preprocess_nir, stop,
                                  cf_base, g17p_tile_partitions, nr_samples);

   simple_mtx_unlock(&dev->prolog_epilog.lock);
   return part;
}

static struct hk_linked_shader *
hk_get_fast_linked_locked_vs(struct hk_device *dev, struct hk_shader *shader,
                             struct hk_fast_link_key_vs *key,
                             uint32_t key_hash, bool promote_fast)
{
   struct agx_shader_part *prolog =
      hk_get_prolog_epilog(dev, &key->prolog, sizeof(key->prolog),
                           agx_chip_native_or_m5(dev->dev.chip)
                              ? agx_nir_vs_prolog_raw : agx_nir_vs_prolog,
                           false, false, 0, 0, 0);
   if (!prolog)
      return NULL;

   struct hk_linked_shader *linked = hk_fast_link_vertex(
      dev, shader, prolog, key->uvs_flat, key->uvs_linear);
   if (!linked)
      return NULL;

   /* XXX: Fix this higher up the stack */
   linked->sw_indexing = !key->prolog.hw || key->prolog.adjacency;
   linked->sw_indexing_hw_vs = key->prolog.hw && key->prolog.adjacency;
   linked->b.uses_base_param |= linked->sw_indexing;

   hk_shader_fast_link_publish_locked_hashed(shader, linked, key, sizeof(*key),
                                             key_hash, promote_fast);
   return linked;
}

static bool
lower_fs_root(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_root_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_load_preamble(b, 1, 64, .base = AGX_ABI_FUNI_ROOT));
   return true;
}

static void
build_fs_prolog(nir_builder *b, const void *key)
{
   agx_nir_fs_prolog(b, key);

   /* Lower load_stat_query_address_agx, needed for FS statistics */
   NIR_PASS(_, b->shader, hk_lower_uvs_index, MESA_SHADER_FRAGMENT, 0, 0);
   NIR_PASS(_, b->shader, nir_shader_intrinsics_pass, lower_fs_root,
            nir_metadata_control_flow, NULL);
}

static void
build_g17p_fs_epilog(nir_builder *b, const void *key)
{
   agx_nir_fs_epilog_g17p(b, key);
}

static void
build_g18_msaa4_fs_epilog_ex(nir_builder *b,
                             const struct agx_fs_epilog_key *key,
                             struct agx_fs_epilog_result *res)
{
   if (key->link.sample_shading) {
      struct agx_fs_epilog_key pixel = *key;
      pixel.link.sample_shading = false;
      pixel.defer_monolithic_msaa = true;
      agx_nir_fs_epilog_ex(b, &pixel, res);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, key->link.loc_written,
                                  key->link.size_32, key->link.colour_comps,
                                  key->link.packed_colour);
      NIR_PASS(_, b->shader, agx_nir_lower_to_per_sample);
      NIR_PASS(_, b->shader, agx_nir_unroll_g17p_samples_layout,
               key->nr_samples, &layout);
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b->shader, nir_opt_constant_folding);
         NIR_PASS(progress, b->shader, nir_opt_algebraic);
      } while (progress);
      NIR_PASS(_, b->shader, agx_nir_hoist_g17p_zs_writes);
   } else {
      agx_nir_fs_epilog_ex(b, key, res);
      nir_function_impl *impl = nir_shader_get_entrypoint(b->shader);
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_loop)
            nir_cf_node_as_loop(node)->control = nir_loop_control_unroll;
      }
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b->shader, nir_lower_vars_to_ssa);
         NIR_PASS(progress, b->shader, nir_opt_copy_prop);
         NIR_PASS(progress, b->shader, nir_opt_constant_folding);
         NIR_PASS(progress, b->shader, nir_opt_loop_unroll);
         NIR_PASS(progress, b->shader, nir_opt_dead_cf);
         NIR_PASS(progress, b->shader, nir_opt_dce);
      } while (progress);
   }

   NIR_PASS(_, b->shader, agx_nir_lower_g18_tile_samples, key->nr_samples);
}

static void
build_g18_msaa4_fs_epilog(nir_builder *b, const void *key)
{
   build_g18_msaa4_fs_epilog_ex(b, key, NULL);
}

/*
 * Inline blend: one fragment program with the colour epilog
 * compiled into it, as Apple's compiler blends inline (native throughput
 * fragment 0x10c..0x174: LLDCOL, normflt, f32add, fltnorm, LSTCOL in the
 * main program; no export copies, no separate epilog).
 *
 * The API shader kept its NIR from just before its backend compile. Here the
 * draw's epilog is built exactly as hk_get_prolog_epilog_locked() builds it,
 * inlined after the main code, and every export_agx / load_exported_agx pair
 * becomes the exported SSA value (NIR guarantees exports sit in the main's
 * last block and loads in the epilog's first). The result compiles with the
 * main's backend key. The draw path still takes the uniform, rodata,
 * varying and preamble layout from the API shader, so the monolithic
 * program is used only if that layout is byte-for-byte the same; any
 * difference, unsupported shape or compile refusal returns NULL and the
 * split main + epilog link runs unchanged.
 */
static const char *
hk_g17p_mono_layout_mismatch(const struct agx_shader_part *a,
                             const struct agx_shader_part *m, bool own_layout)
{
#define HK_MONO_FIELD(x)                                                       \
   if (a->info.x != m->info.x)                                                 \
      return #x;
   /* A program with its own constant program launches with its own uniform
    * layout (hk_linked_shader::g17p_layout): only the resources and varyings
    * the draw still takes from the API shader must agree. */
   if (own_layout)
      goto resources;
   /* The draw loads the main's whole uniform window, so the monolithic
    * program may use a prefix of it: every uniform it reads must mean the
    * same thing. Two parts of the window are placed by the compile itself:
    * the uniform-DMA span (AGX_G17P_UNIFORM_DMA) and promoted constants
    * (rodata). The monolithic program either has the main's DMA span or
    * stays below it (loading those values itself), and either has a prefix
    * of the main's rodata at the same base or stays below it. */
   if (m->info.push_count > a->info.push_count)
      return "push_count";
   if (m->info.agx3_uniform_dma_count) {
      HK_MONO_FIELD(agx3_uniform_dma_count)
      for (unsigned i = 0; i < m->info.agx3_uniform_dma_count; ++i) {
         if (!agx3_uniform_dma_span_equal(&a->info.agx3_uniform_dma[i],
                                          &m->info.agx3_uniform_dma[i]))
            return "agx3_uniform_dma";
      }
   } else if (a->info.agx3_uniform_dma_count &&
              m->info.push_count > a->info.agx3_uniform_dma[0].dest) {
      return "push_count over dma";
   }
   if (m->info.rodata.size_16 == 0) {
      if (a->info.rodata.size_16 &&
          m->info.push_count > a->info.rodata.base_uniform)
         return "push_count over rodata";
   } else {
      HK_MONO_FIELD(rodata.base_uniform)
      if (m->info.rodata.size_16 > a->info.rodata.size_16)
         return "rodata.size_16";
      if (!a->binary || !m->binary ||
          memcmp((const uint8_t *)a->binary + a->info.rodata.offset,
                 (const uint8_t *)m->binary + m->info.rodata.offset,
                 m->info.rodata.size_16 * 2))
         return "rodata";
   }
   /* Without a layout of its own the draw launches the API shader's
    * constant program (hk_upload_usc_words_internal) before the linked main
    * from m, so the two must be the same program. */
   const char *cprog = hk_g17p_cprog_mismatch(a, m);
   if (cprog)
      return cprog;
resources:
   HK_MONO_FIELD(texture_state_count)
   HK_MONO_FIELD(sampler_state_count)
   HK_MONO_FIELD(uses_txf)
   HK_MONO_FIELD(uses_sampler_heap)
   HK_MONO_FIELD(g17p_sampled_fragment)
   HK_MONO_FIELD(uses_draw_id)
   HK_MONO_FIELD(uses_base_param)
   HK_MONO_FIELD(early_fragment_tests)
#undef HK_MONO_FIELD
   if (memcmp(&a->info.varyings.fs, &m->info.varyings.fs,
              sizeof(a->info.varyings.fs)))
      return "varyings";
   return NULL;
}

/* Replace the epilog's load_exported_agx with the main's exported values.
 * Returns false (leaving the shader unusable) for any unsupported shape. */
static bool
hk_g17p_mono_resolve_exports(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_scalar slot[256];
   uint8_t slot_bits[256] = {0};

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_export_agx) {
            nir_def *v = intr->src[0].ssa;
            if (v->bit_size != 16 && v->bit_size != 32)
               return false;
            const unsigned step = v->bit_size / 16;
            for (unsigned c = 0; c < v->num_components; ++c) {
               const unsigned h = nir_intrinsic_base(intr) + c * step;
               if (h >= ARRAY_SIZE(slot) || slot_bits[h])
                  return false;
               slot[h] = nir_get_scalar(v, c);
               slot_bits[h] = v->bit_size;
            }
            nir_instr_remove(instr);
         } else if (intr->intrinsic == nir_intrinsic_load_exported_agx) {
            nir_def *d = &intr->def;
            if (d->bit_size != 16 && d->bit_size != 32)
               return false;
            const unsigned step = d->bit_size / 16;
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            for (unsigned c = 0; c < d->num_components; ++c) {
               const unsigned h = nir_intrinsic_base(intr) + c * step;
               if (h >= ARRAY_SIZE(slot))
                  return false;
               if (!slot_bits[h]) {
                  /* Never exported: the register was undefined too. */
                  comps[c] = nir_undef(&b, 1, d->bit_size);
               } else if (slot_bits[h] != d->bit_size ||
                          !nir_block_dominates(nir_def_instr(slot[h].def)->block, block)) {
                  return false;
               } else {
                  comps[c] = nir_mov_scalar(&b, slot[h]);
               }
            }
            nir_def_replace(d, nir_vec(&b, comps, d->num_components));
         }
      }
   }
   return true;
}

/* Whether an inline-blend program carries its own constant program
 * (hk_g17p_inline_blend_own_layout()). */
static bool
hk_g17p_mono_own_layout(const struct hk_shader *shader,
                        const struct agx_shader_part *part)
{
   return hk_g17p_inline_blend_own_layout(&shader->b, part);
}

/* Every native AGX3 / M5 fragment program that touches the tile opens the
 * pixel transaction with the entry gate and ends it with a final release
 * (PIXREL with 0x200) just before END. The packer only emits that protocol
 * for shapes it has proven; a shape it does not recognise would come back
 * without it rather than failing, so check the bytes. */
static const char *
hk_g17p_mono_part_refusal(enum agx_chip chip, const struct hk_shader *shader,
                          const struct agx_shader_part *part)
{
   const uint8_t *code = (const uint8_t *)part->binary + part->info.main_offset;
   const size_t n = part->info.main_size;
   bool has_gate = false;
   bool final_release = false;

   if (agx_chip_g17_m5(chip)) {
      static const uint8_t gate_c[6] = {0x07, 0x30, 0x00, 0x05, 0x00, 0x00};
      if (part->info.agx3_colour_link.rt_query_write_acquired)
         return "ray query write acquired";
      if (part->info.agx3_colour_link.entry_emitted) {
         const uint32_t off = part->info.agx3_colour_link.entry_offset;
         has_gate = (off & 1) == 0 && off <= n && n - off >= sizeof(gate_c) &&
                    !memcmp(code + off, gate_c, sizeof(gate_c));
      }
      /* AGX3C pixrel(..., last=true, wait=0) immediately before END (0x0e). */
      final_release = n >= 10 && code[n - 4] == 0x0e &&
         (code[n - 10] & 0x07) == 0x07 && (code[n - 9] & 0x10) != 0 &&
         code[n - 8] == 0x00 && code[n - 7] == 0x04 &&
         code[n - 6] == 0x00 && code[n - 5] == 0x00;
   } else {
      static const uint8_t gate[6] = {0x87, 0x02, 0x54, 0x00, 0x06, 0x00};
      for (size_t o = 0; o + sizeof(gate) <= n && !has_gate; o += 2)
         has_gate = !memcmp(code + o, gate, sizeof(gate));
      final_release = n >= 10 && code[n - 4] == 0x0e &&
         code[n - 10] == 0x07 && code[n - 9] == 0x02 && code[n - 8] == 0x54 &&
         (code[n - 6] & 0x02) && code[n - 5] == 0x00;
   }
   if (!has_gate || !final_release)
      return "pixel protocol not proven";

   const bool own_layout = hk_g17p_mono_own_layout(shader, part);
   if (own_layout && !hk_g17p_native_cprog_qualified(&part->info))
      return "constant program outside the native protocol";
   return hk_g17p_mono_layout_mismatch(&shader->b, part, own_layout);
}

/* An inline-blend program is a function of the main's NIR and compile key,
 * the colour epilog key and the tile partitions (the build is part of the
 * cache's own identity). */
static bool
hk_uniform_blend_key(const struct agx_fs_epilog_key *key)
{
   const unsigned mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   if (key->nr_samples != 1 || key->link.loc_written != 1 ||
       !(key->link.size_32 & 1) || key->link.sample_shading ||
       key->link.broadcast_rt0 || key->link.write_z || key->link.write_s ||
       key->link.already_ran_zs || key->link.sample_mask_after_force_early ||
       key->native_spills || key->smooth_line_alpha || key->preserve_rt ||
       key->clear_fill_rt || key->blend.logicop_enable ||
       key->blend.alpha_to_coverage ||
       key->blend.alpha_to_one || key->defer_api_sample_mask ||
       key->remap[0] != 0 || key->rt_formats[0] != PIPE_FORMAT_R8G8B8A8_UNORM ||
       key->blend.rt[0].advanced_blend || key->blend.rt[0].colormask != 0xf ||
       key->blend.rt[0].mode != mode)
      return false;
   for (unsigned i = 1; i < 8; ++i) {
      if (key->rt_formats[i] != PIPE_FORMAT_NONE)
         return false;
   }
   return true;
}

static bool
hk_uniform_blend_part(const struct hk_shader *shader,
                      const struct agx_shader_part *part)
{
   /* The classic stream launches the variant's own preamble and uniforms.
    * The resources and varyings still come from the API shader. */
   if (shader->g17p_mono_key.dev.encoding == AGX_ISA_ENCODING_AGX2)
      return !hk_g17p_mono_layout_mismatch(&shader->b, part, true);

   const struct agx_shader_info *info = &part->info;
   return info->stage == MESA_SHADER_FRAGMENT &&
          hk_g17p_native_cprog_qualified(info) &&
          !info->texture_state_count && !info->sampler_state_count &&
          !info->uses_txf && !info->uses_sampler_heap &&
          !info->uses_draw_id && !info->uses_base_param &&
          info->early_fragment_tests == shader->b.info.early_fragment_tests &&
          info->agx3_colour_link.entry_emitted &&
          info->agx3_colour_link.colour_classes == 1 &&
          /* Split read/write waits cannot be rewritten by the ray-query
           * linker. This variant admits no query instructions or prolog. */
          !info->agx3_colour_link.rt_query_write_acquired &&
          !memcmp(&info->varyings.fs, &shader->b.info.varyings.fs,
                  sizeof(info->varyings.fs));
}

static bool
hk_g17p_mono_disk_key(struct hk_device *dev, const struct hk_shader *shader,
                      const struct agx_fs_epilog_key *ekey,
                      const BITSET_WORD *partitions, cache_key out)
{
   struct disk_cache *cache = dev->vk.physical->disk_cache;
   if (!cache)
      return false;

   BITSET_DECLARE(parts, AGX_G17P_MAX_BYTES_PER_SAMPLE) = {0};
   if (partitions)
      memcpy(parts, partitions, sizeof(parts));

   /* Bumped when the admission changes: refusals are cached as well. */
   const char magic[8] = "hkmono8";
   const uint8_t preopt_flag = shader->g17p_mono_preoptimized ? 1 : 0;
   const size_t rodata_size =
      shader->b.binary ? shader->b.info.rodata.size_16 * 2 : 0;
   const size_t size = sizeof(magic) + sizeof(preopt_flag) +
                       sizeof(shader->g17p_mono_key) + sizeof(*ekey) +
                       sizeof(parts) + rodata_size +
                       shader->g17p_mono_nir_size;
   uint8_t *buf = malloc(size);
   if (!buf)
      return false;

   uint8_t *p = buf;
   memcpy(p, magic, sizeof(magic));
   p += sizeof(magic);
   memcpy(p, &preopt_flag, sizeof(preopt_flag));
   p += sizeof(preopt_flag);
   memcpy(p, &shader->g17p_mono_key, sizeof(shader->g17p_mono_key));
   p += sizeof(shader->g17p_mono_key);
   memcpy(p, ekey, sizeof(*ekey));
   p += sizeof(*ekey);
   memcpy(p, parts, sizeof(parts));
   p += sizeof(parts);
   if (rodata_size)
      memcpy(p, (const uint8_t *)shader->b.binary + shader->b.info.rodata.offset,
             rodata_size);
   p += rodata_size;
   memcpy(p, shader->g17p_mono_nir, shader->g17p_mono_nir_size);

   disk_cache_compute_key(cache, buf, size, out);
   free(buf);
   return true;
}

static struct agx_shader_part *
hk_g17p_inline_epilog_part(struct hk_device *dev, struct hk_shader *shader,
                           const struct agx_fs_epilog_key *ekey,
                           const BITSET_WORD *partitions, bool uniform_blend)
{
   /* A refusal of these inputs is final: remember it with the programs. */
#define HK_MONO_REFUSE(why)                                                    \
   do {                                                                        \
      if (shader->info.fs.m5_inline_sample_shading)                             \
         mesa_loge("M5 inline sample shading: %s", why);                        \
      final_refusal = true;                                                    \
      goto fail;                                                               \
   } while (0)
#define HK_MONO_FAIL(why) goto fail
   static const char refused_marker[8] = "hkmonoN";

   void *mem = ralloc_context(NULL);
   struct agx_shader_part *part = NULL;
   nir_shader *nir = NULL;
   nir_builder eb = {0};
   cache_key disk_key;
   bool disk = false, final_refusal = false;

   if (!mem)
      return NULL;
   const unsigned samples = hk_inline_blend_samples(
      shader->g17p_mono_key.fs.nr_samples, ekey->nr_samples);
   const bool inline_samples = shader->info.fs.m5_inline_sample_shading;
   const bool agx2 =
      agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2;
   if (uniform_blend && !hk_uniform_blend_key(ekey))
      HK_MONO_REFUSE("uniform blend shape");
   if ((ekey->native_spills && !inline_samples) ||
       (ekey->link.sample_shading && !inline_samples) ||
       !samples)
      HK_MONO_REFUSE("epilog shape");

   disk = hk_g17p_mono_disk_key(dev, shader, ekey, partitions, disk_key);
   if (disk) {
      size_t size = 0;
      uint8_t *data =
         disk_cache_get(dev->vk.physical->disk_cache, disk_key, &size);
      if (data) {
         const bool refused = size == sizeof(refused_marker) &&
                              !memcmp(data, refused_marker, size);
         part = refused ? NULL : hk_part_from_blob(data, size, NULL);
         free(data);
         if (refused)
            HK_MONO_FAIL("refused before");
         if (part) {
            struct agx_shader_part expected = shader->b;
            if (inline_samples && ekey->native_spills)
               expected.info.push_count = MAX2(expected.info.push_count,
                                               ekey->emrt_heap_base + 4);
            if (uniform_blend
                   ? !hk_uniform_blend_part(shader, part)
                   : inline_samples
                   ? hk_g17p_mono_layout_mismatch(&expected, part, false) != NULL
                   : hk_g17p_mono_part_refusal(dev->dev.chip, shader, part) != NULL)
               HK_MONO_FAIL("cached program");
            ralloc_free(mem);
            return part;
         }
      }
   }

   /* Build the epilog first so trivial non-ALU epilogs can reuse the
    * standalone fragment's post-agx_optimize_nir clone during pre-linking
    * without deserializing or re-running late NIR optimization passes. */
   eb = nir_builder_init_simple_shader(0, &agx_nir_options, NULL);
   struct agx_fs_epilog_result epilog_res = {0};
   if (inline_samples) {
      struct agx_fs_epilog_key pixel = *ekey;
      pixel.link.sample_shading = false;
      pixel.defer_monolithic_msaa = true;
      agx_nir_fs_epilog_ex(&eb, &pixel, &epilog_res);
   } else if (uniform_blend ||
              (agx_chip_g17_m5(dev->dev.chip) && !ekey->link.sample_shading &&
               !ekey->native_spills)) {
      agx_nir_fs_epilog_ex(&eb, ekey, &epilog_res);
   } else {
      agx_nir_fs_epilog_g17p_ex(&eb, ekey, &epilog_res);
   }
   const bool preopt =
      shader->g17p_mono_preoptimized && !inline_samples && !uniform_blend;
   bool simple_epilog =
      preopt && !ekey->link.sample_shading && ekey->nr_samples <= 1 &&
      exec_list_is_empty(&eb.shader->variables) &&
      exec_list_is_empty(&eb.impl->locals) &&
      exec_list_is_singular(&eb.impl->body);
   if (simple_epilog) {
      nir_foreach_block(block, eb.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               const nir_op op = nir_instr_as_alu(instr)->op;
               if (op != nir_op_mov && op != nir_op_vec2 &&
                   op != nir_op_vec3 && op != nir_op_vec4) {
                  simple_epilog = false;
                  break;
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *intrin =
                  nir_instr_as_intrinsic(instr);
               const nir_intrinsic_op op = intrin->intrinsic;
               if (op != nir_intrinsic_load_exported_agx &&
                   !(op == nir_intrinsic_store_local_pixel_agx &&
                     nir_src_is_const(intrin->src[1]) &&
                     nir_src_as_uint(intrin->src[1]) == 0xFFu)) {
                  simple_epilog = false;
                  break;
               }
            } else if (instr->type != nir_instr_type_load_const &&
                       instr->type != nir_instr_type_undef) {
               simple_epilog = false;
               break;
            }
         }
         if (!simple_epilog)
            break;
      }
   }

   bool use_postopt = simple_epilog && shader->g17p_mono_key.no_preamble &&
                      shader->g17p_mono_postopt_nir != NULL;
   if (use_postopt) {
      nir = nir_shader_clone(mem, shader->g17p_mono_postopt_nir);
   } else {
      nir = hk_deserialize_nested_nir(mem, shader->g17p_mono_nir,
                                      shader->g17p_mono_nir_size,
                                      MESA_SHADER_FRAGMENT);
   }
   if (!nir)
      HK_MONO_FAIL("nir");

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_exported_agx)
            HK_MONO_REFUSE("main reads a prolog export");
      }
   }

   /* A main that exports only uniform values (say, a colour from push
    * constants) leaves every source term of the blend uniform: its
    * clamps and factor products are the same for every pixel. Compute them
    * once in the constant program and blend with one FMA per channel by
    * letting this program form its own
    * constant program when the API shader has none (a push-constant-only
    * fragment main forms none, see hk_compile_nir()). Only chips whose
    * native constant program is qualified form one. A main that reads its
    * colour from a uniform buffer has a constant program already and keeps
    * its own key; the same terms reach that program here, and the result
    * launches with its own layout (hk_g17p_mono_own_layout()). */
   bool uniform_exports = agx_dev_native_graphics_preamble(&dev->dev) &&
                          shader->g17p_mono_key.no_preamble;
   if (uniform_exports) {
      nir_divergence_analysis(nir);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_export_agx &&
                nir_instr_as_intrinsic(instr)->src[0].ssa->divergent)
               uniform_exports = false;
         }
      }
   }

   /* Uniform exports attempt to form a new constant program, which needs the
    * pre-preamble NIR rather than the post-agx_optimize_nir clone. */
   if (use_postopt && uniform_exports) {
      ralloc_free(nir);
      use_postopt = false;
      nir = hk_deserialize_nested_nir(mem, shader->g17p_mono_nir,
                                      shader->g17p_mono_nir_size,
                                      MESA_SHADER_FRAGMENT);
      if (!nir)
         HK_MONO_FAIL("nir");
      impl = nir_shader_get_entrypoint(nir);
   }

   if (inline_samples)
      agx_nir_lower_sample_exports_to_end(nir);

   if (simple_epilog) {
      NIR_PASS(_, eb.shader, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(_, eb.shader, nir_lower_load_const_to_scalar);
      NIR_PASS(_, eb.shader, nir_opt_dce);
      eb.shader->info.io_lowered = true;
   } else {
      agx_preprocess_nir(eb.shader);
      if (!inline_samples && !uniform_blend && !ekey->link.sample_shading &&
          (hk_g17p_count_intrinsics(eb.shader, nir_intrinsic_store_zs_agx) > 1 ||
           hk_g17p_count_intrinsics(eb.shader, nir_intrinsic_sample_mask_agx) > 1))
         NIR_PASS(_, eb.shader, agx_nir_hoist_g17p_zs_writes);
      if (!inline_samples && !uniform_blend &&
          (!agx_chip_g17_m5(dev->dev.chip) || ekey->nr_samples > 1))
         NIR_PASS(_, eb.shader, agx_nir_lower_g17p_tile_samples, ekey->nr_samples);
   }

   /* Epilog code reading uniforms (blend constants and the like) would
    * need uniforms the main's layout does not reserve. */
   if (!simple_epilog) {
      nir_foreach_block(block, eb.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (uniform_blend && op != nir_intrinsic_load_exported_agx &&
                op != nir_intrinsic_load_local_pixel_agx &&
                op != nir_intrinsic_store_local_pixel_agx)
               HK_MONO_REFUSE("uniform blend epilog has an external input or effect");
            if (inline_samples && ekey->native_spills &&
                (op == nir_intrinsic_bindless_image_agx ||
                 op == nir_intrinsic_bindless_image_store ||
                 (op == nir_intrinsic_load_preamble &&
                  nir_intrinsic_base(nir_instr_as_intrinsic(instr)) ==
                     ekey->emrt_heap_base)))
               continue;
            if (op == nir_intrinsic_load_preamble ||
                op == nir_intrinsic_load_blend_const_color_rgba ||
                op == nir_intrinsic_load_blend_const_color_r_float ||
                op == nir_intrinsic_load_blend_const_color_g_float ||
                op == nir_intrinsic_load_blend_const_color_b_float ||
                op == nir_intrinsic_load_blend_const_color_a_float ||
                op == nir_intrinsic_bindless_image_agx ||
                op == nir_intrinsic_image_store ||
                op == nir_intrinsic_bindless_image_store)
               HK_MONO_REFUSE("epilog uses uniforms or images");
         }
      }
   }

   bool epilog_has_alu = false;
   if (preopt && !simple_epilog) {
      agx_prepare_preoptimized_epilog_nir(eb.shader, &shader->g17p_mono_key);
      nir_foreach_block(block, eb.impl) {
         if (block->cf_node.parent != &eb.impl->cf_node)
            epilog_has_alu = true;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               const nir_op op = nir_instr_as_alu(instr)->op;
               if (op != nir_op_mov && op != nir_op_vec2 &&
                   op != nir_op_vec3 && op != nir_op_vec4)
                  epilog_has_alu = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_op op =
                  nir_instr_as_intrinsic(instr)->intrinsic;
               if (op != nir_intrinsic_load_exported_agx &&
                   op != nir_intrinsic_store_local_pixel_agx)
                  epilog_has_alu = true;
            } else if (instr->type != nir_instr_type_load_const &&
                       instr->type != nir_instr_type_undef) {
               epilog_has_alu = true;
            }
         }
      }
   }

   {
      struct hash_table *remap = _mesa_pointer_hash_table_create(mem);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_inline_function_impl(&b, eb.impl, NULL, remap);
      /* The inlined definitions keep the epilog's SSA indices. */
      nir_index_ssa_defs(impl);
      nir_progress(true, impl, nir_metadata_none);
   }
   nir->info.outputs_read |= eb.shader->info.outputs_read;
   nir->info.outputs_written |= eb.shader->info.outputs_written;
   nir->info.fs.uses_fbfetch_output |= eb.shader->info.fs.uses_fbfetch_output;
   nir->info.fs.uses_sample_shading |= eb.shader->info.fs.uses_sample_shading;
   nir->info.writes_memory |= eb.shader->info.writes_memory;
   ralloc_free(eb.shader);
   eb.shader = NULL;

   if (!hk_g17p_mono_resolve_exports(nir))
      HK_MONO_REFUSE("exports");
   if (use_postopt) {
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   } else {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (inline_samples) {
      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, ekey->link.loc_written,
                                  ekey->link.size_32, ekey->link.colour_comps,
                                  ekey->link.packed_colour);
      NIR_PASS(_, nir, agx_nir_lower_to_per_sample);
      NIR_PASS(_, nir, agx_nir_unroll_g17p_samples_layout,
               ekey->nr_samples, &layout);
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, nir, nir_opt_constant_folding);
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, nir_opt_dce);
      } while (progress);
      NIR_PASS(_, nir, agx_nir_hoist_g17p_zs_writes);
      NIR_PASS(_, nir, agx_nir_lower_g17p_tile_samples, ekey->nr_samples);
      nir->info.fs.uses_sample_shading = false;
   }

   struct agx_shader_key key = shader->g17p_mono_key;
   key.fs.nr_samples = samples;
   if (inline_samples)
      key.fs.inside_sample_loop = false;
   key.no_stop = false;
   key.secondary = false;
   if (uniform_blend) {
      key.no_preamble = false;
      if (!agx2) {
         key.m5_uniform_blend = true;
         key.g17p_native_uniforms = true;
         key.g17p_uniform_dma = false;
      }
   }
   key.g17p_emrt = inline_samples && ekey->native_spills;
   if (shader->b.info.rodata.size_16 && shader->b.binary) {
      key.g17p_rodata_hint =
         (const uint16_t *)((const uint8_t *)shader->b.binary +
                            shader->b.info.rodata.offset);
      key.g17p_rodata_hint_base = shader->b.info.rodata.base_uniform;
      key.g17p_rodata_hint_size_16 = shader->b.info.rodata.size_16;
   }
   if (partitions)
      memcpy(key.g17p_tile_partitions, partitions,
             sizeof(key.g17p_tile_partitions));

   /* With uniform exports, first try the program with its own constant
    * program; if the backend or the native protocol refuses it, build the
    * program exactly as without. */
   nir_shader *without = NULL;
   if (uniform_exports) {
      without = nir_shader_clone(mem, nir);
      if (!without)
         HK_MONO_FAIL("oom");
      key.no_preamble = false;
      key.g17p_native_uniforms = true;
   }

   /* An M5 inline-samples program keeps the main's layout (its emulated
    * render target heap may extend the push window); any other program must
    * also follow the pixel protocol (hk_g17p_mono_part_refusal()). Uniform
    * exports require a native graphics preamble
    * (agx_dev_native_graphics_preamble()), so an inline-samples program is
    * compiled once. */
   struct agx_shader_part expected = shader->b;
   if (inline_samples && ekey->native_spills)
      expected.info.push_count = MAX2(expected.info.push_count,
                                      ekey->emrt_heap_base + 4);
   const char *why;
   for (;;) {
      part = rzalloc(NULL, struct agx_shader_part);
      if (!part)
         HK_MONO_FAIL("oom");
      /* agx_compile_shader_nir frees nothing it did not allocate. */
      const bool preamble_newly_enabled =
         !key.no_preamble && shader->g17p_mono_key.no_preamble;
      const bool compiled = use_postopt
         ? agx_compile_shader_nir_postopt(nir, &key, part)
         : preopt
            ? agx_compile_shader_nir_preoptimized(nir, &key, part,
                                                  epilog_has_alu,
                                                  preamble_newly_enabled)
            : agx_compile_shader_nir(nir, &key, part);
      nir = NULL; /* consumed */
      why = !compiled ? "backend refused the monolithic program"
            : uniform_blend
               ? (hk_uniform_blend_part(shader, part) ? NULL
                                                         : "uniform blend launch")
            : inline_samples ? hk_g17p_mono_layout_mismatch(&expected, part, false)
                             : hk_g17p_mono_part_refusal(dev->dev.chip, shader, part);
      if (!why || !without)
         break;

      free(part->binary);
      ralloc_free(part);
      part = NULL;
      nir = without;
      without = NULL;
      key.no_preamble = shader->g17p_mono_key.no_preamble;
      key.g17p_native_uniforms = shader->g17p_mono_key.g17p_native_uniforms;
   }
   if (why)
      HK_MONO_REFUSE(why);

   part->info.translucent_only_for_unwritten_rts =
      epilog_res.translucent_only_for_unwritten_rts &&
      !shader->b.info.reads_tib;
   part->info.color_rts_written = epilog_res.color_rts_written;

   if (disk)
      hk_part_disk_put(dev, disk_key, part);
   ralloc_free(mem);
   return part;

fail:
   if (disk && final_refusal)
      disk_cache_put(dev->vk.physical->disk_cache, disk_key, refused_marker,
                     sizeof(refused_marker), NULL);
   if (eb.shader)
      ralloc_free(eb.shader);
   if (part) {
      free(part->binary);
      ralloc_free(part);
   }
   ralloc_free(mem);
   return NULL;
#undef HK_MONO_REFUSE
#undef HK_MONO_FAIL
}

static uint8_t hk_fs_color_written(const struct hk_fast_link_key_fs *key,
                                   bool preserved_written);
static const char *
hk_g17p_local_read_part_refusal(const struct hk_shader *shader,
                                const struct agx_shader_part *part)
{
   const struct agx_shader_info *info = &part->info;
   if (info->stage != MESA_SHADER_FRAGMENT)
      return "wrong stage";
   if (shader->local_read_key.dev.encoding == AGX_ISA_ENCODING_AGX2) {
      if (!info->reads_tib)
         return "no tilebuffer read";
   } else {
      if (!info->agx3_colour_link.entry_emitted ||
          info->agx3_colour_link.colour_classes == 0 ||
          info->agx3_colour_link.rt_query_write_acquired)
         return "pixel protocol not proven";
      if (info->has_preamble && !hk_g17p_native_cprog_qualified(info))
         return "constant program outside the native protocol";
   }
   if (info->early_fragment_tests != shader->local_read_meta.early_fragment_tests ||
       info->uses_draw_id || info->uses_base_param)
      return "launch contract mismatch";
   return NULL;
}

static bool
hk_g17p_local_read_disk_key(struct hk_device *dev,
                            const struct hk_shader *shader,
                            const struct agx_fs_epilog_key *ekey,
                            const struct hk_local_read_link_key *local_read,
                            const BITSET_WORD *partitions, cache_key out)
{
   struct disk_cache *cache = dev->vk.physical->disk_cache;
   if (!cache)
      return false;

   BITSET_DECLARE(parts, AGX_G17P_MAX_BYTES_PER_SAMPLE) = {0};
   if (partitions)
      memcpy(parts, partitions, sizeof(parts));

   const char magic[8] = "hkmlr6\0";
   const size_t size = sizeof(magic) + sizeof(shader->local_read_key) +
                       sizeof(shader->local_read_meta) + sizeof(*ekey) +
                       sizeof(*local_read) + sizeof(parts) +
                       shader->local_read_nir_size;
   uint8_t *buf = malloc(size);
   if (!buf)
      return false;

   uint8_t *p = buf;
   memcpy(p, magic, sizeof(magic));
   p += sizeof(magic);
   memcpy(p, &shader->local_read_key, sizeof(shader->local_read_key));
   p += sizeof(shader->local_read_key);
   memcpy(p, &shader->local_read_meta, sizeof(shader->local_read_meta));
   p += sizeof(shader->local_read_meta);
   memcpy(p, ekey, sizeof(*ekey));
   p += sizeof(*ekey);
   memcpy(p, local_read, sizeof(*local_read));
   p += sizeof(*local_read);
   memcpy(p, parts, sizeof(parts));
   p += sizeof(parts);
   memcpy(p, shader->local_read_nir, shader->local_read_nir_size);

   disk_cache_compute_key(cache, buf, size, out);
   free(buf);
   return true;
}

static struct agx_shader_part *
hk_g17p_local_read_inline_epilog_part(
   struct hk_device *dev, struct hk_shader *shader,
   const struct agx_fs_epilog_key *ekey,
   const struct hk_local_read_link_key *local_read,
   const BITSET_WORD *partitions)
{
#define HK_LR_REFUSE(why)                                                      \
   do {                                                                        \
      perf_debug_dev(&dev->dev, "local_read refused: %s", (why));              \
      final_refusal = true;                                                    \
      goto fail;                                                               \
   } while (0)
#define HK_LR_FAIL(why)                                                        \
   do {                                                                        \
      perf_debug_dev(&dev->dev, "local_read failed: %s", (why));               \
      goto fail;                                                               \
   } while (0)
   static const char refused_marker[8] = "hkmlrN\0";

   void *mem = ralloc_context(NULL);
   struct agx_shader_part *part = NULL;
   nir_shader *nir = NULL;
   nir_builder eb = {0};
   cache_key disk_key;
   bool disk = false, final_refusal = false;

   if (!mem)
      return NULL;

   const unsigned main_samples = shader->local_read_key.fs.nr_samples;
   const unsigned samples = MAX2(ekey->nr_samples, 1);
   const bool agx2 = shader->local_read_key.dev.encoding == AGX_ISA_ENCODING_AGX2;
   const bool dynamic_samples = agx2 && !main_samples;
   const bool sample_count_supported = dynamic_samples
      ? (samples == 2 || samples == 4) : samples == MAX2(main_samples, 1);
   if (ekey->native_spills || !sample_count_supported)
      HK_LR_REFUSE("epilog shape");

   disk = hk_g17p_local_read_disk_key(dev, shader, ekey, local_read, partitions,
                                      disk_key);
   if (disk) {
      size_t size = 0;
      uint8_t *data =
         disk_cache_get(dev->vk.physical->disk_cache, disk_key, &size);
      if (data) {
         const bool refused = size == sizeof(refused_marker) &&
                              !memcmp(data, refused_marker, size);
         part = refused ? NULL : hk_part_from_blob(data, size, NULL);
         free(data);
         if (refused)
            HK_LR_FAIL("refused before");
         if (part) {
            if (hk_g17p_local_read_part_refusal(shader, part) != NULL)
               HK_LR_FAIL("cached program");
            ralloc_free(mem);
            return part;
         }
      }
   }

   nir = hk_deserialize_nested_nir(mem, shader->local_read_nir,
                                   shader->local_read_nir_size,
                                   MESA_SHADER_FRAGMENT);
   if (!nir)
      HK_LR_FAIL("nir");

   struct agx_fs_epilog_key lr_ekey = *ekey;
   lr_ekey.link = shader->local_read_meta.epilog_key;
   lr_ekey.colour_unit_range = shader->local_read_meta.g17p_colour_unit_range;
   lr_ekey.a2c_in_main = shader->local_read_meta.a2c_in_main;

   struct agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(&lr_ekey);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   uint64_t new_outputs_read = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_exported_agx)
            HK_LR_REFUSE("main reads a prolog export");
         if (intr->intrinsic != nir_intrinsic_load_output)
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         if (!sem.fb_fetch_output)
            continue;
         if (sem.location < FRAG_RESULT_DATA0 ||
             sem.location >= FRAG_RESULT_DATA0 + HK_MAX_RTS)
            HK_LR_REFUSE("non-color input attachment");

         const unsigned ia_idx = sem.location - FRAG_RESULT_DATA0;
         const int rt = local_read->ia_to_rt[ia_idx];
         if (rt < 0 || rt >= HK_MAX_RTS ||
             tib.logical_format[rt] == PIPE_FORMAT_NONE || tib.spilled[rt])
            HK_LR_REFUSE("unmapped or spilled input attachment");

         const enum pipe_format logical = tib.logical_format[rt];
         const bool is_int = util_format_is_pure_integer(logical);
         const nir_alu_type dest_type = nir_intrinsic_dest_type(intr);
         const nir_alu_type base_type = nir_alu_type_get_base_type(dest_type);
         if ((base_type != nir_type_float) != is_int)
            HK_LR_REFUSE("integer/float type mismatch");

         const unsigned logical_comps = util_format_get_nr_components(logical);
         if (logical_comps == 0 || logical_comps > 4)
            HK_LR_REFUSE("invalid logical component count");

         sem.location = FRAG_RESULT_DATA0 + rt;
         new_outputs_read |= BITFIELD64_BIT(sem.location);

         if (intr->def.num_components > logical_comps) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            const unsigned bit_size = intr->def.bit_size;
            nir_def *narrow = nir_load_output(
               &b, logical_comps, bit_size, intr->src[0].ssa,
               .base = nir_intrinsic_base(intr),
               .component = nir_intrinsic_component(intr),
               .dest_type = dest_type, .io_semantics = sem);
            nir_def *comps[4];
            for (unsigned c = 0; c < intr->def.num_components; ++c) {
               if (c < logical_comps) {
                  comps[c] = nir_channel(&b, narrow, c);
               } else if (c < 3) {
                  comps[c] = is_int ? nir_imm_intN_t(&b, 0, bit_size)
                                    : nir_imm_floatN_t(&b, 0.0, bit_size);
               } else {
                  comps[c] = is_int ? nir_imm_intN_t(&b, 1, bit_size)
                                    : nir_imm_floatN_t(&b, 1.0, bit_size);
               }
            }
            nir_def_replace(&intr->def,
                            nir_vec(&b, comps, intr->def.num_components));
         } else {
            nir_intrinsic_set_io_semantics(intr, sem);
         }
      }
   }
   if (!new_outputs_read)
      HK_LR_REFUSE("no local-read loads");
   nir->info.outputs_read = new_outputs_read;

   NIR_PASS(_, nir, agx_nir_lower_tilebuffer_with_conversions, &tib, NULL, NULL,
            NULL, NULL, false, lr_ekey.lower_srgb, lr_ekey.lower_r11g11b10,
            lr_ekey.ms_whole_sample, lr_ekey.g17p_tile_formats,
            lr_ekey.native_epilog);

   const bool inline_samples =
      samples > 1 && shader->local_read.uses_sample_shading;
   eb = nir_builder_init_simple_shader(0, &agx_nir_options, NULL);
   if (inline_samples) {
      struct agx_fs_epilog_key pixel = lr_ekey;
      pixel.link.sample_shading = false;
      pixel.defer_monolithic_msaa = true;
      agx_nir_fs_epilog(&eb, &pixel);
      if (!agx2)
         agx_nir_lower_sample_exports_to_end(nir);
   } else if (agx_chip_native_agx3(dev->dev.chip)) {
      build_g17p_fs_epilog(&eb, &lr_ekey);
   } else {
      agx_nir_fs_epilog(&eb, &lr_ekey);
   }
   agx_preprocess_nir(eb.shader);

   nir_foreach_block(block, eb.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_preamble ||
             op == nir_intrinsic_load_blend_const_color_rgba ||
             op == nir_intrinsic_load_blend_const_color_r_float ||
             op == nir_intrinsic_load_blend_const_color_g_float ||
             op == nir_intrinsic_load_blend_const_color_b_float ||
             op == nir_intrinsic_load_blend_const_color_a_float ||
             op == nir_intrinsic_bindless_image_agx ||
             op == nir_intrinsic_image_store ||
             op == nir_intrinsic_bindless_image_store)
            HK_LR_REFUSE("epilog uses uniforms or images");
      }
   }

   {
      struct hash_table *remap = _mesa_pointer_hash_table_create(mem);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_inline_function_impl(&b, eb.impl, NULL, remap);
      nir_index_ssa_defs(impl);
      nir_progress(true, impl, nir_metadata_none);
   }
   nir->info.outputs_read |= eb.shader->info.outputs_read;
   nir->info.outputs_written |= eb.shader->info.outputs_written;
   nir->info.fs.uses_fbfetch_output |= eb.shader->info.fs.uses_fbfetch_output;
   nir->info.fs.uses_sample_shading |= eb.shader->info.fs.uses_sample_shading;
   nir->info.writes_memory |= eb.shader->info.writes_memory;
   ralloc_free(eb.shader);
   eb.shader = NULL;

   if (!hk_g17p_mono_resolve_exports(nir))
      HK_LR_REFUSE("exports");
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);

   if (dynamic_samples) {
      NIR_PASS(_, nir, agx_nir_specialize_sample_count, samples);
      NIR_PASS(_, nir, agx_nir_lower_monolithic_msaa_agx2, samples);
      nir->info.fs.uses_sample_shading = false;
   } else if (inline_samples) {
      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, lr_ekey.link.loc_written,
                                  lr_ekey.link.size_32,
                                  lr_ekey.link.colour_comps,
                                  lr_ekey.link.packed_colour);
      NIR_PASS(_, nir, agx_nir_lower_to_per_sample);
      if (!agx_nir_unroll_g17p_samples_groups(
             nir, samples, agx_chip_isa_encoding(dev->dev.chip)) &&
          !agx_nir_unroll_g17p_samples_equiv(nir, samples, &layout))
         NIR_PASS(_, nir, agx_nir_unroll_g17p_samples_layout, samples, &layout);
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, nir, nir_opt_constant_folding);
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, nir_opt_dce);
      } while (progress);
      NIR_PASS(_, nir, agx_nir_hoist_g17p_zs_writes);
      NIR_PASS(_, nir, agx_nir_lower_g17p_tile_samples, samples);
      nir->info.fs.uses_sample_shading = false;
   } else if (agx_chip_native_agx3(dev->dev.chip)) {
      NIR_PASS(_, nir, agx_nir_lower_g17p_tile_samples, 1);
   }

   struct agx_shader_key key = shader->local_read_key;
   key.no_stop = false;
   key.secondary = false;
   key.agx3_local_read = key.dev.encoding != AGX_ISA_ENCODING_AGX2;
   key.fs.inside_sample_loop = false;
   key.fs.nr_samples = samples;
   if (partitions)
      memcpy(key.g17p_tile_partitions, partitions,
             sizeof(key.g17p_tile_partitions));

   part = rzalloc(NULL, struct agx_shader_part);
   if (!part)
      HK_LR_FAIL("oom");
   const bool compiled = agx_compile_shader_nir(nir, &key, part);
   nir = NULL;
   if (!compiled) {
      perf_debug_dev(&dev->dev, "local_read backend refusal: %s",
                     agx3_last_pack_refusal());
      HK_LR_REFUSE("backend refused local-read program");
   }
   const char *part_refusal = hk_g17p_local_read_part_refusal(shader, part);
   if (part_refusal != NULL)
      HK_LR_REFUSE(part_refusal);

   if (disk)
      hk_part_disk_put(dev, disk_key, part);
   ralloc_free(mem);
   return part;

fail:
   if (disk && final_refusal)
      disk_cache_put(dev->vk.physical->disk_cache, disk_key, refused_marker,
                     sizeof(refused_marker), NULL);
   if (eb.shader)
      ralloc_free(eb.shader);
   if (part) {
      free(part->binary);
      ralloc_free(part);
   }
   ralloc_free(mem);
   return NULL;
#undef HK_LR_REFUSE
#undef HK_LR_FAIL
}

static bool
hk_fs_partial_mrt_opaque_eligible(const struct hk_linked_shader *linked,
                                  uint8_t *written_mask_out)
{
   *written_mask_out = 0;

   if (!linked || linked->b.no_op || linked->uses_local_read_tile ||
       linked->b.g17p_colour_classes == 0 ||
       !linked->b.translucent_only_for_unwritten_rts ||
       linked->b.color_rts_written == 0)
      return false;

   agx_unpack(NULL, &linked->b.fragment_control, FRAGMENT_CONTROL, fc);
   if (fc.tag_write_disable ||
       (fc.pass_type != AGX_PASS_TYPE_TRANSLUCENT &&
        fc.pass_type != AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH))
      return false;

   *written_mask_out = linked->b.color_rts_written;
   return true;
}

static struct hk_linked_shader *
hk_get_fast_linked_locked_fs(struct hk_device *dev, struct hk_shader *shader,
                             struct hk_fast_link_key_fs *key,
                             uint32_t key_hash, bool promote_fast)
{
   /* TODO: prolog without fs needs to work too... */
   bool needs_prolog = key->prolog.statistics || key->prolog.run_zs_tests ||
                       key->prolog.cull_distance_size ||
                       key->prolog.api_sample_mask != 0xff;

   struct agx_shader_part *prolog = NULL;
   if (needs_prolog) {
      prolog = hk_get_prolog_epilog(dev, &key->prolog, sizeof(key->prolog),
                                    build_fs_prolog, false, false,
                                    key->prolog.cf_base, 0,
                                    key->prolog.nr_samples);
      if (!prolog) {
         mesa_loge("fragment prolog compilation failed: stats=%u cull=%u "
                   "api-mask=%#x run-zs=%u cf-base=%u",
                   key->prolog.statistics, key->prolog.cull_distance_size,
                   key->prolog.api_sample_mask, key->prolog.run_zs_tests,
                   key->prolog.cf_base);
         return NULL;
      }
   }

   /* If sample shading is used, don't stop at the epilog, there's a
    * footer that the fast linker will insert to stop.
    */
   bool epilog_stop = (key->nr_samples_shaded == 0);

   /* A G17P epilog selects each written target's pixel classes from its
    * position among all of the framebuffer's colour targets. */
   BITSET_DECLARE(g17p_tile_partitions, AGX_G17P_MAX_BYTES_PER_SAMPLE) = {0};
   if (agx_chip_agx3_path(dev->dev.chip)) {
      struct agx_tilebuffer_layout tib =
         agx_fs_epilog_tilebuffer_layout(&key->epilog);
      for (unsigned rt = 0; rt < ARRAY_SIZE(tib.logical_format); ++rt) {
         if (tib.logical_format[rt] != PIPE_FORMAT_NONE && !tib.spilled[rt])
            BITSET_SET(g17p_tile_partitions, tib._offset_B[rt]);
      }
      if (BITSET_COUNT(g17p_tile_partitions) < 2)
         BITSET_ZERO(g17p_tile_partitions);
   }

   /* On-chip tile-memory local_read: compile a monolithic fragment program
    * reading eligible color input attachments directly from the tilebuffer.
    * Any refusal falls through to the split DRAM path below. */
   if (key->local_read.enabled && !prolog && shader->local_read_nir) {
      struct agx_shader_part *mono = hk_g17p_local_read_inline_epilog_part(
         dev, shader, &key->epilog, &key->local_read, g17p_tile_partitions);
      if (mono) {
         struct hk_shader *layout =
            hk_g17p_layout_shader_create_local_read(dev, shader, mono);
         struct hk_linked_shader *mono_linked =
            layout ? hk_fast_link_part(dev, true, layout, NULL, NULL, NULL, 0,
                                       NULL)
                   : NULL;
         free(mono->binary);
         ralloc_free(mono);
         if (mono_linked) {
            mono_linked->g17p_layout = layout;
            mono_linked->uses_local_read_tile = true;
            mono_linked->g17p_blend_constant_base =
               key->epilog.blend_constant_base;
            mono_linked->g17p_emrt_heap_base = key->epilog.emrt_heap_base;
            mono_linked->g17p_prolog_uses_root = key->prolog.statistics;
            mono_linked->fs_color_written =
               hk_fs_color_written(key, agx_chip_g17_m5(dev->dev.chip));
            hk_shader_fast_link_publish_locked_hashed(shader, mono_linked, key,
                                                      sizeof(*key), key_hash,
                                                      promote_fast);
            return mono_linked;
         }
         if (layout) {
            free(layout->b.binary);
            agx_bo_unreference(&dev->dev, layout->bo);
            free(layout);
         }
      }
   }

   /* Inline blend: try one monolithic fragment program first;
    * any refusal falls through to the split link below, unchanged. */
   const bool agx2 =
      agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2;
   const bool uniform_blend = (agx2 || agx_chip_g17_m5(dev->dev.chip)) &&
                              !shader->info.fs.m5_inline_sample_shading &&
                              !shader->g17p_mono_preoptimized &&
                              hk_uniform_blend_key(&key->epilog);
   if ((uniform_blend || shader->info.fs.m5_inline_sample_shading ||
        (agx_chip_native_or_m5(dev->dev.chip) &&
         (agx_get_fs_structure_flags() & AGX_FS_STRUCTURE_INLINE_BLEND))) &&
       !prolog && key->nr_samples_shaded == 0 && shader->g17p_mono_nir) {
      struct agx_shader_part *mono = hk_g17p_inline_epilog_part(
         dev, shader, &key->epilog, g17p_tile_partitions, uniform_blend);
      if (mono) {
         /* An M5 uniform-colour blend variant links with its own launch
          * source. Any other program with its own constant program brings
          * its own uniform layout; link it as the main of a shader
          * describing that layout. */
         const bool m5_blend = uniform_blend && !agx2;
         const bool own_layout =
            !m5_blend && (agx2 || hk_g17p_mono_own_layout(shader, mono));
         struct hk_shader *layout =
            own_layout ? hk_g17p_layout_shader_create(dev, shader, mono) : NULL;
         struct hk_linked_shader *mono_linked = NULL;
         if (m5_blend)
            mono_linked = hk_fast_link_fragment_variant(dev, shader, mono,
                                                        &key->epilog);
         else if (layout)
            mono_linked = hk_fast_link_part(dev, true, layout, NULL, NULL,
                                            NULL, 0, NULL);
         else if (!own_layout)
            mono_linked = hk_fast_link_part(dev, true, shader, mono, NULL,
                                            NULL, 0, NULL);
         free(mono->binary);
         ralloc_free(mono);
         if (mono_linked)
            mono_linked->g17p_layout = layout;
         else if (layout) {
            free(layout->b.binary);
            agx_bo_unreference(&dev->dev, layout->bo);
            free(layout);
         }
         if (mono_linked) {
            mono_linked->g17p_blend_constant_base =
               key->epilog.blend_constant_base;
            mono_linked->g17p_emrt_heap_base = key->epilog.emrt_heap_base;
            mono_linked->g17p_prolog_uses_root = key->prolog.statistics;
            mono_linked->fs_color_written =
               hk_fs_color_written(key, agx_chip_g17_m5(dev->dev.chip));
            mono_linked->partial_mrt_opaque_eligible =
               hk_fs_partial_mrt_opaque_eligible(
                  mono_linked, &mono_linked->partial_mrt_written_mask);
            hk_shader_fast_link_publish_locked_hashed(shader, mono_linked, key,
                                                      sizeof(*key), key_hash,
                                                      promote_fast);
            return mono_linked;
         }
      }
   }

   if (shader->info.fs.m5_inline_sample_shading) {
      mesa_loge("M5: required inline sample shading could not be linked");
      return NULL;
   }

   hk_internal_builder_t epilog_builder =
      (agx_chip_native_agx3(dev->dev.chip) ||
       (agx_chip_g17_m5(dev->dev.chip) &&
        (key->epilog.link.sample_shading ||
         key->epilog.native_spills)))
         ? build_g17p_fs_epilog
      : dev->dev.chip == AGX_CHIP_G18G &&
            (key->epilog.nr_samples == 2 || key->epilog.nr_samples == 4)
         ? build_g18_msaa4_fs_epilog
         : agx_nir_fs_epilog;
   struct agx_shader_part *epilog =
      hk_get_prolog_epilog(dev, &key->epilog, sizeof(key->epilog),
                           epilog_builder,
                           true, epilog_stop, 0, g17p_tile_partitions,
                           agx_chip_agx3_path(dev->dev.chip)
                              ? key->epilog.nr_samples
                              : 0);
   if (!epilog) {
      uint32_t link = 0;
      memcpy(&link, &key->epilog.link, sizeof(link));
      mesa_loge("fragment epilog compilation failed: link=%#010x samples=%u "
                "shaded=%u stop=%u small=%u preserve-zero=%u g17p-tile=%u "
                "formats=%x/%x/%x/%x remap=%d/%d/%d/%d",
                link, key->epilog.nr_samples, key->nr_samples_shaded,
                epilog_stop, key->epilog.force_small_tile,
                key->epilog.preserve_zero_mask, key->epilog.g17p_tile_formats,
                key->epilog.rt_formats[0], key->epilog.rt_formats[1],
                key->epilog.rt_formats[2], key->epilog.rt_formats[3],
                key->epilog.remap[0], key->epilog.remap[1],
                key->epilog.remap[2], key->epilog.remap[3]);
      /* The whole key, so that the failing part can be rebuilt offline. */
      char hex[2 * sizeof(key->epilog) + 1];
      for (unsigned i = 0; i < sizeof(key->epilog); ++i)
         snprintf(hex + 2 * i, 3, "%02x", ((const uint8_t *)&key->epilog)[i]);
      mesa_loge("fragment epilog key: %s", hex);
      return NULL;
   }

   struct hk_linked_shader *linked =
      hk_fast_link(dev, true, shader, prolog, epilog, key->nr_samples_shaded);
   if (!linked) {
      uint32_t link_info = 0;
      memcpy(&link_info, &key->epilog.link, sizeof(link_info));
      mesa_loge("fragment fast-link failed: link=%#010x samples=%u shaded=%u "
                "prolog=%u main=%u epilog=%u",
                link_info, key->epilog.nr_samples, key->nr_samples_shaded,
                prolog != NULL, shader->b.binary != NULL,
                epilog->binary != NULL);
      return NULL;
   }
   linked->g17p_blend_constant_base = key->epilog.blend_constant_base;
   linked->g17p_emrt_heap_base = key->epilog.emrt_heap_base;
   linked->g17p_prolog_uses_root = key->prolog.statistics;
   linked->fs_color_written =
      hk_fs_color_written(key, agx_chip_g17_m5(dev->dev.chip));
   linked->partial_mrt_opaque_eligible =
      hk_fs_partial_mrt_opaque_eligible(linked,
                                        &linked->partial_mrt_written_mask);

   hk_shader_fast_link_publish_locked_hashed(shader, linked, key, sizeof(*key),
                                             key_hash, promote_fast);
   return linked;
}

static __attribute__((noinline)) struct hk_linked_shader *
hk_get_fast_linked_slow(struct hk_device *dev, struct hk_shader *shader,
                        void *key, uint32_t key_hash, bool key_hash_valid,
                        bool promote_fast)
{
   const size_t key_size = hk_fast_link_key_size(shader->info.stage);
   if (!key_hash_valid)
      key_hash = hk_shader_fast_link_key_hash(key, key_size);

   struct hk_linked_shader *linked;
   simple_mtx_lock(&shader->linked.lock);

   if (!hk_shader_ensure_link_ht_locked(shader)) {
      simple_mtx_unlock(&shader->linked.lock);
      return NULL;
   }

   struct hash_entry *ent =
      _mesa_hash_table_search_pre_hashed(shader->linked.ht, key_hash, key);

   if (ent) {
      linked = ent->data;
      if (promote_fast)
         hk_shader_fast_link_promote_locked(shader, linked);
   } else {
      if (shader->info.stage == MESA_SHADER_VERTEX)
         linked = hk_get_fast_linked_locked_vs(dev, shader, key, key_hash,
                                               promote_fast);
      else if (shader->info.stage == MESA_SHADER_FRAGMENT)
         linked = hk_get_fast_linked_locked_fs(dev, shader, key, key_hash,
                                               promote_fast);
      else
         UNREACHABLE("invalid stage");
   }

   simple_mtx_unlock(&shader->linked.lock);
   return linked;
}

/* Prelink into shader->linked.ht without consuming lock-free fast[] slots so
 * never-drawn pipeline or shader-object prelinks cannot crowd out hot variants
 * that are actually drawn (the first draw promotes any ht hit into fast[]). */
static void
hk_prelink_fast_linked(struct hk_device *dev, struct hk_shader *shader,
                       void *key)
{
   const size_t key_size = hk_fast_link_key_size(shader->info.stage);
   uint32_t key_hash = 0;
   bool key_hash_valid = false;
   if (hk_shader_fast_link_lookup_lockfree_hashed(shader, key, key_size,
                                                  &key_hash, &key_hash_valid))
      return;

   (void)hk_get_fast_linked_slow(dev, shader, key, key_hash, key_hash_valid,
                                 false);
}

/*
 * First, look for a fully linked variant lock-free. Else, acquire the lock
 * and search the hash table or build the required shader parts and link.
 */
struct hk_linked_shader *
hk_get_fast_linked(struct hk_device *dev, struct hk_shader *shader, void *key)
{
   const size_t key_size = hk_fast_link_key_size(shader->info.stage);
   uint32_t key_hash = 0;
   bool key_hash_valid = false;
   struct hk_linked_shader *linked =
      hk_shader_fast_link_lookup_lockfree_hashed(shader, key, key_size,
                                                 &key_hash, &key_hash_valid);
   if (likely(linked))
      return linked;

   return hk_get_fast_linked_slow(dev, shader, key, key_hash, key_hash_valid,
                                  true);
}

static __attribute__((hot)) bool
hk_update_fast_linked(struct hk_cmd_buffer *cmd, struct hk_shader *shader,
                      void *key)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   mesa_shader_stage stage = shader->info.stage;
   size_t key_size;

   if (stage == MESA_SHADER_VERTEX) {
      key_size = sizeof(gfx->fast_link_vs.key);
      if (gfx->fast_link_vs.valid && gfx->fast_link_vs.shader == shader &&
          memcmp(&gfx->fast_link_vs.key, key, key_size) == 0 &&
          gfx->linked[stage] != NULL)
         return true;
   } else {
      assert(stage == MESA_SHADER_FRAGMENT);
      key_size = sizeof(gfx->fast_link_fs.key);
      if (gfx->fast_link_fs.valid && gfx->fast_link_fs.shader == shader &&
          memcmp(&gfx->fast_link_fs.key, key, key_size) == 0 &&
          gfx->linked[stage] != NULL)
         return true;
   }

   uint32_t key_hash = 0;
   bool key_hash_valid = false;
   struct hk_linked_shader *new =
      hk_shader_fast_link_lookup_lockfree_hashed(shader, key, key_size,
                                                 &key_hash, &key_hash_valid);
   if (unlikely(!new)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      new = hk_get_fast_linked_slow(dev, shader, key, key_hash, key_hash_valid,
                                    true);
      if (!new) {
         mesa_loge("failed to compile or link required %s shader parts",
                   _mesa_shader_stage_to_string(stage));
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }
   }

   if (gfx->linked[stage] != new) {
      gfx->linked[stage] = new;
      gfx->linked_dirty |= BITFIELD_BIT(stage);
   }

   if (stage == MESA_SHADER_VERTEX) {
      gfx->fast_link_vs.shader = shader;
      memcpy(&gfx->fast_link_vs.key, key, sizeof(gfx->fast_link_vs.key));
      gfx->fast_link_vs.valid = true;
   } else {
      gfx->fast_link_fs.shader = shader;
      memcpy(&gfx->fast_link_fs.key, key, sizeof(gfx->fast_link_fs.key));
      gfx->fast_link_fs.valid = true;
   }
   return true;
}

static enum agx_polygon_mode
translate_polygon_mode(VkPolygonMode vk_mode)
{
   static_assert((enum agx_polygon_mode)VK_POLYGON_MODE_FILL ==
                 AGX_POLYGON_MODE_FILL);
   static_assert((enum agx_polygon_mode)VK_POLYGON_MODE_LINE ==
                 AGX_POLYGON_MODE_LINE);
   static_assert((enum agx_polygon_mode)VK_POLYGON_MODE_POINT ==
                 AGX_POLYGON_MODE_POINT);

   assert(vk_mode <= VK_POLYGON_MODE_POINT);
   return (enum agx_polygon_mode)vk_mode;
}

static enum agx_zs_func
translate_compare_op(VkCompareOp vk_mode)
{
   static_assert((enum agx_zs_func)VK_COMPARE_OP_NEVER == AGX_ZS_FUNC_NEVER);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_LESS == AGX_ZS_FUNC_LESS);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_EQUAL == AGX_ZS_FUNC_EQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_LESS_OR_EQUAL ==
                 AGX_ZS_FUNC_LEQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_GREATER ==
                 AGX_ZS_FUNC_GREATER);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_NOT_EQUAL ==
                 AGX_ZS_FUNC_NOT_EQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_GREATER_OR_EQUAL ==
                 AGX_ZS_FUNC_GEQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_ALWAYS == AGX_ZS_FUNC_ALWAYS);

   assert(vk_mode <= VK_COMPARE_OP_ALWAYS);
   return (enum agx_zs_func)vk_mode;
}

static enum agx_stencil_op
translate_stencil_op(VkStencilOp vk_op)
{
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_KEEP ==
                 AGX_STENCIL_OP_KEEP);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_ZERO ==
                 AGX_STENCIL_OP_ZERO);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_REPLACE ==
                 AGX_STENCIL_OP_REPLACE);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_INCREMENT_AND_CLAMP ==
                 AGX_STENCIL_OP_INCR_SAT);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_DECREMENT_AND_CLAMP ==
                 AGX_STENCIL_OP_DECR_SAT);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_INVERT ==
                 AGX_STENCIL_OP_INVERT);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_INCREMENT_AND_WRAP ==
                 AGX_STENCIL_OP_INCR_WRAP);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_DECREMENT_AND_WRAP ==
                 AGX_STENCIL_OP_DECR_WRAP);

   return (enum agx_stencil_op)vk_op;
}

static struct agx_fragment_stencil_packed
hk_pack_stencil_face(struct vk_stencil_test_face_state s, bool enabled)
{
   struct agx_fragment_stencil_packed packed;

   if (enabled) {
      agx_pack(&packed, FRAGMENT_STENCIL, cfg) {
         cfg.compare = translate_compare_op(s.op.compare);
         cfg.write_mask = s.write_mask;
         cfg.read_mask = s.compare_mask;

         cfg.depth_pass = translate_stencil_op(s.op.pass);
         cfg.depth_fail = translate_stencil_op(s.op.depth_fail);
         cfg.stencil_fail = translate_stencil_op(s.op.fail);
      }
   } else {
      agx_pack(&packed, FRAGMENT_STENCIL, cfg) {
         cfg.compare = AGX_ZS_FUNC_ALWAYS;
         cfg.write_mask = 0xFF;
         cfg.read_mask = 0xFF;

         cfg.depth_pass = AGX_STENCIL_OP_KEEP;
         cfg.depth_fail = AGX_STENCIL_OP_KEEP;
         cfg.stencil_fail = AGX_STENCIL_OP_KEEP;
      }
   }

   return packed;
}

static void
hk_ppp_push_stencil_face(struct agx_ppp_update *ppp,
                         struct vk_stencil_test_face_state s, bool enabled)
{
   struct agx_fragment_stencil_packed packed =
      hk_pack_stencil_face(s, enabled);
   agx_ppp_push_packed(ppp, &packed, FRAGMENT_STENCIL);
}

static bool
hk_stencil_test_enabled(struct hk_cmd_buffer *cmd)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   return dyn->ds.stencil.test_enable &&
          render->stencil_att.vk_format != VK_FORMAT_UNDEFINED;
}

static bool
hk_emit_hal300_vp_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        enum agx_chip chip, unsigned viewport_count,
                        unsigned scissor_index, const unsigned minx[],
                        const unsigned miny[], const unsigned maxx[],
                        const unsigned maxy[], const VkViewport viewports[],
                        uint8_t **out)
{
   if (!out || !*out || viewport_count == 0 ||
       viewport_count > AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS ||
       !agx_ppp_hal300_depth_bias_scissor_core_supported(chip))
      return false;

   const size_t scissor_offset =
      (size_t)scissor_index * AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH;
   const size_t scissor_size =
      (size_t)viewport_count * AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH;
   if (scissor_offset > cs->scissor.size ||
       scissor_size > cs->scissor.size - scissor_offset)
      return false;

   const uint64_t scissor_base =
      hk_pool_upload(cmd, (const uint8_t *)cs->scissor.data + scissor_offset,
                     scissor_size, 64);

   static const uint8_t zero_depth_bias[AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH];
   const void *depth_bias = zero_depth_bias;
   if (cs->depth_bias.size >= AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH) {
      depth_bias = (const uint8_t *)cs->depth_bias.data + cs->depth_bias.size -
                   AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH;
   }

   const uint64_t depth_bias_base =
      hk_pool_upload(cmd, depth_bias,
                     AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH, 64);
   if (!scissor_base || !depth_bias_base)
      return false;

   struct agx_ppp_hal300_depth_bias_scissor_bases bases;
   const struct agx_ppp_hal300_depth_bias_scissor_bases_fields base_fields = {
      .depth_bias_base = depth_bias_base,
      .scissor_base = scissor_base,
   };
   if (!agx_ppp_hal300_depth_bias_scissor_bases_pack(chip, &base_fields,
                                                     &bases))
      return false;

   struct agx_ppp_viewport_payload_fields viewport_fields = {
      .viewport_count = viewport_count,
   };

   for (unsigned i = 0; i < viewport_count; ++i) {
      uint8_t region_clip[AGX_REGION_CLIP_LENGTH];
      agx_pack(region_clip, REGION_CLIP, cfg) {
         cfg.enable = true;
         cfg.min_x = minx[i] / 32;
         cfg.min_y = miny[i] / 32;
         cfg.max_x = DIV_ROUND_UP(MAX2(maxx[i], 1), 32);
         cfg.max_y = DIV_ROUND_UP(MAX2(maxy[i], 1), 32);
      }
      memcpy(&viewport_fields.region_clip_raw[i], region_clip,
             sizeof(region_clip));

      const VkViewport *vp = &viewports[i];
      viewport_fields.viewports[i] =
         (struct agx_ppp_viewport_transform_raw){
            .translate_x = fui(vp->x + 0.5f * vp->width),
            .scale_x = fui(vp->width * 0.5f),
            .translate_y = fui(vp->y + 0.5f * vp->height),
            .scale_y = fui(vp->height * 0.5f),
            .translate_z = fui(vp->minDepth),
            .scale_z = fui(vp->maxDepth - vp->minDepth),
         };
   }

   uint8_t viewport_control[AGX_VIEWPORT_CONTROL_LENGTH];
   agx_pack(viewport_control, VIEWPORT_CONTROL, cfg)
      ;
   memcpy(&viewport_fields.viewport_control_raw, viewport_control,
          sizeof(viewport_control));

   struct agx_ppp_viewport_payload_core viewport;
   if (!agx_ppp_viewport_payload_core_pack(chip, &viewport_fields, &viewport))
      return false;

   const uint64_t bases_gpu =
      hk_pool_upload(cmd, bases.bytes, bases.length, AGX_PPP_HEADER_ALIGN);
   const uint64_t viewport_gpu =
      hk_pool_upload(cmd, viewport.bytes, viewport.length,
                     AGX_PPP_HEADER_ALIGN);
   if (!bases_gpu || !viewport_gpu)
      return false;

   /* Keep emission transactional: both exact PPP pointers are staged before
    * the caller's live control-stream cursor is advanced. HAL300's initial
    * render-state path emits the viewport update before the base update. */
   uint8_t records[2 * AGX_PPP_STATE_LENGTH];
   uint8_t *record = records;
   if (!hk_ppp_emit_state(chip, &record, viewport_gpu, viewport.length) ||
       !hk_ppp_emit_state(chip, &record, bases_gpu, bases.length) ||
       record != records + sizeof(records))
      return false;

   memcpy(*out, records, sizeof(records));
   *out += sizeof(records);
   return true;
}












static unsigned
hk_effective_viewport_count(struct hk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (gfx->shaders[MESA_SHADER_MESH]) {
      const struct hk_mesh_info *mesh = &hk_bound_hw_vs(gfx)->info.mesh;
      if (!((mesh->vertex_outputs | mesh->primitive_outputs) &
            (VARYING_BIT_VIEWPORT | VARYING_BIT_LAYER)))
         return 1;
   }
   return MAX2(dyn->vp.viewport_count, 1);
}

/* Hardware depth clamp bounds for one viewport. The PPP depth clamp flag is
 * the inverse of depth clip (see hk_flush_ppp_state), so with API depth clamp
 * off the bounds stay [0, 1]. VK_EXT_depth_clamp_control replaces the viewport
 * range with a user range; without depthRangeUnrestricted it lies in [0, 1].
 */
static inline void
hk_depth_clamp_bounds(const struct vk_dynamic_graphics_state *dyn,
                      const VkViewport *vp, float *min_z, float *max_z)
{
   if (!dyn->rs.depth_clamp_enable) {
      *min_z = 0.0f;
      *max_z = 1.0f;
   } else if (dyn->vp.depth_clamp_mode ==
              VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT) {
      *min_z = dyn->vp.depth_clamp_range.minDepthClamp;
      *max_z = dyn->vp.depth_clamp_range.maxDepthClamp;
   } else {
      *min_z = MIN2(vp->minDepth, vp->maxDepth);
      *max_z = MAX2(vp->minDepth, vp->maxDepth);
   }
}

/* Range for a depth value the fragment shader writes (root fs_depth_clamp).
 * The fragment shader does not know which viewport its primitive used, so with
 * several viewports this is the union of their clamp ranges: exact for one
 * viewport, for a user-defined clamp range, and for viewports sharing a depth
 * range. */
static void
hk_fs_depth_clamp_range(const struct vk_dynamic_graphics_state *dyn,
                        float range[2])
{
   const unsigned count = MAX2(dyn->vp.viewport_count, 1);

   hk_depth_clamp_bounds(dyn, &dyn->vp.viewports[0], &range[0], &range[1]);
   for (unsigned i = 1; i < count; ++i) {
      float min_z, max_z;
      hk_depth_clamp_bounds(dyn, &dyn->vp.viewports[i], &min_z, &max_z);
      range[0] = MIN2(range[0], min_z);
      range[1] = MAX2(range[1], max_z);
   }
}

static void
hk_compute_vp_scissor_rects(const struct vk_dynamic_graphics_state *dyn,
                            uint32_t fb_width, uint32_t fb_height,
                            unsigned count, unsigned minx[], unsigned miny[],
                            unsigned maxx[], unsigned maxy[])
{
   const unsigned api_viewports = MIN2(dyn->vp.viewport_count, count);
   const unsigned api_scissors = MIN2(dyn->vp.scissor_count, count);

   /* We implicitly scissor to the viewport. Clamp float coordinates before
    * converting to unsigned so negative minimums clip to zero instead of
    * wrapping to huge unsigned coordinates.
    */
   for (uint32_t i = 0; i < api_viewports; i++) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      minx[i] = CLAMP(MIN2(vp->x, vp->x + vp->width), 0.0f, (float)fb_width);
      miny[i] = CLAMP(MIN2(vp->y, vp->y + vp->height), 0.0f, (float)fb_height);
      maxx[i] = CLAMP(MAX2(vp->x, vp->x + vp->width), 0.0f, (float)fb_width);
      maxy[i] = CLAMP(MAX2(vp->y, vp->y + vp->height), 0.0f, (float)fb_height);
   }

   /* Additionally clamp to the framebuffer so we don't rasterize
    * off-screen pixels.
    */
   for (unsigned i = 0; i < count; ++i) {
      minx[i] = MIN2(minx[i], fb_width);
      maxx[i] = MIN2(maxx[i], fb_width);
      miny[i] = MIN2(miny[i], fb_height);
      maxy[i] = MIN2(maxy[i], fb_height);
   }

   /* We additionally apply any API scissors */
   for (unsigned i = 0; i < api_scissors; ++i) {
      const VkRect2D *s = &dyn->vp.scissors[i];
      const uint32_t sx0 = MAX2(s->offset.x, 0);
      const uint32_t sy0 = MAX2(s->offset.y, 0);
      const uint64_t sx1 = (uint64_t)sx0 + s->extent.width;
      const uint64_t sy1 = (uint64_t)sy0 + s->extent.height;

      minx[i] = MAX2(minx[i], sx0);
      miny[i] = MAX2(miny[i], sy0);
      maxx[i] = MIN2(maxx[i], (unsigned)MIN2(sx1, (uint64_t)fb_width));
      maxy[i] = MIN2(maxy[i], (unsigned)MIN2(sy1, (uint64_t)fb_height));
   }

   /* A disjoint intersection is empty, not an inverted 16-bit rectangle. */
   for (unsigned i = 0; i < count; ++i) {
      minx[i] = MIN2(minx[i], maxx[i]);
      miny[i] = MIN2(miny[i], maxy[i]);
   }
}

static void
hk_flush_vp_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint8_t **out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool hal300 =
      agx_chip_command_stream_generation(dev->dev.chip) ==
      AGX_CS_GENERATION_HAL300;
   /* The viewport records are PPP state too: re-emit the graphics core after
    * them rather than rely on what the stream latched before. */
   cs->m5_ppp_emitted_valid = false;
   cs->g17p_bind_tail.valid = false;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   static_assert(AGX_SCISSOR_LENGTH ==
                 AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH);

   /* We always need at least 1 viewport for the hardware. With rasterizer
    * discard the app may not supply any, but we can just program garbage.
    */
   const unsigned count = hk_effective_viewport_count(cmd);

   unsigned minx[HK_MAX_VIEWPORTS] = {0}, miny[HK_MAX_VIEWPORTS] = {0};
   unsigned maxx[HK_MAX_VIEWPORTS] = {0}, maxy[HK_MAX_VIEWPORTS] = {0};

   hk_compute_vp_scissor_rects(dyn, cmd->state.gfx.render.cr.width,
                               cmd->state.gfx.render.cr.height, count, minx,
                               miny, maxx, maxy);

   /* Upload a hardware scissor for each viewport, whether there's a
    * corresponding API scissor or not.
    */
   unsigned index = cs->scissor.size / AGX_SCISSOR_LENGTH;
   uint8_t *scissors =
      util_dynarray_grow_bytes(&cs->scissor, count, AGX_SCISSOR_LENGTH);

   for (unsigned i = 0; i < count; ++i) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      /* These settings in conjunction with the PPP control depth clip/clamp
       * settings implement depth clip/clamping. Properly setting them
       * together is required for conformant depth clip enable.
       *
       * TODO: Reverse-engineer the finer interactions here.
       */
      float min_z, max_z;
      hk_depth_clamp_bounds(dyn, vp, &min_z, &max_z);
      uint8_t *record = scissors + i * AGX_SCISSOR_LENGTH;

      if (hal300) {
         const struct agx_ppp_hal300_scissor_record_fields fields = {
            .max_x = maxx[i],
            .min_x = minx[i],
            .max_y = maxy[i],
            .min_y = miny[i],
            .min_z_raw = fui(min_z),
            .max_z_raw = fui(max_z),
         };
         struct agx_ppp_hal300_scissor_record exact;
         if (!agx_ppp_hal300_scissor_record_pack(dev->dev.chip, &fields,
                                                  &exact)) {
            mesa_loge("no grounded HAL300 scissor record for %s",
                      agx_chip_name(dev->dev.chip));
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         memcpy(record, exact.bytes, exact.length);
      } else {
         agx_pack(record, SCISSOR, cfg) {
            cfg.min_x = minx[i];
            cfg.min_y = miny[i];
            cfg.max_x = maxx[i];
            cfg.max_y = maxy[i];
            cfg.min_z = min_z;
            cfg.max_z = max_z;
         }
      }
   }

   if (hal300) {
      if (!hk_emit_hal300_vp_state(cmd, cs, dev->dev.chip, count, index, minx,
                                   miny, maxx, maxy, dyn->vp.viewports, out)) {
         mesa_loge("no grounded HAL300 viewport/base emitter for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      }
      return;
   }

   /* Upload state */
   struct AGX_PPP_HEADER present = {
      .depth_bias_scissor = true,
      .region_clip = true,
      .viewport = true,
      .viewport_count = count,
   };

   size_t size = agx_ppp_update_size(&present);
   struct agx_ptr T = hk_pool_vdm_alloc(cmd, size, AGX_PPP_HEADER_ALIGN);
   if (!T.cpu)
      return;

   struct agx_ppp_update ppp = agx_new_ppp_update(T, size, &present);

   agx_ppp_push(&ppp, DEPTH_BIAS_SCISSOR, cfg) {
      cfg.scissor = index;

      /* Use the current depth bias, we allocate linearly */
      unsigned count = cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH;
      cfg.depth_bias = count ? count - 1 : 0;
   };

   for (unsigned i = 0; i < count; ++i) {
      agx_ppp_push(&ppp, REGION_CLIP, cfg) {
         cfg.enable = true;
         cfg.min_x = minx[i] / 32;
         cfg.min_y = miny[i] / 32;
         cfg.max_x = DIV_ROUND_UP(MAX2(maxx[i], 1), 32);
         cfg.max_y = DIV_ROUND_UP(MAX2(maxy[i], 1), 32);
      }
   }

   agx_ppp_push(&ppp, VIEWPORT_CONTROL, cfg)
      ;

   /* Upload viewports */
   for (unsigned i = 0; i < count; ++i) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      agx_ppp_push(&ppp, VIEWPORT, cfg) {
         cfg.translate_x = vp->x + 0.5f * vp->width;
         cfg.translate_y = vp->y + 0.5f * vp->height;
         cfg.translate_z = vp->minDepth;

         cfg.scale_x = vp->width * 0.5f;
         cfg.scale_y = vp->height * 0.5f;
         cfg.scale_z = vp->maxDepth - vp->minDepth;
      }
   }

   const bool ppp_ok = agx_ppp_legacy_payload_supported(dev->dev.chip) &&
                       agx_ppp_fini(dev->dev.chip, out, &ppp);
   if (!ppp_ok) {
      mesa_loge("no grounded legacy PPP payload/finalizer for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   }
}

static enum agx_object_type
translate_object_type(enum mesa_prim topology)
{
   static_assert(MESA_PRIM_LINES < MESA_PRIM_LINE_STRIP);
   static_assert(MESA_PRIM_TRIANGLES >= MESA_PRIM_LINE_STRIP);

   if (topology == MESA_PRIM_POINTS)
      return AGX_OBJECT_TYPE_POINT_SPRITE_UV01;
   else if (topology <= MESA_PRIM_LINE_STRIP)
      return AGX_OBJECT_TYPE_LINE;
   else
      return AGX_OBJECT_TYPE_TRIANGLE;
}

static enum agx_primitive
translate_hw_primitive_topology(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return AGX_PRIMITIVE_POINTS;
   case MESA_PRIM_LINES:
      return AGX_PRIMITIVE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return AGX_PRIMITIVE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return AGX_PRIMITIVE_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return AGX_PRIMITIVE_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return AGX_PRIMITIVE_TRIANGLE_FAN;
   default:
      UNREACHABLE("Invalid hardware primitive topology");
   }
}

static inline enum agx_vdm_vertex
translate_vdm_vertex(unsigned vtx)
{
   static_assert(AGX_VDM_VERTEX_0 == 0);
   static_assert(AGX_VDM_VERTEX_1 == 1);
   static_assert(AGX_VDM_VERTEX_2 == 2);

   assert(vtx <= 2);
   return vtx;
}

static inline enum agx_ppp_vertex
translate_ppp_vertex(unsigned vtx)
{
   static_assert(AGX_PPP_VERTEX_0 == 0 + 1);
   static_assert(AGX_PPP_VERTEX_1 == 1 + 1);
   static_assert(AGX_PPP_VERTEX_2 == 2 + 1);

   assert(vtx <= 2);
   return vtx + 1;
}

/* The value a draw's indices are compared with for primitive restart. An
 * application draw restarts at the dynamic index, the custom one from
 * VK_EXT_primitive_restart_index or the default of the bound index type.
 * Geometry shading and transform feedback instead draw an index buffer that
 * poly generates, which restarts at the all-ones value of its own index size;
 * the same fixed value is kept for draws that do not restart.
 */
static uint32_t
hk_draw_restart_index(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   if (!draw.indexed)
      return 0;

   if (!draw.restart || cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY])
      return agx_primitive_restart_index(draw.index_size);

   return cmd->vk.dynamic_graphics_state.ia.primitive_restart_index;
}

static void
hk_flush_index(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_api_shader *gs = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
   uint32_t index = cmd->vk.dynamic_graphics_state.ia.primitive_restart_index;

   if (gs) {
      enum poly_gs_shape shape =
         gs->variants[HK_GS_VARIANT_COUNT].info.gs.shape;
      index = BITFIELD_MASK(8 * poly_gs_index_size(shape));
   }

   /* VDM State updates are relatively expensive, so only emit them when the
    * restart index changes. This is simpler than accurate dirty tracking.
    */
   if (!cs->restart_index_set || cs->restart_index != index) {
      uint8_t *out = cs->current;
      agx_push(out, VDM_STATE, cfg) {
         cfg.restart_index_present = true;
      }

      agx_push(out, VDM_STATE_RESTART_INDEX, cfg) {
         cfg.value = index;
      }

      cs->current = out;
      cs->restart_index = index;
      cs->restart_index_set = true;
   }
}

/* M5 (G17G/G17S/G17C): a HAL300 Index List carries no restart value, whether
 * hk writes it or the robust index kernel does; the hardware compares the
 * indices with the stream's restart state. Program that state with the
 * draw's own index (the custom one from VK_EXT_primitive_restart_index or
 * the default of the index type) before the list. Returns the new write
 * pointer.
 */
static uint8_t *
hk_m5_emit_restart_index(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                         uint8_t *out, struct agx_draw draw)
{
   const uint32_t index = hk_draw_restart_index(cmd, draw);
   if (cs->restart_index_set && cs->restart_index == index)
      return out;

   agx_push(out, VDM_STATE, cfg) {
      cfg.restart_index_present = true;
   }
   agx_push(out, VDM_STATE_RESTART_INDEX, cfg) {
      cfg.value = index;
   }
   cs->restart_index = index;
   cs->restart_index_set = true;
   return out;
}

static float hk_depth_bias_factor(VkFormat format, bool exact,
                                  bool force_unorm);

/* Every refusal below is a real capability gap that silently drops the draw.
 * Report the exact check that refused, once per site, so a failing
 * application names a specific unimplemented G17P bind-tail field
 * instead of a single opaque message. */
static __attribute__((cold, noinline)) bool
hk_g17p_bind_tail_refused(unsigned line)
{
   static uint32_t reported[64];
   static unsigned nr_reported;
   for (unsigned i = 0; i < nr_reported; ++i) {
      if (reported[i] == line)
         return false;
   }
   if (nr_reported < ARRAY_SIZE(reported))
      reported[nr_reported++] = line;
   mesa_loge("G17P native bind tail refused at hk_cmd_draw.c:%u", line);
   return false;
}

static bool
hk_g17p_bind_tail_state_matches_impl(
   const struct hk_cmd_buffer *cmd,
   const struct hk_g17p_prepared_bind_tail *prepared, bool ignore_cull);

static inline bool
hk_g17p_front_face_ccw(const struct hk_cmd_buffer *cmd)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   bool front_face_ccw = dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
   if (gfx->shaders[MESA_SHADER_TESS_CTRL] &&
       !gfx->shaders[MESA_SHADER_GEOMETRY]) {
      front_face_ccw ^= gfx->tess.info.ccw;
      front_face_ccw ^= dyn->ts.domain_origin ==
                        VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
   }
   return front_face_ccw;
}

static void
hk_g17p_bind_tail_dyn_capture(const struct vk_dynamic_graphics_state *dyn,
                              struct hk_g17p_bind_tail_dyn_state *out)
{
   const unsigned vp_count = MAX2(dyn->vp.viewport_count, 1);
   assert(vp_count <= AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS);
   assert(dyn->vp.scissor_count <= AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS);

   if (likely(vp_count == 1)) {
      out->viewports[0] = dyn->vp.viewports[0];
   } else {
      memcpy(out->viewports, dyn->vp.viewports, vp_count * sizeof(VkViewport));
   }
   if (likely(dyn->vp.scissor_count == 1)) {
      out->scissors[0] = dyn->vp.scissors[0];
   } else if (dyn->vp.scissor_count) {
      memcpy(out->scissors, dyn->vp.scissors,
             dyn->vp.scissor_count * sizeof(VkRect2D));
   }
   out->stencil_front = dyn->ds.stencil.front;
   out->stencil_back = dyn->ds.stencil.back;
   out->rasterization_stream = dyn->rs.rasterization_stream;
   out->line_width_raw = fui(dyn->rs.line.width);
   out->depth_bias_constant_raw = fui(dyn->rs.depth_bias.constant_factor);
   out->depth_bias_clamp_raw = fui(dyn->rs.depth_bias.clamp);
   out->depth_bias_slope_raw = fui(dyn->rs.depth_bias.slope_factor);
   out->depth_bias_representation = dyn->rs.depth_bias.representation;
   out->viewport_count = dyn->vp.viewport_count;
   out->scissor_count = dyn->vp.scissor_count;
   out->depth_clip_enable = dyn->rs.depth_clip_enable;
   out->polygon_mode = dyn->rs.polygon_mode;
   out->cull_mode = dyn->rs.cull_mode;
   out->front_face = dyn->rs.front_face;
   out->line_mode = dyn->rs.line.mode;
   out->depth_compare_op = dyn->ds.depth.compare_op;
   out->domain_origin = dyn->ts.domain_origin;
   out->rasterization_samples = dyn->ms.rasterization_samples;
   out->depth_clip_negative_one_to_one =
      dyn->vp.depth_clip_negative_one_to_one;
   out->rasterizer_discard_enable = dyn->rs.rasterizer_discard_enable;
   out->depth_clamp_enable = dyn->rs.depth_clamp_enable;
   out->depth_clamp_mode = dyn->vp.depth_clamp_mode;
   out->depth_clamp_range = dyn->vp.depth_clamp_range;
   out->depth_bias_enable = dyn->rs.depth_bias.enable;
   out->depth_bias_exact = dyn->rs.depth_bias.exact;
   out->depth_test_enable = dyn->ds.depth.test_enable;
   out->depth_write_enable = dyn->ds.depth.write_enable;
   out->depth_bounds_test_enable = dyn->ds.depth.bounds_test.enable;
   out->stencil_test_enable = dyn->ds.stencil.test_enable;
}

static bool
hk_g17p_bind_tail_viewport_dyn_matches(
   const struct vk_dynamic_graphics_state *dyn,
   const struct hk_g17p_bind_tail_dyn_state *snap)
{
   if (snap->viewport_count != dyn->vp.viewport_count ||
       snap->scissor_count != dyn->vp.scissor_count ||
       snap->depth_clip_negative_one_to_one !=
          dyn->vp.depth_clip_negative_one_to_one ||
       snap->depth_clamp_enable != dyn->rs.depth_clamp_enable ||
       snap->depth_clip_enable != dyn->rs.depth_clip_enable ||
       snap->depth_bias_enable != dyn->rs.depth_bias.enable)
      return false;

   if (dyn->rs.depth_clamp_enable &&
       (snap->depth_clamp_mode != dyn->vp.depth_clamp_mode ||
        (dyn->vp.depth_clamp_mode ==
            VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT &&
         memcmp(&snap->depth_clamp_range, &dyn->vp.depth_clamp_range,
                sizeof(snap->depth_clamp_range)) != 0)))
      return false;

   if (dyn->rs.depth_bias.enable &&
       (snap->depth_bias_exact != dyn->rs.depth_bias.exact ||
        snap->depth_bias_representation != dyn->rs.depth_bias.representation ||
        snap->depth_bias_constant_raw != fui(dyn->rs.depth_bias.constant_factor) ||
        snap->depth_bias_clamp_raw != fui(dyn->rs.depth_bias.clamp) ||
        snap->depth_bias_slope_raw != fui(dyn->rs.depth_bias.slope_factor)))
      return false;

   const unsigned vp_count = MAX2(dyn->vp.viewport_count, 1);
   if (likely(vp_count == 1)) {
      if (memcmp(&snap->viewports[0], &dyn->vp.viewports[0],
                 sizeof(VkViewport)) != 0)
         return false;
   } else if (memcmp(snap->viewports, dyn->vp.viewports,
                     vp_count * sizeof(VkViewport)) != 0) {
      return false;
   }

   if (likely(dyn->vp.scissor_count == 1)) {
      if (memcmp(&snap->scissors[0], &dyn->vp.scissors[0],
                 sizeof(VkRect2D)) != 0)
         return false;
   } else if (dyn->vp.scissor_count &&
              memcmp(snap->scissors, dyn->vp.scissors,
                     dyn->vp.scissor_count * sizeof(VkRect2D)) != 0) {
      return false;
   }

   return true;
}

static ATTRIBUTE_NOINLINE bool
hk_g17p_bind_tail_dyn_matches_slow(
   const struct vk_dynamic_graphics_state *dyn,
   const struct hk_g17p_bind_tail_dyn_state *snap, bool ignore_cull)
{
   static_assert(sizeof(struct vk_stencil_test_face_state) == 7,
                 "no padding in vk_stencil_test_face_state");

   if (snap->rasterizer_discard_enable != dyn->rs.rasterizer_discard_enable ||
       snap->rasterization_stream != dyn->rs.rasterization_stream ||
       snap->polygon_mode != dyn->rs.polygon_mode ||
       snap->line_mode != dyn->rs.line.mode ||
       snap->line_width_raw != fui(dyn->rs.line.width) ||
       snap->depth_test_enable != dyn->ds.depth.test_enable ||
       snap->depth_write_enable != dyn->ds.depth.write_enable ||
       snap->depth_compare_op != dyn->ds.depth.compare_op ||
       snap->depth_bounds_test_enable != dyn->ds.depth.bounds_test.enable ||
       snap->stencil_test_enable != dyn->ds.stencil.test_enable ||
       snap->domain_origin != dyn->ts.domain_origin ||
       snap->rasterization_samples != dyn->ms.rasterization_samples ||
       memcmp(&snap->stencil_front, &dyn->ds.stencil.front,
              sizeof(snap->stencil_front)) != 0 ||
       memcmp(&snap->stencil_back, &dyn->ds.stencil.back,
              sizeof(snap->stencil_back)) != 0)
      return false;

   if (!ignore_cull && (snap->cull_mode != dyn->rs.cull_mode ||
                        snap->front_face != dyn->rs.front_face))
      return false;

   return hk_g17p_bind_tail_viewport_dyn_matches(dyn, snap);
}

static inline bool
hk_g17p_bind_tail_dyn_matches_impl(
   const struct vk_dynamic_graphics_state *dyn,
   uint64_t prepared_dynamic_generation,
   const struct hk_g17p_bind_tail_dyn_state *snap, bool ignore_cull)
{
   if (likely(prepared_dynamic_generation == dyn->generation))
      return true;
   return hk_g17p_bind_tail_dyn_matches_slow(dyn, snap, ignore_cull);
}

static bool
hk_g17p_bind_tail_viewport_matches(
   struct hk_cmd_buffer *cmd,
   const struct hk_g17p_prepared_bind_tail *prepared)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct hk_rendering_state *render = &gfx->render;

   return prepared->render_color0 ==
             (render->color_att_count == 1
                 ? render->color_att[0].iview : NULL) &&
          prepared->render_depth == render->depth_att.iview &&
          prepared->render_stencil == render->stencil_att.iview &&
          memcmp(&prepared->render_area, &render->area,
                 sizeof(prepared->render_area)) == 0 &&
          prepared->render_depth_format == render->depth_att.vk_format &&
          prepared->render_width == render->cr.width &&
          prepared->render_height == render->cr.height &&
          prepared->render_layer_count == render->layer_count &&
          prepared->render_view_mask == render->view_mask &&
          prepared->render_color_count == render->color_att_count &&
          prepared->render_samples == render->tilebuffer.nr_samples &&
          prepared->rasterizer_discard == hk_rast_discard(cmd) &&
          (prepared->object_type == AGX_OBJECT_TYPE_TRIANGLE) ==
             (gfx->object_type == AGX_OBJECT_TYPE_TRIANGLE) &&
          (prepared->dynamic_generation == dyn->generation ||
           hk_g17p_bind_tail_viewport_dyn_matches(dyn,
                                                  &gfx->g17p_bind_tail_dyn));
}

/* This draw's state block in the terms of agx_hal200_draw_state_pack(),
 * except the viewport half (hk_g17p_draw_state_viewports()). fs and vs are
 * the programs the draw launches; fragment_program is fs's stage program.
 * False for state the HAL200 records cannot express. */
static bool
hk_g17p_draw_state(struct hk_cmd_buffer *cmd, const struct hk_shader *fs,
                   const struct hk_linked_shader *linked_fs,
                   const struct hk_shader *vs, uint64_t fragment_program,
                   struct agx_hal200_draw_state *state)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct hk_rendering_state *render = &gfx->render;

   if (dyn->ds.depth.bounds_test.enable ||
       (fs->b.info.has_preamble && !fs->b.info.agx3_preamble_staging_known))
      return false;

   /* Every field up to the viewports is assigned or zero; the viewport half
    * is assigned by hk_g17p_draw_state_viewports(). */
   memset(state, 0, offsetof(struct agx_hal200_draw_state, viewports));

   agx_unpack(NULL, &linked_fs->b.fragment_control, FRAGMENT_CONTROL, fc);
   fc.pass_type = gfx->effective_fragment_pass_type;

   /* The rasterizer clips x/y at about +-1.5 NDC, and only bit 26 clear
    * stitches the pieces back into whole quads. Native keeps bit 26 for
    * every punch-through (type 2) draw, so Metal splits those quads too.
    * Single-sample type 3 is the native state with bit 26 clear (Metal emits
    * it for discard with early fragment tests, without blending), so a
    * shader that needs full quads is promoted to it. A derivative shader
    * keeps bit 26 regardless (shader_tri_merge_disable), so it stays type 2
    * and keeps hidden-surface removal. */
   if (fc.pass_type == AGX_PASS_TYPE_PUNCH_THROUGH &&
       render->tilebuffer.nr_samples == 1 && fs->b.info.needs_full_quads &&
       !fs->b.info.needs_quad_derivatives) {
      fc.pass_type = AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH;
   }
   if (fc.pass_type != AGX_PASS_TYPE_OPAQUE &&
       fc.pass_type != AGX_PASS_TYPE_TRANSLUCENT &&
       fc.pass_type != AGX_PASS_TYPE_PUNCH_THROUGH &&
       fc.pass_type != AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH)
      return false;

   struct agx_fragment_control_packed fc_packed;
   agx_pack(&fc_packed, FRAGMENT_CONTROL, cfg) {
      cfg = fc;
   }

   state->fragment_program = fragment_program;
   state->varying_table = gfx->varyings;
   state->fragment_control = fc_packed.opaque[0];
   state->nr_bindings = linked_fs->b.cf.nr_bindings;
   state->fragment_reads_z = linked_fs->b.cf.reads_z;

   /* UNCHANGED permits early depth rejection. DEPTHF shaders must publish
    * their actual depth contract here, including the forced-ANY contract of
    * late side effects. This is independent of pass type and triangle
    * merging. */
   state->conservative_depth =
      agx_translate_depth_layout(fs->b.info.depth_layout);
   state->early_fragment_tests = fs->b.info.early_fragment_tests;
   state->fragment_writes_memory = fs->info.fs.writes_memory;
   state->fragment_ti_resources = fs->b.info.has_preamble;
   state->fragment_ti_spill_bytes = fs->b.info.preamble_scratch_size;
   state->fragment_ti_largest_ipr_bytes =
      fs->b.info.agx3_preamble_staging_halfs * 2u;

   /* Apple G17P shader metadata leaves bit26 clear for texture gradients,
    * storage writes, framebuffer fetch, sample-rate execution, and shadows.
    * Multisampled depth/depth-stencil variants set it.
    *
    * A shader that takes implicit quad derivatives still needs it on this
    * stack. Triangle merging shades a 2x2 quad straddling the shared edge
    * of two primitives once, with its lanes interpolated from two different
    * plane equations, so an implicit-LOD sample on that quad derives its
    * mip level across the seam.
    *
    * Measured on G17P: without this term all 30
    * dEQP-VK.texture.mipmap.{2d,3d,cubemap}.projected.* cases fail and
    * every invalid pixel lies exactly on the shared diagonal of the test's
    * two triangles (31/31 in the decoded error mask of
    * 2d.projected.nearest_linear_clamp); with it, all 30 pass and the 18
    * basic/affine siblings are unchanged. Those siblings pass either way
    * because both of their triangles carry the same affine texcoord map, so
    * the cross-seam derivative equals the correct one.
    *
    * AGX2 never had the defect: agx_compile.c derives disable_tri_merging
    * from needs_coarse_quad_helper_invocations, which nir_gather_info sets
    * for every implicit-derivative texture op; agx_linker.c ORs it across
    * the shader parts into the linked FRAGMENT_CONTROL bit 26; and
    * hk_flush_ppp_state() merges that word into the secondary control.
    * G17P never reaches it -- the draw path calls hk_flush_ppp_state() only
    * `if (!g17p_native_bind_tail_emitted)` -- so the whole control comes
    * from this record instead, and agx_ppp_hal200_fragment_controls_pack()
    * deliberately masks bit 26 out of the original and rebuilds it from the
    * three fields below. The helper-invocation term was dropped in that
    * re-derivation and nothing else carried it.
    *
    * Whether Apple's own driver disables merging here or keeps quads
    * coherent some other way is NOT established; only that this stack needs
    * the bit. Kept narrower than the linker's bit 26, which also fires on
    * memory writes and wide subgroup intrinsics -- neither needs quad
    * coherence, and Apple's metadata leaves bit 26 clear for both. */
   state->shader_tri_merge_disable =
      fs->b.info.needs_quad_derivatives ||
      (render->tilebuffer.nr_samples > 1 && fs->info.fs.epilog_key.write_z) ||
      /* The linker's own merge-disable bit. */
      (!agx_chip_tri_merge_across_side_effects(dev->dev.chip) &&
       fc.disable_tri_merging);

   /* Native forces bit26 for type 2, and for type 3 only in a multisampled
    * pass: Metal on the M4 Pro clears it for single-sample type 3 in every
    * state tried, and a 1x/4x pair differs in this bit alone. */
   state->coverage_tri_merge_disable =
      fc.pass_type == AGX_PASS_TYPE_PUNCH_THROUGH ||
      (fc.pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH &&
       render->tilebuffer.nr_samples > 1);

   /* This describes the program actually launched by the Index List.
    * Ordinary draws use the API vertex shader, while GS/XFB draws use the
    * geometry raster-copy variant. Taking the API VS unconditionally makes
    * the HAL200 output contract disagree with the live VertexProgramVariant
    * as soon as interstage optimization changes their UVS footprints. */
   const bool mesh_primitive_page =
      agx_chip_gen1_mesh(dev->dev.chip) && vs->info.stage == MESA_SHADER_MESH &&
      vs->info.uvs.mesh_primitive_page;
   state->vertex_output_select = vs->info.uvs.osel.opaque[0];
   state->vertex_output_size = vs->info.uvs.size;
   if (mesh_primitive_page) {
      state->mesh_primitive_words =
         DIV_ROUND_UP(vs->info.mesh.primitive_stride_B, 4);
      state->mesh_primitive_address = vs->info.mesh.primitive_stride_B != 0;
   }
   state->generate_primitive_id = gfx->generate_primitive_id;
   state->varying_counts_32 = gfx->linked_varyings.counts_32.opaque[0];
   state->varying_counts_16 = gfx->linked_varyings.counts_16.opaque[0];

   state->depth_test = render->depth_att.iview && dyn->ds.depth.test_enable;
   state->depth_write = dyn->ds.depth.write_enable;
   /* A shader with side effects under VK_COMPARE_OP_NEVER emulates the test
    * by exporting NaN depth (agx_nir_lower_frag_sidefx); the hardware test
    * must then pass everything, as FRAGMENT_FACE does, or the fragments
    * never run (rasterization.frag_side_effects.*.depth_never). */
   state->depth_compare = gfx->descriptors.root.draw.force_never_in_shader
                             ? VK_COMPARE_OP_ALWAYS
                             : dyn->ds.depth.compare_op;

   state->stencil_test = hk_stencil_test_enabled(cmd);
   const struct vk_stencil_test_face_state *api_faces[2] = {
      &dyn->ds.stencil.front, &dyn->ds.stencil.back,
   };
   struct agx_hal200_stencil_face *faces[2] = {
      &state->stencil_front, &state->stencil_back,
   };
   for (unsigned i = 0; i < 2; ++i) {
      *faces[i] = (struct agx_hal200_stencil_face){
         .enabled = state->stencil_test,
         .compare = api_faces[i]->op.compare,
         .fail = api_faces[i]->op.fail,
         .depth_fail = api_faces[i]->op.depth_fail,
         .pass = api_faces[i]->op.pass,
         .compare_mask = api_faces[i]->compare_mask,
         .write_mask = api_faces[i]->write_mask,
         .reference = api_faces[i]->reference,
      };
   }

   state->line_width = agx_pack_line_width(dyn->rs.line.width);
   state->polygon_mode = dyn->rs.polygon_mode;
   state->object_type = gfx->object_type;
   state->cull_mode = dyn->rs.cull_mode;
   /* Software tessellation emits its own winding; fold the domain's
    * orientation into the front face as the common CULL packet does
    * (shader_object.misc.state.*.vert_tess_frag.cull.*). */
   state->front_face_ccw = hk_g17p_front_face_ccw(cmd);
   state->provoking = gfx->provoking;
   state->depth_clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);
   state->rasterizer_discard = hk_rast_discard(cmd);
   state->bresenham_lines =
      gfx->object_type == AGX_OBJECT_TYPE_LINE &&
      dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;

   state->occlusion_mode = gfx->occlusion.mode;
   state->occlusion_index = gfx->occlusion.index;
   state->viewport_count = MAX2(dyn->vp.viewport_count, 1);
   return true;
}

/* The viewport half of hk_g17p_draw_state(): scissor_enable, the depth
 * bias and the viewports. */
static void
hk_g17p_draw_state_viewports(struct hk_cmd_buffer *cmd,
                             struct agx_hal200_draw_state *state)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct hk_rendering_state *render = &gfx->render;

   const VkViewport *vp = &dyn->vp.viewports[0];
   const struct hk_image_view *color = render->color_att_count == 1
                                         ? render->color_att[0].iview : NULL;
   const VkRect2D api_scissor = dyn->vp.scissor_count
                                  ? dyn->vp.scissors[0] : (VkRect2D){0};
   const struct hk_g17p_full_frame_scissor full_frame = {
      .width = render->cr.width,
      .height = render->cr.height,
      .area_x = render->area.offset.x,
      .area_y = render->area.offset.y,
      .area_width = render->area.extent.width,
      .area_height = render->area.extent.height,
      .scissor_x = api_scissor.offset.x,
      .scissor_y = api_scissor.offset.y,
      .scissor_width = api_scissor.extent.width,
      .scissor_height = api_scissor.extent.height,
      .viewport_x = vp->x,
      .viewport_y = vp->y,
      .viewport_width = vp->width,
      .viewport_height = vp->height,
      .min_depth = vp->minDepth,
      .max_depth = vp->maxDepth,
      .viewport_count = dyn->vp.viewport_count,
      .scissor_count = dyn->vp.scissor_count,
      .single_color_layer_sample =
         color && !render->depth_att.iview && !render->stencil_att.iview &&
         render->layer_count == 1 && !render->view_mask &&
         render->tilebuffer.nr_samples == 1 &&
         u_minify(color->vk.image->extent.width, color->vk.base_mip_level) ==
            render->cr.width &&
         u_minify(color->vk.image->extent.height, color->vk.base_mip_level) ==
            render->cr.height,
      .default_depth =
         state->depth_clip && !dyn->rs.depth_clamp_enable &&
         !dyn->vp.depth_clip_negative_one_to_one &&
         !dyn->rs.depth_bias.enable && !state->rasterizer_discard,
   };
   state->scissor_enable = dyn->vp.viewport_count > 0 &&
                           !hk_g17p_full_frame_scissor_can_elide(&full_frame);

   state->depth_bias_enable = dyn->rs.depth_bias.enable &&
                              gfx->object_type == AGX_OBJECT_TYPE_TRIANGLE;
   if (state->depth_bias_enable) {
      const bool force_unorm =
         dyn->rs.depth_bias.representation ==
         VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
      state->depth_bias_raw =
         fui(dyn->rs.depth_bias.constant_factor /
             hk_depth_bias_factor(render->depth_att.vk_format,
                                  dyn->rs.depth_bias.exact, force_unorm));
      state->slope_scale_raw = fui(dyn->rs.depth_bias.slope_factor);
      state->depth_bias_clamp_raw = fui(dyn->rs.depth_bias.clamp);
   }

   for (unsigned i = 0; i < state->viewport_count; ++i) {
      const VkViewport *v = &dyn->vp.viewports[i];
      unsigned minx = MIN2(v->x, v->x + v->width);
      unsigned miny = MIN2(v->y, v->y + v->height);
      unsigned maxx = MAX2(v->x, v->x + v->width);
      unsigned maxy = MAX2(v->y, v->y + v->height);
      minx = MIN2(minx, render->cr.width);
      miny = MIN2(miny, render->cr.height);
      maxx = MIN2(maxx, render->cr.width);
      maxy = MIN2(maxy, render->cr.height);
      if (i < dyn->vp.scissor_count) {
         const VkRect2D *s = &dyn->vp.scissors[i];
         minx = MAX2(minx, s->offset.x);
         miny = MAX2(miny, s->offset.y);
         maxx = MIN2(maxx, s->offset.x + s->extent.width);
         maxy = MIN2(maxy, s->offset.y + s->extent.height);
      }

      float min_z, max_z;
      hk_depth_clamp_bounds(dyn, v, &min_z, &max_z);
      state->viewports[i] = (struct agx_hal200_viewport){
         .min_x = minx,
         .min_y = miny,
         .max_x = maxx,
         .max_y = maxy,
         .min_z_raw = fui(min_z),
         .max_z_raw = fui(max_z),
         .transform = {
            .translate_x = fui(v->x + 0.5f * v->width),
            .scale_x = fui(v->width * 0.5f),
            .translate_y = fui(v->y + 0.5f * v->height),
            .scale_y = fui(v->height * 0.5f),
            .translate_z = fui(v->minDepth),
            .scale_z = fui(v->maxDepth - v->minDepth),
         },
      };
   }
}

static bool
hk_g17p_build_native_bind_tail(struct hk_cmd_buffer *cmd,
                               struct hk_g17p_prepared_bind_tail *prepared)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct hk_rendering_state *render = &gfx->render;
   const unsigned viewport_count = MAX2(dyn->vp.viewport_count, 1);

   /* The record is command-buffer-owned and every field consumed by a valid
    * snapshot is overwritten below.  Invalidating it is sufficient on entry;
    * clearing the complete viewport arrays here made every rebuild pay for
    * unused viewport slots as well. */
   if (prepared) {
      prepared->valid = false;
      prepared->fs_record_in_tail_valid = false;
   }

   if (!agx_chip_native_agx3(dev->dev.chip) || !prepared)
      return hk_g17p_bind_tail_refused(__LINE__);
   if (!hk_g17p_viewport_state_supported(dyn->vp.viewport_count,
                                         dyn->vp.scissor_count))
      return hk_g17p_bind_tail_refused(__LINE__);

   struct hk_shader *fs = hk_bound_fs(cmd);
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   if (!fs || !linked_fs)
      return hk_g17p_bind_tail_refused(__LINE__);
   /* The launch follows the linked program's own layout, if it has one. */
   if (linked_fs->g17p_layout)
      fs = linked_fs->g17p_layout;

   fs = hk_linked_shader_source(fs, linked_fs);

   const uint64_t fragment_program = hk_upload_usc_words(cmd, fs, linked_fs);
   if (!fragment_program)
      return hk_g17p_bind_tail_refused(__LINE__);
   if ((fragment_program & UINT64_C(0x3f)) != 0 ||
       fragment_program >= (UINT64_C(1) << 48))
      return hk_g17p_bind_tail_refused(__LINE__);

   /* Every input below except the fragment stage program (and optionally
    * cull/front-face mode) is identical to the last successful build: copy the
    * last state block and repack only the fragment record (and CULL record if
    * cull/winding changed). */
   if (gfx->g17p_bind_tail_memo.valid &&
       gfx->g17p_bind_tail_memo.fs == fs &&
       gfx->g17p_bind_tail_memo.hw_vs == hk_bound_hw_vs(gfx) &&
       hk_g17p_bind_tail_state_matches_impl(cmd, prepared, true)) {
      struct agx_ppp_hal200_fragment_fields memo_fs_fields =
         gfx->g17p_bind_tail_memo.fs_fields;
      memo_fs_fields.stage_program = fragment_program;
      struct agx_ppp_hal200_graphics_core memo_fs_record;
      if (!agx_ppp_hal200_fragment_core_pack(dev->dev.chip, &memo_fs_fields,
                                             &memo_fs_record))
         return hk_g17p_bind_tail_refused(__LINE__);

      uint32_t memo_cull_word = gfx->g17p_bind_tail_memo.cull_word;
      if (!agx_ppp_hal200_cull_mode_pack(
             dev->dev.chip, dyn->rs.cull_mode, hk_g17p_front_face_ccw(cmd),
             memo_cull_word, &memo_cull_word))
         return hk_g17p_bind_tail_refused(__LINE__);

      struct agx_ppp_hal200_graphics_core memo_cull_record;
      const bool cull_differs =
         memo_cull_word != gfx->g17p_bind_tail_memo.cull_word;
      if (cull_differs) {
         const struct agx_ppp_hal200_graphics_fields memo_cull_fields = {
            .words = {memo_cull_word},
         };
         if (!agx_ppp_hal200_graphics_core_pack(
                dev->dev.chip, AGX_PPP_HAL200_GRAPHICS_CULL, &memo_cull_fields,
                &memo_cull_record))
            return hk_g17p_bind_tail_refused(__LINE__);
      }

      /* The tail's record pointers all name that block: move them to the
       * copy. */
      const uint32_t memo_state_size = gfx->g17p_bind_tail_memo.state_size;
      struct agx_ptr memo_state =
         hk_pool_vdm_alloc(cmd, memo_state_size, 64);
      if (!memo_state.cpu ||
          !agx_g17p_draw_state_range_valid(memo_state.gpu, memo_state_size))
         return hk_g17p_bind_tail_refused(__LINE__);

      memcpy(memo_state.cpu, gfx->g17p_bind_tail_memo.state_cpu,
             memo_state_size);
      memcpy(memo_state.cpu, memo_fs_record.bytes, memo_fs_record.length);
      if (cull_differs)
         memcpy((uint8_t *)memo_state.cpu + AGX_HAL200_CULL_OFFSET,
                memo_cull_record.bytes, memo_cull_record.length);

      const uint32_t delta =
         (uint32_t)memo_state.gpu - gfx->g17p_bind_tail_memo.state_compact;
      for (unsigned i = 0; i < AGX_VDM_HAL200_BIND_COUNT; ++i) {
         uint8_t *offset = &prepared->tail.bytes[4 + 8 * i];
         uint32_t value;
         memcpy(&value, offset, sizeof(value));
         value += delta;
         memcpy(offset, &value, sizeof(value));
      }
      gfx->g17p_bind_tail_memo.fs_fields.stage_program = fragment_program;
      gfx->g17p_bind_tail_memo.cull_word = memo_cull_word;
      gfx->g17p_bind_tail_memo.state_cpu = memo_state.cpu;
      gfx->g17p_bind_tail_memo.state_compact = (uint32_t)memo_state.gpu;

      prepared->dynamic_generation = dyn->generation;
      gfx->g17p_bind_tail_dyn.cull_mode = dyn->rs.cull_mode;
      gfx->g17p_bind_tail_dyn.front_face = dyn->rs.front_face;
      prepared->cull_word = memo_cull_word;
      prepared->descriptor_generation =
         hk_root_dirty(&gfx->descriptors)
            ? gfx->descriptors.uploaded_root_generation
            : gfx->descriptors.generation;
      prepared->non_push_descriptor_generation =
         gfx->descriptors.non_push_generation;
      prepared->non_dynbuf_descriptor_generation =
         gfx->descriptors.non_dynbuf_generation;
      prepared->vertex_buffer_generation = gfx->root_vertex_buffer_generation;
      prepared->root = gfx->root;
      prepared->fragment_shader = fs;
      prepared->fragment_program = fragment_program;
      prepared->fragment_dma_set_index = hk_g17p_dma_set_index(fs);
      prepared->fragment_dma_set_base =
         hk_g17p_dma_set_base_from_index(cmd, prepared->fragment_dma_set_index);
      prepared->valid = true;
      prepared->fs_record_in_tail_valid = true;
      return true;
   }
   /* The memo describes prepared, which the build below overwrites. */
   gfx->g17p_bind_tail_memo.valid = false;

   if (!hk_g17p_smooth_varyings_supported(cmd, linked_fs)) {
      mesa_loge_once(
         "G17P varying layout refused: bindings=%u cf=%u reads_z=%u "
         "table=%" PRIx64 " topology=%u provoking=%u",
         linked_fs->b.cf.nr_bindings, linked_fs->b.cf.nr_cf,
         linked_fs->b.cf.reads_z, gfx->varyings, gfx->topology,
         gfx->provoking);
      return hk_g17p_bind_tail_refused(__LINE__);
   }
   if ((linked_fs->b.cf.nr_bindings != 0) != (gfx->varyings != 0))
      return hk_g17p_bind_tail_refused(__LINE__);

   const struct hk_shader *vs = hk_bound_hw_vs(gfx);
   if (!vs)
      return hk_g17p_bind_tail_refused(__LINE__);

   /* When only material state (shaders, depth/stencil, blend, occlusion,
    * cull) changed and every viewport/scissor/depth-bias/render-area input
    * still matches the previous build, reuse its packed viewport payload,
    * raster fragment-control base, and inline scissor/depth-bias records. */
   const bool reuse_viewport =
      gfx->g17p_bind_tail_memo.viewport_valid &&
      gfx->g17p_bind_tail_memo.state_cpu &&
      gfx->g17p_bind_tail_memo.viewport_length &&
      hk_g17p_bind_tail_viewport_matches(cmd, prepared);

   struct agx_hal200_draw_state draw_state;
   struct agx_hal200_draw_state_packed packed;
   struct agx_ppp_hal200_fragment_fields fs_fields;
   if (!hk_g17p_draw_state(cmd, fs, linked_fs, vs, fragment_program,
                           &draw_state))
      return hk_g17p_bind_tail_refused(__LINE__);

   const uint8_t *viewport_bytes;
   size_t viewport_length;
   if (reuse_viewport) {
      packed.raster_control = gfx->g17p_bind_tail_memo.raster_fragment_control;
      viewport_bytes =
         gfx->g17p_bind_tail_memo.state_cpu + AGX_G17P_BIND_GROUP_BYTES;
      viewport_length = gfx->g17p_bind_tail_memo.viewport_length;
   } else {
      hk_g17p_draw_state_viewports(cmd, &draw_state);
      if (!agx_hal200_draw_state_pack_viewports(dev->dev.chip, &draw_state,
                                                &packed))
         return hk_g17p_bind_tail_refused(__LINE__);
      viewport_bytes = packed.viewport.bytes;
      viewport_length = packed.viewport.length;
   }
   if (!agx_hal200_draw_state_pack_bind_group(dev->dev.chip, &draw_state,
                                              &packed) ||
       !agx_hal200_draw_state_fragment_fields(dev->dev.chip, &draw_state,
                                              &fs_fields))
      return hk_g17p_bind_tail_refused(__LINE__);

   if (!reuse_viewport) {
      gfx->g17p_bind_tail_memo.viewport_valid = false;
      static_assert(sizeof(prepared->scissors) == sizeof(packed.scissors), "");
      static_assert(sizeof(prepared->depth_bias) == sizeof(packed.depth_bias),
                    "");
      memcpy(prepared->scissors, packed.scissors,
             viewport_count * sizeof(packed.scissors[0]));
      memcpy(prepared->depth_bias, packed.depth_bias,
             viewport_count * sizeof(packed.depth_bias[0]));
   }

   /* A VDM fetch happens after recording. Never point earlier draws at a
    * device-global record that another draw/CB can overwrite. This upload
    * and its architectural low alias live until command-buffer reset. */
   const size_t state_size = agx_g17p_bind_state_size(viewport_length);
   struct agx_ptr state = hk_pool_vdm_alloc(cmd, state_size, 64);
   struct hk_g17p_bind_state_upload uploaded;
   if (!state_size || !state.cpu ||
       !hk_g17p_upload_bind_state(state.cpu, state_size, state.gpu,
                                  packed.bind_group, viewport_bytes,
                                  viewport_length, packed.varying_counts_32,
                                  packed.varying_counts_16, &uploaded))
      return hk_g17p_bind_tail_refused(__LINE__);

   prepared->tail = uploaded.tail;
   gfx->g17p_bind_tail_memo.state_cpu = state.cpu;
   gfx->g17p_bind_tail_memo.state_compact = (uint32_t)state.gpu;
   gfx->g17p_bind_tail_memo.state_size = state_size;
   hk_g17p_bind_tail_dyn_capture(dyn, &gfx->g17p_bind_tail_dyn);
   cmd->g17p_gfx_caches_used = true;
   prepared->dynamic_generation = dyn->generation;
   prepared->descriptor_generation =
      hk_root_dirty(&gfx->descriptors)
         ? gfx->descriptors.uploaded_root_generation
         : gfx->descriptors.generation;
   prepared->non_push_descriptor_generation =
      gfx->descriptors.non_push_generation;
   prepared->non_dynbuf_descriptor_generation =
      gfx->descriptors.non_dynbuf_generation;
   prepared->vertex_buffer_generation = gfx->root_vertex_buffer_generation;
   prepared->root = gfx->root;
   prepared->fragment_shader = fs;
   prepared->fragment_program = fragment_program;
   prepared->fragment_dma_set_index = hk_g17p_dma_set_index(fs);
   prepared->fragment_dma_set_base =
      hk_g17p_dma_set_base_from_index(cmd, prepared->fragment_dma_set_index);
   prepared->cull_word = packed.cull;
   prepared->render_color0 = render->color_att_count == 1
      ? render->color_att[0].iview : NULL;
   prepared->render_depth = render->depth_att.iview;
   prepared->render_stencil = render->stencil_att.iview;
   prepared->render_area = render->area;
   prepared->render_depth_format = render->depth_att.vk_format;
   prepared->render_stencil_format = render->stencil_att.vk_format;
   prepared->render_width = render->cr.width;
   prepared->render_height = render->cr.height;
   prepared->render_layer_count = render->layer_count;
   prepared->render_view_mask = render->view_mask;
   prepared->render_color_count = render->color_att_count;
   prepared->render_samples = render->tilebuffer.nr_samples;
   memcpy(prepared->shaders, gfx->shaders, sizeof(prepared->shaders));
   prepared->linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   prepared->linked_fs = linked_fs;
   prepared->varyings = gfx->varyings;
   prepared->varying_counts_32 = gfx->linked_varyings.counts_32.opaque[0];
   prepared->varying_counts_16 = gfx->linked_varyings.counts_16.opaque[0];
   prepared->occlusion_index = gfx->occlusion.index;
   prepared->topology = gfx->topology;
   prepared->object_type = gfx->object_type;
   prepared->provoking = gfx->provoking;
   prepared->occlusion_mode = gfx->occlusion.mode;
   prepared->viewport_count = viewport_count;
   prepared->effective_fragment_pass_type = gfx->effective_fragment_pass_type;
   prepared->generate_primitive_id = gfx->generate_primitive_id;
   prepared->force_never_in_shader =
      gfx->descriptors.root.draw.force_never_in_shader;
   prepared->rasterizer_discard = draw_state.rasterizer_discard;
   prepared->in_meta = cmd->in_meta;
   prepared->valid = true;
   prepared->fs_record_in_tail_valid = true;

   gfx->g17p_bind_tail_memo.fs_fields = fs_fields;
   gfx->g17p_bind_tail_memo.cull_word = packed.cull;
   gfx->g17p_bind_tail_memo.raster_fragment_control = packed.raster_control;
   gfx->g17p_bind_tail_memo.viewport_length = viewport_length;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = vs;
   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;

   return true;
}

/* Every builder input except the root / descriptor / vertex-buffer identity
 * (which reach the tail only through the fragment stage program), and
 * optionally cull_mode / front_face when ignore_cull is true. */
static bool
hk_g17p_bind_tail_state_matches_impl(
   const struct hk_cmd_buffer *cmd,
   const struct hk_g17p_prepared_bind_tail *prepared, bool ignore_cull)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct hk_rendering_state *render = &gfx->render;

   return hk_g17p_bind_tail_dyn_matches_impl(dyn, prepared->dynamic_generation,
                                             &gfx->g17p_bind_tail_dyn,
                                             ignore_cull) &&
          prepared->render_color0 ==
             (render->color_att_count == 1
                 ? render->color_att[0].iview : NULL) &&
          prepared->render_depth == render->depth_att.iview &&
          prepared->render_stencil == render->stencil_att.iview &&
          memcmp(&prepared->render_area, &render->area,
                 sizeof(prepared->render_area)) == 0 &&
          prepared->render_depth_format == render->depth_att.vk_format &&
          prepared->render_stencil_format == render->stencil_att.vk_format &&
          prepared->render_width == render->cr.width &&
          prepared->render_height == render->cr.height &&
          prepared->render_layer_count == render->layer_count &&
          prepared->render_view_mask == render->view_mask &&
          prepared->render_color_count == render->color_att_count &&
          prepared->render_samples == render->tilebuffer.nr_samples &&
          memcmp(prepared->shaders, gfx->shaders,
                 sizeof(prepared->shaders)) == 0 &&
          prepared->linked_vs == gfx->linked[MESA_SHADER_VERTEX] &&
          prepared->linked_fs == gfx->linked[MESA_SHADER_FRAGMENT] &&
          prepared->varyings == gfx->varyings &&
          prepared->varying_counts_32 ==
             gfx->linked_varyings.counts_32.opaque[0] &&
          prepared->varying_counts_16 ==
             gfx->linked_varyings.counts_16.opaque[0] &&
          prepared->occlusion_index == gfx->occlusion.index &&
          prepared->topology == gfx->topology &&
          prepared->object_type == gfx->object_type &&
          prepared->provoking == gfx->provoking &&
          prepared->occlusion_mode == gfx->occlusion.mode &&
          prepared->viewport_count == MAX2(dyn->vp.viewport_count, 1) &&
          prepared->effective_fragment_pass_type ==
             gfx->effective_fragment_pass_type &&
          prepared->generate_primitive_id == gfx->generate_primitive_id &&
          prepared->force_never_in_shader ==
             gfx->descriptors.root.draw.force_never_in_shader &&
          prepared->in_meta == cmd->in_meta;
}

static bool
hk_g17p_prepared_bind_tail_matches_impl(
   const struct hk_cmd_buffer *cmd,
   const struct hk_g17p_prepared_bind_tail *prepared, bool strict_root)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (!prepared->valid)
      return false;

#if defined(MESA_DEBUG) && MESA_DEBUG
   assert(prepared->fragment_dma_set_index ==
          hk_g17p_dma_set_index(prepared->fragment_shader));
#endif

   /* The tail launches a fragment program whose UNIFORM_DMA span, when it is
    * set-sourced, names the set address the root held when the program was
    * built (hk_g17p_dma_set_base()). Flushing a changed push descriptor set
    * updates that address and advances descriptor generation; checking
    * fragment_dma_set_base directly also guards against any cached-root or
    * descriptor-buffer set-base mismatch. */
   const bool desc_gen_match =
      strict_root
         ? prepared->descriptor_generation == gfx->descriptors.generation
         : (prepared->non_dynbuf_descriptor_generation ==
               gfx->descriptors.non_dynbuf_generation &&
            hk_root_reads_ignore_dirty(
               prepared->fragment_shader->info.agx3_root_reads,
               prepared->fragment_shader->info.agx3_dynbuf_reads,
               prepared->fragment_shader->info.agx3_push_read_dwords,
               &gfx->descriptors));
   const bool vb_gen_match =
      prepared->vertex_buffer_generation == gfx->vertex_buffer_generation ||
      (!strict_root &&
       !(prepared->fragment_shader->info.agx3_root_reads &
         (HK_ROOT_READS_ADDRESS | HK_ROOT_READS_VERTEX_INPUT)));
   return desc_gen_match && vb_gen_match &&
          prepared->root == gfx->root &&
          prepared->fragment_dma_set_base ==
             hk_g17p_dma_set_base_from_index(cmd,
                                             prepared->fragment_dma_set_index) &&
          hk_g17p_bind_tail_state_matches_impl(cmd, prepared, false);
}

static bool
hk_g17p_prepared_bind_tail_matches(
   const struct hk_cmd_buffer *cmd,
   const struct hk_g17p_prepared_bind_tail *prepared)
{
   return hk_g17p_prepared_bind_tail_matches_impl(cmd, prepared, true);
}

static bool
hk_g17p_publish_native_bind_tail(
   struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint8_t **out,
   const struct hk_g17p_prepared_bind_tail *prepared)
{
   if (!prepared->valid || !prepared->fs_record_in_tail_valid || !out || !*out)
      return false;

   const unsigned scissor_bytes =
      prepared->viewport_count * AGX_SCISSOR_LENGTH;
   const unsigned depth_bias_bytes =
      prepared->viewport_count * AGX_DEPTH_BIAS_LENGTH;
   if (!util_dynarray_ensure_cap(&cs->scissor,
                                 cs->scissor.size + scissor_bytes) ||
       !util_dynarray_ensure_cap(&cs->depth_bias,
                                 cs->depth_bias.size + depth_bias_bytes)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }

   /* The draw-state selector names the LAST viewport_count
    * scissor and depth-bias records of this stream. When those already equal
    * this tail's records (a draw that republishes only because its vertex
    * shader reads per-draw base parameters), selecting them again is
    * identical; appending would grow the arrays by one set per draw until
    * the 16-bit selector index overflowed (>65k such draws in one stream made
    * agx_g17p_upload_draw_indices() refuse the draw and the command buffer
    * fail with VK_ERROR_FEATURE_NOT_PRESENT). */
   const bool same_tail =
      cs->scissor.size >= scissor_bytes &&
      cs->depth_bias.size >= depth_bias_bytes &&
      !memcmp((const uint8_t *)cs->scissor.data + cs->scissor.size -
                 scissor_bytes,
              prepared->scissors, scissor_bytes) &&
      !memcmp((const uint8_t *)cs->depth_bias.data + cs->depth_bias.size -
                 depth_bias_bytes,
              prepared->depth_bias, depth_bias_bytes);
   if (!same_tail) {
      uint8_t *scissors = util_dynarray_grow_bytes(
         &cs->scissor, prepared->viewport_count, AGX_SCISSOR_LENGTH);
      uint8_t *depth_bias = util_dynarray_grow_bytes(
         &cs->depth_bias, prepared->viewport_count, AGX_DEPTH_BIAS_LENGTH);
      assert(scissors && depth_bias);

      memcpy(scissors, prepared->scissors, scissor_bytes);
      memcpy(depth_bias, prepared->depth_bias, depth_bias_bytes);
   }
   memcpy(*out, prepared->tail.bytes, prepared->tail.length);
   *out += prepared->tail.length;

   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (agx_chip_native_agx3(hk_cmd_buffer_device(cmd)->dev.chip) &&
       gfx->g17p_bind_tail_memo.valid) {
      cs->g17p_bind_tail.fs_program = prepared->fragment_program;
      cs->g17p_bind_tail.state_compact = gfx->g17p_bind_tail_memo.state_compact;
      cs->g17p_bind_tail.cull_word = prepared->cull_word;
      cs->g17p_bind_tail.scissor_size = cs->scissor.size;
      cs->g17p_bind_tail.depth_bias_size = cs->depth_bias.size;
      cs->g17p_bind_tail.viewport_count = prepared->viewport_count;
      cs->g17p_bind_tail.valid = true;
   } else {
      cs->g17p_bind_tail.valid = false;
   }
   return true;
}

static __attribute__((hot)) bool
hk_g17p_emit_fs_ppp_update(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           uint8_t **out, uint64_t fragment_program)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   struct agx_ppp_hal200_fragment_fields fs_fields =
      gfx->g17p_bind_tail_memo.fs_fields;
   fs_fields.stage_program = fragment_program;
   struct agx_ppp_hal200_graphics_core fs_record;
   if (!agx_ppp_hal200_fragment_core_pack(dev->dev.chip, &fs_fields,
                                          &fs_record))
      return false;

   uint64_t record_gpu = 0;
   if (!hk_ppp_record_cache_lookup(cmd, fs_record.bytes, fs_record.length,
                                   &record_gpu)) {
      /* Match the 64-byte alignment of the bind tail's state block. */
      struct agx_ptr state = hk_pool_vdm_alloc(cmd, fs_record.length, 64);
      if (!state.cpu ||
          !agx_g17p_draw_state_range_valid(state.gpu, fs_record.length))
         return false;

      memcpy(state.cpu, fs_record.bytes, fs_record.length);
      record_gpu = state.gpu;
      hk_ppp_record_cache_insert(cmd, fs_record.bytes, fs_record.length,
                                 record_gpu);
   }

   struct agx_vdm_ppp_state_core ppp;
   if (!agx_vdm_ppp_state_core_pack(dev->dev.chip, (uint32_t)record_gpu,
                                    fs_record.length / 4, &ppp))
      return false;

   memcpy(*out, ppp.bytes, ppp.length);
   *out += ppp.length;

   cs->g17p_bind_tail.fs_program = fragment_program;
   if (unlikely(dev->frame_anatomy))
      cs->anatomy_ppp++;
   return true;
}

static __attribute__((hot)) bool
hk_g17p_emit_cull_ppp_update(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             uint8_t **out, uint32_t cull_word)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct agx_ppp_hal200_graphics_fields cull_fields = {
      .words = {cull_word},
   };
   struct agx_ppp_hal200_graphics_core cull_record;
   if (!agx_ppp_hal200_graphics_core_pack(
          dev->dev.chip, AGX_PPP_HAL200_GRAPHICS_CULL, &cull_fields,
          &cull_record))
      return false;

   uint64_t record_gpu = 0;
   if (!hk_ppp_record_cache_lookup(cmd, cull_record.bytes, cull_record.length,
                                   &record_gpu)) {
      /* Match the 64-byte alignment of the bind tail's state block. */
      struct agx_ptr state = hk_pool_vdm_alloc(cmd, cull_record.length, 64);
      if (!state.cpu ||
          !agx_g17p_draw_state_range_valid(state.gpu, cull_record.length))
         return false;

      memcpy(state.cpu, cull_record.bytes, cull_record.length);
      record_gpu = state.gpu;
      hk_ppp_record_cache_insert(cmd, cull_record.bytes, cull_record.length,
                                 record_gpu);
   }

   struct agx_vdm_ppp_state_core ppp;
   if (!agx_vdm_ppp_state_core_pack(dev->dev.chip, (uint32_t)record_gpu,
                                    cull_record.length / 4, &ppp))
      return false;

   memcpy(*out, ppp.bytes, ppp.length);
   *out += ppp.length;

   cs->g17p_bind_tail.cull_word = cull_word;
   if (unlikely(dev->frame_anatomy))
      cs->anatomy_ppp++;
   return true;
}

/* known_match: the caller evaluated hk_g17p_prepared_bind_tail_matches()
 * for this draw and nothing it reads has changed since.
 * allow_incremental: when the stream already latched an identical bind tail
 * for every non-FS/non-CULL PPP record, elide the tail (0 bytes) if both the
 * fragment program and CULL word are unchanged, or emit standalone 8-byte
 * PPP_STATE_UPDATE records for the 28-byte fragment record and/or 8-byte
 * CULL record. */
static __attribute__((hot)) bool
hk_g17p_emit_native_bind_tail(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              uint8_t **out, bool known_match,
                              bool allow_incremental, bool *tail_emitted)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_g17p_prepared_bind_tail *prepared = &gfx->g17p_bind_tail;

   *tail_emitted = false;

   if (allow_incremental && cs->g17p_bind_tail.valid &&
       gfx->g17p_bind_tail_memo.valid &&
       cs->g17p_bind_tail.state_compact ==
          gfx->g17p_bind_tail_memo.state_compact &&
       cs->scissor.size == cs->g17p_bind_tail.scissor_size &&
       cs->depth_bias.size == cs->g17p_bind_tail.depth_bias_size &&
       cs->g17p_bind_tail.viewport_count ==
          MAX2(cmd->vk.dynamic_graphics_state.vp.viewport_count, 1)) {
      /* Fast path: when prepared still matches every root, descriptor, VB,
       * dynamic, and render-state input, the fragment program and CULL state
       * are unchanged without re-uploading the FS USC program. */
      if (likely(((known_match && prepared->valid) ||
                  hk_g17p_prepared_bind_tail_matches(cmd, prepared)) &&
                 prepared->fragment_program == cs->g17p_bind_tail.fs_program &&
                 prepared->cull_word == cs->g17p_bind_tail.cull_word)) {
         if (unlikely(prepared->dynamic_generation !=
                      cmd->vk.dynamic_graphics_state.generation))
            prepared->dynamic_generation =
               cmd->vk.dynamic_graphics_state.generation;
         return true;
      }

      struct hk_shader *fs = hk_bound_fs(cmd);
      struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
      if (fs && linked_fs) {
         if (linked_fs->g17p_layout)
            fs = linked_fs->g17p_layout;
         fs = hk_linked_shader_source(fs, linked_fs);

         if (gfx->g17p_bind_tail_memo.fs == fs &&
             gfx->g17p_bind_tail_memo.hw_vs == hk_bound_hw_vs(gfx) &&
             hk_g17p_bind_tail_state_matches_impl(cmd, prepared, true)) {
            const struct vk_dynamic_graphics_state *dyn =
               &cmd->vk.dynamic_graphics_state;
            const bool dyn_gen_match =
               prepared->dynamic_generation == dyn->generation;
            uint32_t new_cull_word = cs->g17p_bind_tail.cull_word;
            bool cull_dyn_changed = false;
            if (unlikely(!dyn_gen_match)) {
               cull_dyn_changed =
                  gfx->g17p_bind_tail_dyn.cull_mode != dyn->rs.cull_mode ||
                  gfx->g17p_bind_tail_dyn.front_face != dyn->rs.front_face;
            }
            const bool cull_changed =
               cull_dyn_changed ||
               prepared->cull_word != cs->g17p_bind_tail.cull_word;
            if (unlikely(cull_changed)) {
               if (!agx_ppp_hal200_cull_mode_pack(
                      hk_cmd_buffer_device(cmd)->dev.chip, dyn->rs.cull_mode,
                      hk_g17p_front_face_ccw(cmd),
                      gfx->g17p_bind_tail_memo.cull_word, &new_cull_word))
                  return hk_g17p_bind_tail_refused(__LINE__);
            }

            /* Unlike hk_g17p_prepared_bind_tail_matches() (which checks
             * fragment_dma_set_base directly), when root/descriptor/VB state
             * moved we rely on hk_upload_usc_words() returning a fresh program
             * address whenever the fragment's uniform-DMA / push-descriptor
             * set base moved. When root/descriptor/VB/dma_set_base all still
             * match prepared (or only push constants changed for a fragment
             * shader that does not read push constants), reuse
             * prepared->fragment_program directly. */
            const int8_t dma_set_index =
               (prepared->valid && prepared->fragment_shader == fs)
                  ? prepared->fragment_dma_set_index
                  : hk_g17p_dma_set_index(fs);
            const uint64_t dma_set_base =
               hk_g17p_dma_set_base_from_index(cmd, dma_set_index);
            const bool bypass_dirty =
               hk_root_bypass_dirty(&gfx->descriptors) &&
               hk_root_reads_ignore_dirty(fs->info.agx3_root_reads,
                                          fs->info.agx3_dynbuf_reads,
                                          fs->info.agx3_push_read_dwords,
                                          &gfx->descriptors);
            const bool desc_gen_ok =
               prepared->descriptor_generation ==
                  gfx->descriptors.generation ||
               (bypass_dirty &&
                prepared->non_dynbuf_descriptor_generation ==
                   gfx->descriptors.non_dynbuf_generation);
            const bool vb_gen_ok =
               prepared->vertex_buffer_generation ==
                  gfx->vertex_buffer_generation ||
               (bypass_dirty &&
                !(fs->info.agx3_root_reads &
                  (HK_ROOT_READS_ADDRESS | HK_ROOT_READS_VERTEX_INPUT)));
            uint64_t fragment_program;
            if (prepared->valid && desc_gen_ok && vb_gen_ok &&
                prepared->root == gfx->root &&
                prepared->fragment_shader == fs &&
                prepared->fragment_dma_set_base == dma_set_base) {
               fragment_program = prepared->fragment_program;
            } else {
               fragment_program = hk_upload_usc_words(cmd, fs, linked_fs);
               if (!fragment_program ||
                   (fragment_program & UINT64_C(0x3f)) != 0 ||
                   fragment_program >= (UINT64_C(1) << 48))
                  return hk_g17p_bind_tail_refused(__LINE__);
            }

            const bool fs_changed =
               fragment_program != cs->g17p_bind_tail.fs_program;
            const bool cull_emit =
               new_cull_word != cs->g17p_bind_tail.cull_word;
            const uint64_t new_desc_gen =
               hk_root_dirty(&gfx->descriptors)
                  ? gfx->descriptors.uploaded_root_generation
                  : gfx->descriptors.generation;

            if (likely(!fs_changed && !cull_emit &&
                       prepared->fragment_program == fragment_program &&
                       prepared->cull_word == new_cull_word)) {
               /* No-op incremental path: neither FS nor CULL changed and
                * prepared already records (fragment_program, new_cull_word),
                * so prepared->fs_record_in_tail_valid is already exact. Keep
                * this path on hot prepared fields without touching cold
                * g17p_bind_tail_dyn or g17p_bind_tail_memo fields. */
               if (unlikely(!dyn_gen_match)) {
                  if (cull_dyn_changed) {
                     gfx->g17p_bind_tail_dyn.cull_mode = dyn->rs.cull_mode;
                     gfx->g17p_bind_tail_dyn.front_face = dyn->rs.front_face;
                  }
                  prepared->dynamic_generation = dyn->generation;
               }
               prepared->descriptor_generation = new_desc_gen;
               prepared->non_push_descriptor_generation =
                  gfx->descriptors.non_push_generation;
               prepared->non_dynbuf_descriptor_generation =
                  gfx->descriptors.non_dynbuf_generation;
               prepared->vertex_buffer_generation =
                  gfx->root_vertex_buffer_generation;
               prepared->root = gfx->root;
               prepared->fragment_shader = fs;
               prepared->fragment_dma_set_index = dma_set_index;
               prepared->fragment_dma_set_base = dma_set_base;
               prepared->valid = true;
               return true;
            }

            uint8_t *orig_out = *out;
            const uint64_t orig_fs = cs->g17p_bind_tail.fs_program;
            const uint32_t orig_cull = cs->g17p_bind_tail.cull_word;
            const uint32_t orig_ppp = cs->anatomy_ppp;
            bool ok = true;

            if (fs_changed)
               ok = hk_g17p_emit_fs_ppp_update(cmd, cs, out, fragment_program);
            if (ok && cull_emit)
               ok = hk_g17p_emit_cull_ppp_update(cmd, cs, out, new_cull_word);

            if (ok) {
               /* Keep prepared->valid true so subsequent draws with the same
                * state match without re-running hk_upload_usc_words(). Track
                * separately whether prepared->tail's embedded FS and CULL
                * records still match, so a later full-tail publish rebuilds
                * when they diverge. */
               if (unlikely(!dyn_gen_match)) {
                  if (cull_dyn_changed) {
                     gfx->g17p_bind_tail_dyn.cull_mode = dyn->rs.cull_mode;
                     gfx->g17p_bind_tail_dyn.front_face = dyn->rs.front_face;
                  }
                  prepared->dynamic_generation = dyn->generation;
               }
               prepared->cull_word = new_cull_word;
               prepared->descriptor_generation = new_desc_gen;
               prepared->non_push_descriptor_generation =
                  gfx->descriptors.non_push_generation;
               prepared->non_dynbuf_descriptor_generation =
                  gfx->descriptors.non_dynbuf_generation;
               prepared->vertex_buffer_generation =
                  gfx->root_vertex_buffer_generation;
               prepared->root = gfx->root;
               prepared->fragment_shader = fs;
               prepared->fragment_program = fragment_program;
               prepared->fragment_dma_set_index = dma_set_index;
               prepared->fragment_dma_set_base = dma_set_base;
               prepared->valid = true;
               prepared->fs_record_in_tail_valid =
                  fragment_program ==
                     gfx->g17p_bind_tail_memo.fs_fields.stage_program &&
                  new_cull_word == gfx->g17p_bind_tail_memo.cull_word;
               return true;
            }

            *out = orig_out;
            cs->g17p_bind_tail.fs_program = orig_fs;
            cs->g17p_bind_tail.cull_word = orig_cull;
            cs->anatomy_ppp = orig_ppp;
         }
      }
   }

   if (prepared->fs_record_in_tail_valid &&
       ((known_match && prepared->valid) ||
        hk_g17p_prepared_bind_tail_matches(cmd, prepared))) {
      if (!hk_g17p_publish_native_bind_tail(cmd, cs, out, prepared))
         return false;
      *tail_emitted = true;
      return true;
   }

   if (!hk_g17p_build_native_bind_tail(cmd, prepared) ||
       !hk_g17p_publish_native_bind_tail(cmd, cs, out, prepared))
      return false;

   *tail_emitted = true;
   return true;
}

/* The hardware provoking-vertex selector for a topology. A point has one
 * vertex, so its first and last vertex are the same; use the selector the
 * native point pipelines carry (0) whatever the API convention is. GL's
 * last-vertex convention through Zink otherwise selected 2 for points, which
 * hk_g17p_smooth_varyings_supported() rightly does not admit for flat
 * inputs, and dEQP's fragment-shader executor draws one point per value. */
static unsigned
hk_provoking_selector(const struct vk_dynamic_graphics_state *dyn,
                      unsigned topology)
{
   if (topology == AGX_PRIMITIVE_POINTS)
      return 0;
   if (dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
      return 2;
   if (topology == AGX_PRIMITIVE_TRIANGLE_FAN)
      return 1;
   return 0;
}

/*
 * Return the given sample positions, packed into a 64-bit word with fixed
 * point nibbles for each x/y component of the (at most 8) samples. This is
 * suitable for programming the PPP_MULTISAMPLECTL control register.
 */
static uint64_t
hk_pack_ppp_multisamplectrl(const struct vk_sample_locations_state *sl)
{
   uint64_t ctrl = 0;

   for (int32_t i = sl->per_pixel - 1; i >= 0; i--) {
      VkSampleLocationEXT loc = sl->locations[i];

      uint32_t x = CLAMP(loc.x, 0.0f, 0.9375f) * 16.0;
      uint32_t y = CLAMP(loc.y, 0.0f, 0.9375f) * 16.0;

      assert(x <= 15);
      assert(y <= 15);

      /* Push bytes in reverse order so we can use constant shifts. */
      ctrl = (ctrl << 8) | (y << 4) | x;
   }

   return ctrl;
}

/*
 * Return the standard sample positions, prepacked as above for efficiency.
 */
uint64_t
hk_default_sample_positions(unsigned nr_samples)
{
   switch (nr_samples) {
   case 0:
   case 1:
      return 0x88;
   case 2:
      return 0x44cc;
   case 4:
      return 0xeaa26e26;
   case 8:
      return UINT64_C(0x1ffb71d3359db759);
   default:
      UNREACHABLE("Invalid sample count");
   }
}

static bool
hk_m5_emit_ppp_fragment_program(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                uint8_t **out, uint64_t fragment_program)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   assert(cs->m5_ppp_emitted_valid);
   if (!agx_ppp_hal300_graphics_core_patch_program(
          dev->dev.chip, &cs->m5_ppp_emitted_state, fragment_program)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   const unsigned idx = AGX_PPP_HAL300_PROGRAM_RECORD;
   const uint8_t length = cs->m5_ppp_emitted_state.lengths[idx];
   const uint8_t *record_bytes =
      cs->m5_ppp_emitted_state.bytes + cs->m5_ppp_emitted_state.offsets[idx];
   uint64_t record_gpu = 0;
   if (!hk_ppp_record_cache_lookup(cmd, record_bytes, length, &record_gpu)) {
      struct agx_ptr upload = hk_pool_vdm_alloc(cmd, length, 64);
      if (!upload.cpu)
         return false;
      memcpy(upload.cpu, record_bytes, length);
      record_gpu = upload.gpu;
      hk_ppp_record_cache_insert(cmd, record_bytes, length, record_gpu);
   }

   uint8_t *start = *out;
   if (!hk_ppp_emit_state(dev->dev.chip, out, record_gpu, length)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   if (unlikely(dev->frame_anatomy))
      cs->anatomy_ppp += (*out - start) / AGX_PPP_STATE_LENGTH;

   cs->m5_ppp_emitted.fragment_program = fragment_program;
   return true;
}

static void
hk_flush_ppp_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint8_t **out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *fs = hk_bound_fs(cmd);
   if (dev->dev.chip == AGX_CHIP_G18G) {
      /* General HAL300 fragment state, following the M5 GL path: one
       * graphics-core payload with the fragment program and varying table,
       * pointer-recorded beside the viewport/scissor/bias block that
       * hk_flush_vp_state() emits. */
      struct hk_linked_shader *linked = gfx->linked[MESA_SHADER_FRAGMENT];
      fs = hk_linked_shader_source(fs, linked);
      if (!hw_vs || !fs || !linked) {
         mesa_loge("G18G draw without linked shaders (vs=%u fs=%u linked=%u)",
                   hw_vs != NULL, fs != NULL, linked != NULL);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      /* With no fragment shader, attachments, or occlusion query, only vertex
       * processing is observable. Select the inert rasterizer-discard fragment
       * state so vertex-only draws do not depend on scissor/bias or point-size
       * rasterization state. */
      const bool vertex_only = gfx->shaders[MESA_SHADER_FRAGMENT] == dev->null_fs &&
         !render->tilebuffer.sample_size_B && !render->depth_att.iview &&
         !render->stencil_att.iview && !gfx->occlusion.mode;
      const bool discard = hk_rast_discard(cmd) || vertex_only;
      const uint64_t fragment_program = hk_upload_usc_words(cmd, fs, linked);
      if (!fragment_program || fragment_program >= (UINT64_C(1) << 48) ||
          (fragment_program & 0x3f)) {
         mesa_loge("G18G fragment program publish failed va=%llx",
                   (unsigned long long)fragment_program);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      const struct agx_varyings_fs *cf = &linked->b.cf;
      const bool color_varying =
         cf->nr_bindings >= 1 &&
         cf->bindings[cf->nr_bindings - 1].slot == VARYING_SLOT_VAR0;
      const bool general_varyings =
         cf->nr_bindings != 0 || cf->nr_cf != 0 || cf->reads_z;
      const unsigned clip_dist_words =
         hw_vs->info.uvs.size > hw_vs->info.uvs.group_offs[UVS_CLIP_DIST]
            ? hw_vs->info.uvs.size - hw_vs->info.uvs.group_offs[UVS_CLIP_DIST]
            : 0;
      const bool depth_active =
         dyn->ds.depth.test_enable && render->depth_att.iview != NULL;
      const bool stencil_active =
         dyn->ds.stencil.test_enable && render->stencil_att.iview != NULL;
      const bool bias_active = dyn->rs.depth_bias.enable &&
         gfx->object_type == AGX_OBJECT_TYPE_TRIANGLE &&
         (dyn->rs.depth_bias.constant_factor != 0.0f ||
          dyn->rs.depth_bias.slope_factor != 0.0f);
      agx_unpack(NULL, &linked->b.fragment_control, FRAGMENT_CONTROL, fc);
      bool front_face_ccw =
         dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      if (gfx->shaders[MESA_SHADER_TESS_CTRL] &&
          !gfx->shaders[MESA_SHADER_GEOMETRY]) {
         front_face_ccw ^= gfx->tess.info.ccw;
         front_face_ccw ^= dyn->ts.domain_origin ==
                           VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      const bool is_line = gfx->object_type == AGX_OBJECT_TYPE_LINE;
      const struct agx_ppp_hal300_graphics_fields fields = {
         .fragment_program = fragment_program,
         .varying_table = gfx->varyings,
         .cf_binding_count = cf->nr_bindings,
         .viewport_count = hk_effective_viewport_count(cmd),
         .cull_mode = (unsigned)dyn->rs.cull_mode,
         .scissor_enable = !discard,
         .depth_bias_enable = !discard && bias_active,
         .depth_clip_disable = !vk_rasterization_state_depth_clip_enable(&dyn->rs),
         .polygon_mode = translate_polygon_mode(dyn->rs.polygon_mode),
         .line_width_valid = is_line,
         .line_width = is_line ? agx_pack_line_width(dyn->rs.line.width) : 0,
         .primitive_msaa = is_line &&
            dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR,
         .occlusion_query_mode = gfx->occlusion.mode,
         .occlusion_query_index = gfx->occlusion.index,
         .no_color_attachment = !hk_m5_has_color(&render->tilebuffer),
         .no_color_writes = linked->b.g17p_colour_classes == 0,
         .tag_write_disable =
            (linked->b.fragment_control.opaque[0] & BITFIELD_BIT(21)) != 0,
         .fragment_writes_depth = fs->info.fs.epilog_key.write_z,
         .fragment_pass = gfx->effective_fragment_pass_type,
         .disable_tri_merging = fc.disable_tri_merging,
         .front_face_ccw = front_face_ccw,
         .point_size_output =
            (hw_vs->info.uvs.osel.opaque[0] & 0x40000) != 0,
         .layer_output =
            (hw_vs->info.uvs.osel.opaque[0] & 0x180000) != 0,
         .clip_distance_words = clip_dist_words,
         .object_type =
            gfx->object_type == AGX_OBJECT_TYPE_POINT_SPRITE_UV01
               ? AGX_PPP_HAL300_POINTS
               : is_line
                  ? AGX_PPP_HAL300_LINES
                  : AGX_PPP_HAL300_TRIANGLES,
         .vertex_varying_components = hw_vs->info.uvs.user_size,
         .fragment_varying_components =
            color_varying ? hw_vs->info.uvs.user_size : 0,
         .interpolation =
            !color_varying ? AGX_PPP_HAL300_SMOOTH
            : cf->bindings[cf->nr_bindings - 1].perspective
               ? AGX_PPP_HAL300_SMOOTH
               : cf->bindings[cf->nr_bindings - 1].smooth
                  ? AGX_PPP_HAL300_LINEAR
                  : AGX_PPP_HAL300_FLAT,
         .depth_active = depth_active,
         .depth_compare = depth_active ? (unsigned)dyn->ds.depth.compare_op : 0,
         .depth_write = depth_active && dyn->ds.depth.write_enable,
         .stencil_active = stencil_active,
         .front_stencil_reference =
            stencil_active ? dyn->ds.stencil.front.reference : 0,
         .back_stencil_reference =
            stencil_active ? dyn->ds.stencil.back.reference : 0,
         .front_stencil =
            hk_pack_stencil_face(dyn->ds.stencil.front, stencil_active).opaque[0],
         .back_stencil =
            hk_pack_stencil_face(dyn->ds.stencil.back, stencil_active).opaque[0],
         .rasterizer_discard = discard,
         .general_varyings = general_varyings,
         .varying_counts_32 = gfx->linked_varyings.counts_32.opaque[0],
         .varying_counts_16 = gfx->linked_varyings.counts_16.opaque[0],
         .output_select = hw_vs->info.uvs.osel.opaque[0] |
                          linked->b.osel.opaque[0],
         .uvs_words = hw_vs->info.uvs.size,
         .needs_primitive_id = general_varyings && gfx->generate_primitive_id,
         .flat_shading_vertex = gfx->provoking,
      };
      struct agx_ppp_hal300_graphics_core state;
      if (!agx_ppp_hal300_graphics_core_pack(dev->dev.chip, &fields, &state)) {
         mesa_loge("no grounded HAL300 graphics core for G18G");
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      const uint64_t graphics_gpu = hk_pool_upload(
         cmd, state.bytes, sizeof(state.bytes), 64);
      if (!graphics_gpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      uint8_t records[AGX_PPP_HAL300_GRAPHICS_RECORDS * AGX_PPP_STATE_LENGTH];
      uint8_t *record = records;
      for (unsigned i = 0; i < AGX_PPP_HAL300_GRAPHICS_RECORDS; ++i) {
         /* The M5 PPP pointer record names a compact address; every other
          * HAL300 pool address is compactable (agx_m5_vdm_compact). */
         uint64_t compacted = graphics_gpu + state.offsets[i];
         if (!agx_m5_vdm_compact(compacted, &compacted)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         struct agx_vdm_ppp_state_core packed;
         if (!agx_vdm_ppp_state_core_pack(dev->dev.chip, compacted,
                                          state.lengths[i] / 4, &packed)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         memcpy(record, packed.bytes, packed.length);
         record += packed.length;
      }
      if (record != records + sizeof(records)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      memcpy(*out, records, sizeof(records));
      *out += sizeof(records);
      return;
   }

   if (agx_chip_g17_m5(dev->dev.chip)) {
      struct hk_linked_shader *linked = gfx->linked[MESA_SHADER_FRAGMENT];
      fs = hk_linked_shader_source(fs, linked);
      /* With no fragment shader, attachments, or occlusion query, only
       * vertex processing is observable. Keep the vertex program live and
       * select the inert fragment state, including for transform feedback.
       */
      const bool vertex_only = gfx->shaders[MESA_SHADER_FRAGMENT] == dev->null_fs &&
         !render->tilebuffer.sample_size_B && !render->depth_att.iview &&
         !render->stencil_att.iview && !gfx->occlusion.mode;
      const bool discard = hk_rast_discard(cmd) || vertex_only;
      const VkViewport *vp = &dyn->vp.viewports[0];
      const VkRect2D *scissor = &dyn->vp.scissors[0];
      const struct agx_unlinked_uvs_layout *uvs = hw_vs ? &hw_vs->info.uvs : NULL;
      const bool psiz = uvs && uvs->group_offs[UVS_LAYER_VIEWPORT] ==
                                 uvs->group_offs[UVS_PSIZ] + 1;
      const unsigned clip_words = uvs && uvs->size >= uvs->group_offs[UVS_CLIP_DIST]
         ? uvs->size - uvs->group_offs[UVS_CLIP_DIST] : 0;
      const unsigned components = uvs ? uvs->user_size : 0;
      const bool layer_word = uvs && uvs->group_offs[UVS_CLIP_DIST] ==
                                    uvs->group_offs[UVS_LAYER_VIEWPORT] + 1;

      const bool vertex_layout = uvs &&
         components <= agx_chip_max_uvs_user_words(dev->dev.chip) &&
         uvs->size <= agx_chip_max_uvs_words(dev->dev.chip) && clip_words <= 8 &&
         uvs->group_offs[UVS_POSITION] == 0 &&
         uvs->group_offs[UVS_VARYINGS] == 4 &&
         uvs->group_offs[UVS_PSIZ] == 4 + components &&
         uvs->group_offs[UVS_LAYER_VIEWPORT] == 4 + components + psiz &&
         uvs->group_offs[UVS_CLIP_DIST] == 4 + components + psiz + layer_word &&
         uvs->size == 4 + components + psiz + layer_word + clip_words &&
         uvs->osel.opaque[0] == ((psiz ? 0x40000 : 0) |
                               (layer_word ? 0x180000 : 0) |
                               ((UINT32_C(1) << clip_words) - 1));
      const struct agx_varyings_fs *cf = linked ? &linked->b.cf : NULL;
      const struct agx_cf_binding *color =
         cf && cf->nr_bindings >= 1 && cf->nr_bindings <= 3
            ? &cf->bindings[cf->nr_bindings - 1] : NULL;
      bool color_varying = vertex_layout && components <= 8 && components && color &&
         color->slot != VARYING_SLOT_POS && gfx->varyings &&
         hk_g17p_smooth_varyings_supported(cmd, linked) &&
         gfx->linked_varyings.counts_16.opaque[0] == 0 &&
         gfx->linked_varyings.counts_32.opaque[0] ==
            (components << (!color->smooth ? 8 : color->perspective ? 0 : 16));
      unsigned coefficient_count = 0;
      if (color_varying) {
         for (unsigned i = 0; i < cf->nr_bindings; ++i) {
            const struct agx_cf_binding *b = &cf->bindings[i];
            coefficient_count += b->count;
            if (b->slot == VARYING_SLOT_POS) {
               color_varying &= b->count == 1 && b->smooth && !b->perspective &&
                  ((b->offset == 3 && i == 0) ||
                   (b->offset == 2 && cf->reads_z));
            } else {
               color_varying &= b->slot < ARRAY_SIZE(uvs->components) &&
                  b->count && b->offset + b->count <= uvs->components[b->slot] &&
                  b->smooth == color->smooth && b->perspective == color->perspective;
            }
         }
         color_varying &= coefficient_count == cf->nr_cf &&
            (!color->perspective ||
             (cf->nr_bindings >= 2 &&
              cf->bindings[0].slot == VARYING_SLOT_POS &&
              cf->bindings[0].offset == 3));
      }
      /* Native HAL300 uses the same 4-byte VIT rows and interpolation-count
       * groups as Neo. Preserve the checked shared linker rather than infer
       * every binding's interpolation from the final color input. */
      bool general_varyings = vertex_layout && cf && cf->nr_bindings &&
         gfx->varyings && hk_g17p_smooth_varyings_supported(cmd, linked) &&
         gfx->linked_varyings.counts_16.opaque[0] == 0;
      if (general_varyings) {
         for (unsigned i = 0; i < cf->nr_bindings; ++i) {
            const struct agx_cf_binding *b = &cf->bindings[i];
            /* Native HAL300 VIT source2 supplies PointCoord without a UVS
             * word. Source3 supplies PrimitiveID through the shared VDM
             * generator and the PPP cull2 enable below. */
            const bool user =
               (b->slot >= VARYING_SLOT_VAR0 && b->slot <= VARYING_SLOT_VAR31) ||
               b->slot == VARYING_SLOT_LAYER || b->slot == VARYING_SLOT_VIEWPORT ||
               b->slot == VARYING_SLOT_CLIP_DIST0 ||
               b->slot == VARYING_SLOT_CLIP_DIST1 ||
               b->slot == VARYING_SLOT_CULL_PRIMITIVE ||
               b->slot == VARYING_SLOT_CULL_PRIMITIVE + 1;
            general_varyings &= b->slot == VARYING_SLOT_POS || user ||
               b->slot == VARYING_SLOT_PNTC ||
               b->slot == VARYING_SLOT_PRIMITIVE_ID;
         }
      }
      const bool no_varyings = vertex_layout && cf && !cf->nr_bindings &&
         !cf->nr_cf && !cf->reads_z && !gfx->varyings;
      const bool reads_rhw = cf && cf->nr_bindings &&
         cf->bindings[0].slot == VARYING_SLOT_POS &&
         cf->bindings[0].offset == 3;
      bool system_varyings = vertex_layout && cf && cf->nr_bindings &&
         gfx->varyings &&
         gfx->linked_varyings.counts_32.opaque[0] == 0 &&
         gfx->linked_varyings.counts_16.opaque[0] == 0;
      if (system_varyings) {
         /* The shared linker emits optional 1/W, then optional Z. These
          * system coefficients consume no user varying word; retain the
          * same native bindings when the fragment reads only FragCoord. */
         unsigned position_mask = 0;
         for (unsigned i = 0; i < cf->nr_bindings; ++i) {
            const struct agx_cf_binding *b = &cf->bindings[i];
            if (b->slot != VARYING_SLOT_POS || b->count != 1 ||
                !b->smooth || b->perspective || b->cf_base != i ||
                (b->offset != 2 && b->offset != 3) ||
                (b->offset == 3 && i != 0)) {
               system_varyings = false;
               break;
            }
            const unsigned bit = 1u << b->offset;
            if (position_mask & bit) {
               system_varyings = false;
               break;
            }
            position_mask |= bit;
         }
         system_varyings &= cf->nr_cf == cf->nr_bindings &&
            ((position_mask & (1u << 2)) != 0) == cf->reads_z;
      }
      const VkFormat depth_plane_format =
         hk_depth_stencil_plane_format(render->depth_att.vk_format, 0);
      const VkFormat stencil_plane_format = hk_depth_stencil_plane_format(
         render->stencil_att.vk_format,
         hk_split_depth_stencil(render->stencil_att.vk_format));
      const bool depth_format = !render->depth_att.iview ||
         depth_plane_format == VK_FORMAT_D32_SFLOAT ||
         depth_plane_format == VK_FORMAT_D16_UNORM;
      const bool stencil_format = !render->stencil_att.iview ||
         stencil_plane_format == VK_FORMAT_S8_UINT;
      const bool depth_active = render->depth_att.iview && dyn->ds.depth.test_enable;
      /* NEVER with late side effects is emulated by exported NaN depth. */
      const VkCompareOp depth_compare =
         gfx->descriptors.root.draw.force_never_in_shader
            ? VK_COMPARE_OP_ALWAYS : dyn->ds.depth.compare_op;
      const bool stencil_active = hk_stencil_test_enabled(cmd);
      struct vk_stencil_test_face_state front_stencil_state = dyn->ds.stencil.front;
      struct vk_stencil_test_face_state back_stencil_state = dyn->ds.stencil.back;
      // S8 compares and writes only the low eight API mask bits.
      front_stencil_state.compare_mask &= 0xffu;
      front_stencil_state.write_mask &= 0xffu;
      back_stencil_state.compare_mask &= 0xffu;
      back_stencil_state.write_mask &= 0xffu;
      const struct agx_fragment_stencil_packed front_stencil =
         hk_pack_stencil_face(front_stencil_state, stencil_active);
      const struct agx_fragment_stencil_packed back_stencil =
         hk_pack_stencil_face(back_stencil_state, stencil_active);
      const unsigned fragment_pass =
         linked ? gfx->effective_fragment_pass_type : 0;
      const bool has_zs_attachment =
         render->depth_att.iview || render->stencil_att.iview;
      /* v70 depth928 and depth/stencil945 use the ordinary four-sample 32x16
       * ZLS profile. The native ZLS struct/stride producer is sample
       * independent; the kernel side selects the four/eight-sample tile
       * geometry. Native G17G DEPTHF writes select one covered sample per
       * word, preserving SR39's API-mask byte. Depth/stencil resolves run
       * through hk_meta_resolve_rendering after the multisample source is
       * stored; their presence does not change this draw's ZLS profile. */
      const bool plain_ms_zs =
         (render->tilebuffer.nr_samples == 2 ||
          render->tilebuffer.nr_samples == 4 ||
          render->tilebuffer.nr_samples == 8) && fs &&
         !gfx->descriptors.root.draw.force_never_in_shader;

      const struct vk_properties *limits = &dev->vk.physical->properties;
      const float max_viewport_height = limits->maxViewportDimensions[1];
      /* HAL300 publishes full float32 viewport transforms. Validate against
       * the device's API domain rather than the render target dimensions. */
      bool bounded_viewport = dyn->vp.viewport_count > 0 &&
         dyn->vp.viewport_count <= limits->maxViewports &&
         dyn->vp.scissor_count == dyn->vp.viewport_count;
      bool bounded_depth_range = true;
      for (unsigned i = 0; bounded_viewport && i < dyn->vp.viewport_count; ++i) {
         const VkViewport *v = &dyn->vp.viewports[i];
         bounded_viewport &=
            v->width > 0 && v->width <= limits->maxViewportDimensions[0] &&
            /* Vulkan 1.1 permits zero height. Keep the degenerate transform:
             * resize-time Zink draws still execute pre-raster shader work. */
            v->height >= -max_viewport_height &&
            v->height <= max_viewport_height &&
            v->x >= limits->viewportBoundsRange[0] &&
            v->x <= limits->viewportBoundsRange[1] &&
            v->x + v->width >= limits->viewportBoundsRange[0] &&
            v->x + v->width <= limits->viewportBoundsRange[1] &&
            v->y >= limits->viewportBoundsRange[0] &&
            v->y <= limits->viewportBoundsRange[1] &&
            v->y + v->height >= limits->viewportBoundsRange[0] &&
            v->y + v->height <= limits->viewportBoundsRange[1];
         bounded_depth_range &= v->minDepth >= 0 && v->minDepth <= 1 &&
                                v->maxDepth >= 0 && v->maxDepth <= 1;
      }

      if (!hw_vs || !fs || !linked ||
          (!no_varyings && !system_varyings && !color_varying &&
           !general_varyings) ||
          (gfx->object_type != AGX_OBJECT_TYPE_TRIANGLE &&
           gfx->object_type != AGX_OBJECT_TYPE_LINE &&
           gfx->object_type != AGX_OBJECT_TYPE_POINT_SPRITE_UV01) ||
          (render->color_att_count > 1 && !hk_m5_mrt_layout_supported(render)) ||
          !depth_format || !stencil_format ||
          (!discard && render->tilebuffer.nr_samples != 1 &&
           !((render->tilebuffer.nr_samples == 2 ||
              render->tilebuffer.nr_samples == 4 ||
              render->tilebuffer.nr_samples == 8) &&
             (render->tilebuffer.tile_size == 32 * 32 ||
              render->tilebuffer.tile_size == 32 * 16 ||
              render->tilebuffer.tile_size == 16 * 16) &&
             render->tilebuffer.nr_samples * render->tilebuffer.tile_size <=
                render->tilebuffer.max_samples_per_tile &&
             (unsigned)render->tilebuffer.sample_size_B *
                render->tilebuffer.nr_samples * render->tilebuffer.tile_size <=
                render->tilebuffer.max_bytes_per_tile &&
             (!has_zs_attachment || plain_ms_zs))) ||
          fragment_pass > AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH ||
          (!discard && (dyn->ds.depth.bounds_test.enable ||
          !bounded_viewport || !bounded_depth_range))) {
         {
            fprintf(stderr, "M5 PPP profile: uvs=%u osel=%#x provoking=%u object=%u "
                    "depth=%u stencil=%u varyings=%#llx cf=%u/%u/%u "
                    "viewport=%g,%g,%g,%g,%g,%g negative_one=%u "
                    "scissor=%d,%d,%u,%u area=%d,%d,%u,%u\n",
                    hw_vs ? hw_vs->info.uvs.size : 0,
                    hw_vs ? hw_vs->info.uvs.osel.opaque[0] : 0,
                    gfx->provoking, gfx->object_type,
                    render->depth_att.iview != NULL, render->stencil_att.iview != NULL,
                    (unsigned long long)gfx->varyings,
                    linked ? linked->b.cf.nr_bindings : 0,
                    linked ? linked->b.cf.nr_cf : 0,
                    linked ? linked->b.cf.reads_z : 0,
                    vp->x, vp->y, vp->width, vp->height, vp->minDepth, vp->maxDepth,
                    dyn->vp.depth_clip_negative_one_to_one,
                    scissor->offset.x, scissor->offset.y,
                    scissor->extent.width, scissor->extent.height,
                    render->area.offset.x, render->area.offset.y,
                    render->area.extent.width, render->area.extent.height);
            fprintf(stderr, "M5 PPP flags: vertex_layout=%u psiz=%u bounded_viewport=%u "
                    "color=%u layers=%u viewmask=%u samples=%u pass=%u/%u "
                    "writes=%u discard=%u polygon=%u line=%g bias=%u/%g/%g/%g clamp=%u "
                    "clip=%u bounds=%u query=%u viewports=%u scissors=%u size=%u,%u\n",
                    vertex_layout, psiz, bounded_viewport,
                    render->color_att_count, render->layer_count, render->view_mask,
                    render->tilebuffer.nr_samples,
                    linked ? linked->b.fragment_control.opaque[0] >> 29 : 0,
                    AGX_PASS_TYPE_OPAQUE, fs ? fs->info.fs.writes_memory : 0,
                    hk_rast_discard(cmd), dyn->rs.polygon_mode, dyn->rs.line.width,
                    dyn->rs.depth_bias.enable, dyn->rs.depth_bias.constant_factor,
                    dyn->rs.depth_bias.slope_factor, dyn->rs.depth_bias.clamp,
                    dyn->rs.depth_clamp_enable,
                    vk_rasterization_state_depth_clip_enable(&dyn->rs),
                    dyn->ds.depth.bounds_test.enable, gfx->occlusion.mode,
                    dyn->vp.viewport_count, dyn->vp.scissor_count,
                    render->cr.width, render->cr.height);
            fprintf(stderr, "M5 PPP color_valid=%u depth_valid=%u depth_format=%u "
                            "depth_test=%u write=%u compare=%u counts=%#x/%#x\n",
                    color_varying, depth_format, render->depth_att.vk_format,
                    dyn->ds.depth.test_enable, dyn->ds.depth.write_enable,
                    dyn->ds.depth.compare_op, gfx->linked_varyings.counts_32.opaque[0],
                    gfx->linked_varyings.counts_16.opaque[0]);
         }
         mesa_loge("M5 draw exceeds the native color/depth PPP profile");
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      if (fs->b.info.has_preamble && !fs->b.info.agx3_preamble_staging_known) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      /* Software tessellation determines the generated triangle winding.
       * Match the shared CULL path when the TES feeds rasterization directly. */
      bool front_face_ccw =
         dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      if (gfx->shaders[MESA_SHADER_TESS_CTRL] &&
          !gfx->shaders[MESA_SHADER_GEOMETRY]) {
         front_face_ccw ^= gfx->tess.info.ccw;
         front_face_ccw ^= dyn->ts.domain_origin ==
                           VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      struct agx_ppp_hal300_graphics_fields fields;
      /* Zeroed padding lets m5_ppp_pack_memo compare it bytewise. */
      memset(&fields, 0, sizeof(fields));
      /* A vertex-stage draw selects its provoking vertex through the VDM
       * vertex program template (hk_agx3_publish_vertex_state), but
       * the PPP flat-shading vertex must match it too. With it left at
       * vertex 0, the EDS tests' oversized last-vertex triangles shaded
       * from the wrong vertex on hardware while in-viewport ones were
       * right; presumably clipping takes the flat inputs of the vertices
       * it generates from the PPP selector. A native mesh draw has no VDM
       * template; the PPP selector alone selects it (hardware: EDS
       * last-vertex mesh draws pass with it and fail with the VDM
       * mesh-state word). */
      fields.flat_shading_vertex = gfx->provoking;
      fields.viewport_count = hk_effective_viewport_count(cmd);
      fields.general_varyings = general_varyings;
      fields.cf_register_count = cf->nr_cf;
      fields.varying_counts_32 = gfx->linked_varyings.counts_32.opaque[0];
      fields.varying_counts_16 = gfx->linked_varyings.counts_16.opaque[0];
      fields.output_select = uvs->osel.opaque[0] | linked->b.osel.opaque[0];
      fields.uvs_words = uvs->size;
      fields.fragment_program = hk_upload_usc_words(cmd, fs, linked);
      fields.varying_table = gfx->varyings;
      fields.cf_binding_count = cf->nr_bindings;
      fields.fragment_ti_spill_B = fs->b.info.has_preamble
            ? fs->b.info.preamble_scratch_size : 0;
      fields.fragment_ti_staging_B = fs->b.info.has_preamble
            ? fs->b.info.agx3_preamble_staging_halfs * 2u : 0;
      fields.no_color_attachment = !hk_m5_has_color(&render->tilebuffer);
      /* An attached target can have no colour transaction when the
       * shader omits it or its write mask is zero (stencil-only draws). */
      fields.no_color_writes = linked->b.g17p_colour_classes == 0;
      fields.scissor_enable = !discard;
      fields.depth_bias_enable = !discard && dyn->rs.depth_bias.enable &&
            gfx->object_type == AGX_OBJECT_TYPE_TRIANGLE &&
            (dyn->rs.depth_bias.constant_factor != 0.0f ||
             dyn->rs.depth_bias.slope_factor != 0.0f);
      fields.depth_clip_disable = !vk_rasterization_state_depth_clip_enable(&dyn->rs);
      fields.polygon_mode = translate_polygon_mode(dyn->rs.polygon_mode);
      fields.primitive_msaa = gfx->object_type == AGX_OBJECT_TYPE_LINE &&
            dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
      fields.line_width = agx_pack_line_width(dyn->rs.line.width);
      fields.rasterizer_discard = discard;
      fields.cull_mode = dyn->rs.cull_mode;
      fields.front_face_ccw = front_face_ccw;
      fields.point_size_output = psiz;
      fields.layer_output = layer_word;
      fields.clip_distance_words = clip_words;
      fields.needs_primitive_id = gfx->generate_primitive_id;
      fields.object_type = gfx->object_type == AGX_OBJECT_TYPE_POINT_SPRITE_UV01
                           ? AGX_PPP_HAL300_POINTS
                           : gfx->object_type == AGX_OBJECT_TYPE_LINE
                                ? AGX_PPP_HAL300_LINES
                                : AGX_PPP_HAL300_TRIANGLES;
      fields.vertex_varying_components = components;
      fields.fragment_varying_components = color_varying ? components : 0;
      fields.interpolation = !color_varying || color->perspective
                             ? AGX_PPP_HAL300_SMOOTH
                             : color->smooth ? AGX_PPP_HAL300_LINEAR
                                             : AGX_PPP_HAL300_FLAT;
      fields.fragment_pass = fragment_pass;
      /* AGX2 merges the linked FRAGMENT_CONTROL into its secondary word;
       * HAL300 needs the tag-write disable carried explicitly, or a
       * fragment that stores nothing (every channel of its format masked)
       * hides the tile beneath it. */
      fields.tag_write_disable =
            (linked->b.fragment_control.opaque[0] & BITFIELD_BIT(21)) != 0;
      fields.disable_tri_merging =
            (linked->b.fragment_control.opaque[0] & BITFIELD_BIT(26)) != 0;
      fields.fragment_writes_depth = fs->info.fs.epilog_key.write_z;
      fields.fragment_depth_mode = agx_ppp_fragment_depth_mode(
            agx_translate_depth_layout(fs->b.info.depth_layout),
            fs->b.info.early_fragment_tests, fs->info.fs.writes_memory);
      fields.fragment_reads_depth = cf->reads_z;
      fields.fragment_reads_reciprocal_w = reads_rhw;
      fields.depth_active = depth_active;
      fields.depth_compare = depth_active ? depth_compare : 0;
      fields.depth_write = depth_active && dyn->ds.depth.write_enable;
      fields.stencil_active = stencil_active;
      fields.front_stencil_reference = stencil_active
            ? dyn->ds.stencil.front.reference & 0xffu : 0;
      fields.back_stencil_reference = stencil_active
            ? dyn->ds.stencil.back.reference & 0xffu : 0;
      fields.front_stencil = front_stencil.opaque[0];
      fields.back_stencil = back_stencil.opaque[0];
      fields.visibility_mode = gfx->occlusion.mode;
      fields.visibility_index = gfx->occlusion.index;
      /* The stream already latched this state (see hk_cs). */
      if (cs->m5_ppp_emitted_valid) {
         if (!memcmp(&cs->m5_ppp_emitted, &fields, sizeof(fields)))
            return;

         struct agx_ppp_hal300_graphics_fields probe = cs->m5_ppp_emitted;
         probe.fragment_program = fields.fragment_program;
         if (!memcmp(&probe, &fields, sizeof(fields))) {
            hk_m5_emit_ppp_fragment_program(cmd, cs, out,
                                            fields.fragment_program);
            return;
         }
      }

      const struct agx_ppp_hal300_graphics_core *packed =
         hk_m5_ppp_pack_memo_lookup(cmd, &fields);
      struct agx_ppp_hal300_graphics_core state;
      if (packed) {
         state = *packed;
      } else {
         if (!agx_ppp_hal300_graphics_core_pack(dev->dev.chip, &fields,
                                                &state)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         hk_m5_ppp_pack_memo_insert(cmd, &fields, &state);
      }
      if (linked->variant_source &&
          (agx_get_compiler_debug() & AGX_DBG_SHADERDB)) {
         fprintf(stderr, "M5 uniform blend PPP: spill=%u staging=%u root-reads=%u\n",
                 fields.fragment_ti_spill_B, fields.fragment_ti_staging_B,
                 fs->info.agx3_root_reads);
      }

      /* Each record is a self-contained PPP update and the PPP keeps the
       * others, so only the records that differ from what the stream latched
       * are emitted. Every record the PPP processes stalls tiling for about
       * 50 ns, close to half a microsecond per draw for the whole core. */
      unsigned changed = 0;
      for (unsigned i = 0; i < AGX_PPP_HAL300_GRAPHICS_RECORDS; ++i) {
         if (!cs->m5_ppp_emitted_valid ||
             memcmp(cs->m5_ppp_emitted_state.bytes + state.offsets[i],
                    state.bytes + state.offsets[i], state.lengths[i]))
            changed |= BITFIELD_BIT(i);
      }

      if (changed) {
         uint64_t record_gpu[AGX_PPP_HAL300_GRAPHICS_RECORDS] = {0};
         unsigned missed = 0;
         uint32_t total_miss = 0;
         u_foreach_bit(i, changed) {
            if (!hk_ppp_record_cache_lookup(cmd, state.bytes + state.offsets[i],
                                            state.lengths[i], &record_gpu[i])) {
               missed |= BITFIELD_BIT(i);
               total_miss += state.lengths[i];
            }
         }

         if (missed) {
            struct agx_ptr upload = hk_pool_vdm_alloc(cmd, total_miss, 64);
            if (!upload.cpu)
               return;
            uint32_t off = 0;
            u_foreach_bit(i, missed) {
               const uint8_t *src = state.bytes + state.offsets[i];
               const uint8_t len = state.lengths[i];
               memcpy((uint8_t *)upload.cpu + off, src, len);
               record_gpu[i] = upload.gpu + off;
               hk_ppp_record_cache_insert(cmd, src, len, record_gpu[i]);
               off += len;
            }
         }

         uint8_t *start = *out;
         u_foreach_bit(i, changed) {
            if (!hk_ppp_emit_state(dev->dev.chip, out, record_gpu[i],
                                   state.lengths[i])) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
         }
         if (unlikely(dev->frame_anatomy))
            cs->anatomy_ppp += (*out - start) / AGX_PPP_STATE_LENGTH;
      }
      cs->m5_ppp_emitted = fields;
      cs->m5_ppp_emitted_state = state;
      cs->m5_ppp_emitted_valid = true;
      return;
   }


   bool hw_vs_dirty = IS_SHADER_DIRTY(VERTEX) || IS_SHADER_DIRTY(TESS_EVAL) ||
                      IS_SHADER_DIRTY(GEOMETRY);
   bool fs_dirty = IS_SHADER_DIRTY(FRAGMENT);

   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   bool linked_fs_dirty = IS_LINKED_DIRTY(FRAGMENT);
   /* The launch follows the linked program's own layout, if it has one. */
   if (linked_fs && linked_fs->g17p_layout)
      fs = linked_fs->g17p_layout;

   bool varyings_dirty = gfx->dirty & HK_DIRTY_VARYINGS;

   bool face_dirty =
      IS_DIRTY(DS_DEPTH_TEST_ENABLE) || IS_DIRTY(DS_DEPTH_WRITE_ENABLE) ||
      IS_DIRTY(DS_DEPTH_COMPARE_OP) || IS_DIRTY(DS_STENCIL_REFERENCE) ||
      IS_DIRTY(RS_LINE_WIDTH) || IS_DIRTY(RS_POLYGON_MODE) || fs_dirty;

   bool stencil_face_dirty =
      IS_DIRTY(DS_STENCIL_OP) || IS_DIRTY(DS_STENCIL_COMPARE_MASK) ||
      IS_DIRTY(DS_STENCIL_WRITE_MASK) || IS_DIRTY(DS_STENCIL_TEST_ENABLE);

   struct AGX_PPP_HEADER dirty = {
      .fragment_control =
         IS_DIRTY(DS_STENCIL_TEST_ENABLE) || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) ||
         IS_DIRTY(RS_DEPTH_BIAS_ENABLE) || gfx->dirty & HK_DIRTY_OCCLUSION,

      .fragment_control_2 =
         IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE) || linked_fs_dirty,

      .fragment_front_face = face_dirty,
      .fragment_front_face_2 = fs_dirty || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY),
      .fragment_front_stencil = stencil_face_dirty,
      .fragment_back_face = face_dirty,
      .fragment_back_face_2 = fs_dirty || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY),
      .fragment_back_stencil = stencil_face_dirty,
      .output_select = hw_vs_dirty || linked_fs_dirty || varyings_dirty,
      .varying_counts_32 = varyings_dirty,
      .varying_counts_16 = varyings_dirty,
      .cull = IS_DIRTY(RS_CULL_MODE) ||
              IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE) ||
              IS_DIRTY(RS_FRONT_FACE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE) ||
              IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_LINE_MODE) ||
              IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) ||
              (gfx->dirty & HK_DIRTY_PROVOKING) || IS_SHADER_DIRTY(TESS_CTRL) ||
              IS_SHADER_DIRTY(TESS_EVAL) || IS_DIRTY(TS_DOMAIN_ORIGIN),
      .cull_2 = varyings_dirty,

      .fragment_shader = fs_dirty || linked_fs_dirty || varyings_dirty ||
                         hk_root_dirty(&gfx->descriptors),

      .occlusion_query = gfx->dirty & HK_DIRTY_OCCLUSION,
      .output_size = hw_vs_dirty,
      .viewport_count = 1, /* irrelevant */
   };

   if (!agx_chip_native_agx3(dev->dev.chip))
      dirty.fragment_shader &= !linked_fs->b.no_op;

   /* Calculate the update size. If it equals the header, there is nothing to
    * update so early-exit.
    */
   size_t size = agx_ppp_update_size(&dirty);
   if (size == AGX_PPP_HEADER_LENGTH)
      return;

   /* Otherwise, allocate enough space for the update and push it. */
   assert(size > AGX_PPP_HEADER_LENGTH);

   struct agx_ptr T = hk_pool_vdm_alloc(cmd, size, AGX_PPP_HEADER_ALIGN);
   if (!T.cpu)
      return;

   struct agx_ppp_update ppp = agx_new_ppp_update(T, size, &dirty);

   if (dirty.fragment_control) {
      agx_ppp_push(&ppp, FRAGMENT_CONTROL, cfg) {
         cfg.visibility_mode = gfx->occlusion.mode;
         cfg.stencil_test_enable = hk_stencil_test_enabled(cmd);

         /* TODO: Consider optimizing this? */
         cfg.two_sided_stencil = cfg.stencil_test_enable;

         cfg.depth_bias_enable = dyn->rs.depth_bias.enable &&
                                 gfx->object_type == AGX_OBJECT_TYPE_TRIANGLE;

         /* Always enable scissoring so we may scissor to the viewport (TODO:
          * optimize this out if the viewport is the default and the app does
          * not use the scissor test)
          */
         cfg.scissor_enable = true;

         /* This avoids broken derivatives along primitive edges */
         cfg.disable_tri_merging = gfx->object_type != AGX_OBJECT_TYPE_TRIANGLE;
      }
   }

   if (dirty.fragment_control_2) {
      /* Annoying, rasterizer_discard seems to be ignored (sometimes?) in the
       * main fragment control word and has to be combined into the secondary
       * word for reliable behaviour.
       */
      agx_ppp_push_merged(&ppp, FRAGMENT_CONTROL, cfg,
                          linked_fs->b.fragment_control) {

         cfg.tag_write_disable = hk_rast_discard(cmd);
      }
   }

   struct agx_fragment_face_packed fragment_face = {};
   struct agx_fragment_face_2_packed fragment_face_2 = {};

   if (dirty.fragment_front_face) {
      bool has_z = render->depth_att.vk_format != VK_FORMAT_UNDEFINED;
      bool z_test = has_z && dyn->ds.depth.test_enable;

      agx_pack(&fragment_face, FRAGMENT_FACE, cfg) {
         cfg.line_width = agx_pack_line_width(dyn->rs.line.width);
         cfg.polygon_mode = translate_polygon_mode(dyn->rs.polygon_mode);
         cfg.disable_depth_write = !(z_test && dyn->ds.depth.write_enable);

         if (z_test && !gfx->descriptors.root.draw.force_never_in_shader)
            cfg.depth_function = translate_compare_op(dyn->ds.depth.compare_op);
         else
            cfg.depth_function = AGX_ZS_FUNC_ALWAYS;
      };

      agx_ppp_push_merged(&ppp, FRAGMENT_FACE, cfg, fragment_face) {
         cfg.stencil_reference = dyn->ds.stencil.front.reference;
      }
   }

   if (dirty.fragment_front_face_2) {
      agx_pack(&fragment_face_2, FRAGMENT_FACE_2, cfg) {
         cfg.object_type = gfx->object_type;
      }

      agx_merge(fragment_face_2, fs->frag_face, FRAGMENT_FACE_2);
      agx_ppp_push_packed(&ppp, &fragment_face_2, FRAGMENT_FACE_2);
   }

   if (dirty.fragment_front_stencil) {
      hk_ppp_push_stencil_face(&ppp, dyn->ds.stencil.front,
                               hk_stencil_test_enabled(cmd));
   }

   if (dirty.fragment_back_face) {
      assert(dirty.fragment_front_face);

      agx_ppp_push_merged(&ppp, FRAGMENT_FACE, cfg, fragment_face) {
         cfg.stencil_reference = dyn->ds.stencil.back.reference;
      }
   }

   if (dirty.fragment_back_face_2) {
      assert(dirty.fragment_front_face_2);

      agx_ppp_push_packed(&ppp, &fragment_face_2, FRAGMENT_FACE_2);
   }

   if (dirty.fragment_back_stencil) {
      hk_ppp_push_stencil_face(&ppp, dyn->ds.stencil.back,
                               hk_stencil_test_enabled(cmd));
   }

   if (dirty.output_select) {
      struct agx_output_select_packed osel = hw_vs->info.uvs.osel;

      agx_ppp_push_merged_blobs(&ppp, AGX_OUTPUT_SELECT_LENGTH, &osel,
                                &linked_fs->b.osel);
   }

   assert(dirty.varying_counts_32 == dirty.varying_counts_16);

   if (dirty.varying_counts_32) {
      agx_ppp_push_packed(&ppp, &gfx->linked_varyings.counts_32,
                          VARYING_COUNTS);

      agx_ppp_push_packed(&ppp, &gfx->linked_varyings.counts_16,
                          VARYING_COUNTS);
   }

   if (dirty.cull) {
      agx_ppp_push(&ppp, CULL, cfg) {
         cfg.cull_front = dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT;
         cfg.cull_back = dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT;
         cfg.front_face_ccw = dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE;

         if (gfx->shaders[MESA_SHADER_TESS_CTRL] &&
             !gfx->shaders[MESA_SHADER_GEOMETRY]) {
            cfg.front_face_ccw ^= gfx->tess.info.ccw;
            cfg.front_face_ccw ^= dyn->ts.domain_origin ==
                                  VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
         }

         cfg.flat_shading_vertex = translate_ppp_vertex(gfx->provoking);
         cfg.rasterizer_discard = hk_rast_discard(cmd);

         /* We do not support unrestricted depth, so clamping is inverted from
          * clipping. This implementation seems to pass CTS without unrestricted
          * depth support.
          *
          * TODO: Make sure this is right with gl_FragDepth.
          */
         cfg.depth_clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);
         cfg.depth_clamp = !cfg.depth_clip;

         cfg.primitive_msaa =
            gfx->object_type == AGX_OBJECT_TYPE_LINE &&
            dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
      }
   }

   if (dirty.cull_2) {
      agx_ppp_push(&ppp, CULL_2, cfg) {
         cfg.needs_primitive_id = gfx->generate_primitive_id;
         cfg.clamp_w = true;
      }
   }

   if (dirty.fragment_shader) {
      /* TODO: Do less often? */
      hk_reserve_scratch(cmd, cs, fs);

      const uint64_t uploaded = hk_upload_usc_words(cmd, fs, linked_fs);
      uint32_t fragment_pipeline;
      switch (agx_chip_command_stream_generation(dev->dev.chip)) {
      case AGX_CS_GENERATION_AGX2:
         if (uploaded > UINT32_MAX) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         fragment_pipeline = uploaded;
         break;
      case AGX_CS_GENERATION_G15:
      case AGX_CS_GENERATION_HAL200:
         if (uploaded == 0 || uploaded < dev->dev.shader_base ||
             uploaded - dev->dev.shader_base > UINT32_MAX) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         fragment_pipeline = agx_usc_addr(&dev->dev, uploaded);
         break;
      case AGX_CS_GENERATION_HAL300:
      case AGX_CS_GENERATION_UNKNOWN:
      default:
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      agx_ppp_push_packed(&ppp, &linked_fs->fs_counts, FRAGMENT_SHADER_WORD_0);

      agx_ppp_push(&ppp, FRAGMENT_SHADER_WORD_1, cfg) {
         cfg.pipeline = fragment_pipeline;
      }

      agx_ppp_push(&ppp, FRAGMENT_SHADER_WORD_2, cfg) {
         cfg.cf_bindings = gfx->varyings;
      }

      agx_ppp_push(&ppp, FRAGMENT_SHADER_WORD_3, cfg)
         ;
   }

   if (dirty.occlusion_query) {
      agx_ppp_push(&ppp, FRAGMENT_OCCLUSION_QUERY, cfg) {
         cfg.index = gfx->occlusion.index;
      }
   }

   if (dirty.output_size) {
      agx_ppp_push(&ppp, OUTPUT_SIZE, cfg) {
         cfg.count = hw_vs->info.uvs.size;
      }
   }

   const bool ppp_ok = agx_ppp_legacy_payload_supported(dev->dev.chip) &&
                       agx_ppp_fini(dev->dev.chip, out, &ppp);
   if (!ppp_ok) {
      mesa_loge("no grounded legacy PPP payload/finalizer for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   }
}

/*
 * Based somewhat on the calculation in the PowerVR driver, and mostly trial &
 * error to pass CTS. This is a mess.
 */
static float
hk_depth_bias_factor(VkFormat format, bool exact, bool force_unorm)
{
   if (hk_depth_stencil_plane_format(format, 0) == VK_FORMAT_D16_UNORM) {
      return exact ? (1 << 16) : (1 << 15);
   } else if (force_unorm) {
      return exact ? (1ull << 24) : (1ull << 23);
   } else {
      return 1.0;
   }
}

/* HAL200 texture and sampler heaps consume fragment uniform halves0..7. The
 * ordinary ABI's blend constants at halves4..11 therefore cannot coexist
 * with an indexed/combined texture shader. Shader parts can address any even
 * uniform half directly, so place the epilog-only constants after every main
 * shader range. The Ioto program publishes that exact relocated range.
 */
static bool
hk_g17p_relocated_blend_constant_base(const struct hk_shader *fs,
                                      uint16_t *base_out)
{
   if (!fs || !base_out)
      return false;

   unsigned base = MAX2(AGX_G17P_TXF_ROOT_HALFS, fs->b.info.push_count);
   if (fs->b.info.rodata.size_16) {
      const unsigned rodata_end = fs->b.info.rodata.base_uniform +
                                  fs->b.info.rodata.size_16;
      base = MAX2(base, rodata_end);
   }
   base = ALIGN_POT(base, 2);
   if (base > 512 - 8)
      return false;

   *base_out = base;
   return true;
}

/* The link key and the main part's test selector must agree on this. */
static bool
hk_fs_epilog_discards(const struct hk_shader *fs,
                      const struct vk_dynamic_graphics_state *dyn,
                      bool nontrivial_force_early)
{
   return agx_fs_epilog_may_discard(
      fs ? &fs->info.fs.epilog_key : NULL,
      dyn->ms.alpha_to_coverage_enable && !(fs && fs->info.fs.a2c_in_main),
      nontrivial_force_early);
}

/* The link key and the read-only early reject must agree on this: the API
 * sample mask goes to the epilog instead of the prolog. */
static bool
hk_fs_defers_api_sample_mask(const struct hk_device *dev,
                             const struct hk_shader *fs, bool has_sample_mask,
                             bool nontrivial_force_early,
                             unsigned cull_distance_size)
{
   return has_sample_mask && !nontrivial_force_early &&
          (agx_chip_native_agx3(dev->dev.chip) ||
           (agx_chip_g17_m5(dev->dev.chip) && !fs->b.info.writes_sample_mask &&
            !cull_distance_size));
}

/* Everything outside a fragment shader that its fast-link key depends on. */
struct hk_fs_link_inputs {
   const struct hk_cmd_buffer *cmd;
   const struct vk_dynamic_graphics_state *dyn;
   const struct agx_tilebuffer_layout *tib;
   const VkFormat *color_formats;
   unsigned color_formats_stride;
   unsigned color_att_count;
   unsigned cull_distance_size;
   uint32_t view_mask;
   bool statistics;
   bool depth_attachment;
   bool stencil_attachment;
   bool occlusion;
};

static inline bool
hk_g17p_fs_may_read_only_early_reject(const struct hk_device *dev,
                                      const struct hk_shader *fs)
{
   return agx_chip_native_or_m5(dev->dev.chip) && fs &&
          fs->b.info.writes_sample_mask && !fs->info.fs.static_tests &&
          !fs->b.info.early_fragment_tests && !fs->info.fs.writes_memory &&
          !fs->info.fs.epilog_key.write_z && !fs->info.fs.epilog_key.write_s;
}

static bool
hk_g17p_read_only_early_reject_in(const struct hk_device *dev,
                                  const struct hk_shader *fs,
                                  const struct hk_fs_link_inputs *in,
                                  unsigned samples, bool prolog_discards)
{
   const struct vk_dynamic_graphics_state *dyn = in->dyn;

   /* Moving a test ahead of a discard is unobservable only when neither the
    * test nor the skipped fragment has a side effect. The all-live prolog
    * also must not inherit an API-mask or cull-distance kill. */
   return hk_g17p_fs_may_read_only_early_reject(dev, fs) &&
          samples == 1 && in->depth_attachment && dyn->ds.depth.test_enable &&
          !dyn->ds.depth.write_enable &&
          dyn->ds.depth.compare_op != VK_COMPARE_OP_ALWAYS &&
          !dyn->ds.depth.bounds_test.enable &&
          !(dyn->ds.stencil.test_enable && in->stencil_attachment) &&
          !in->occlusion && !in->statistics && !prolog_discards;
}

static struct hk_fs_link_inputs
hk_cmd_fs_link_inputs(struct hk_cmd_buffer *cmd, const struct hk_shader *hw_vs)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_rendering_state *render = &gfx->render;
   return (struct hk_fs_link_inputs){
      .cmd = cmd,
      .dyn = &cmd->vk.dynamic_graphics_state,
      .tib = &render->tilebuffer,
      .color_formats = &render->color_att[0].vk_format,
      .color_formats_stride = sizeof(render->color_att[0]),
      .color_att_count = render->color_att_count,
      .cull_distance_size = hw_vs->info.cull_distance_array_size,
      .view_mask = render->view_mask,
      .statistics = hk_stat_enabled(hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT)),
      .depth_attachment = render->depth_att.vk_format != VK_FORMAT_UNDEFINED,
      .stencil_attachment =
         render->stencil_att.vk_format != VK_FORMAT_UNDEFINED,
      .occlusion = gfx->occlusion.mode != AGX_VISIBILITY_MODE_NONE,
   };
}

static bool
hk_g17p_read_only_early_reject(struct hk_cmd_buffer *cmd,
                               const struct hk_shader *fs, unsigned samples,
                               bool prolog_discards, bool statistics)
{
   struct hk_fs_link_inputs in =
      hk_cmd_fs_link_inputs(cmd, hk_bound_hw_vs(&cmd->state.gfx));
   in.statistics = statistics;
   return hk_g17p_read_only_early_reject_in(hk_cmd_buffer_device(cmd), fs,
                                            &in, samples, prolog_discards);
}

void
agx_fill_velem_keys(const struct vk_vertex_input_state *vi,
                    uint64_t attribs_read, struct agx_velem_key *keys)
{
   u_foreach_bit(a, vi->attributes_valid) {
      /* An attribute the shader does not read has no slot. Its "slot" below
       * would be the count of read attributes beneath it, which for an
       * attribute above every read one is the total count -- one past the
       * key when the shader reads the maximum.
       */
      if (!(attribs_read & BITFIELD64_BIT(a)))
         continue;

      struct vk_vertex_attribute_state attr = vi->attributes[a];

      assert(vi->bindings_valid & BITFIELD_BIT(attr.binding));
      struct vk_vertex_binding_state binding = vi->bindings[attr.binding];

      /* nir_assign_io_var_locations compacts vertex inputs, eliminating
       * unused inputs. We need to do the same here to match the locations.
       */
      unsigned slot = util_bitcount64(attribs_read & BITFIELD64_MASK(a));
      assert(slot < AGX_MAX_ATTRIBS);

      keys[slot] = (struct agx_velem_key){
         .format = hk_format_to_pipe_format(attr.format),
         .stride = binding.stride,
         .divisor = binding.divisor,
         .instanced = binding.input_rate == VK_VERTEX_INPUT_RATE_INSTANCE,
      };
   }
}

/* Shared predicate between hk_vs_link_key_build() and
 * hk_flush_dynamic_state_slow(): native AGX3 / M5 materializes adjacency into
 * an index buffer before the hardware vertex program, so primitive topology
 * only enters the VS prolog key on non-native generations. */
static inline bool
hk_vs_link_key_uses_topology(const struct hk_device *dev)
{
   return !agx_chip_agx3_path(dev->dev.chip);
}

/* The attribute slots, numbered as agx_fill_velem_keys() numbers them, whose
 * address or stride is not a multiple of the element their format is fetched
 * with (agx_velem_key::unaligned). Only VK_EXT_legacy_vertex_attributes allows
 * such attributes, with dynamic vertex input.
 */
static uint32_t
hk_vi_unaligned_slots(const struct vk_vertex_input_state *vi,
                      const uint16_t *vi_binding_strides,
                      const struct hk_addr_range *vb, uint64_t attribs_read)
{
   uint32_t slots = 0;
   u_foreach_bit(a, vi->attributes_valid) {
      if (!(attribs_read & BITFIELD64_BIT(a)))
         continue;

      const struct vk_vertex_attribute_state attr = vi->attributes[a];
      const enum pipe_format format = hk_format_to_pipe_format(attr.format);
      const enum pipe_format fetch = agx_vbo_internal_format(format);
      if (fetch == PIPE_FORMAT_NONE)
         continue;

      const unsigned align_B = util_format_get_blocksize(fetch);
      const uint64_t bits = (vb[attr.binding].addr + attr.offset) |
                            vi_binding_strides[attr.binding];
      if (bits & (align_B - 1))
         slots |=
            BITFIELD_BIT(util_bitcount64(attribs_read & BITFIELD64_MASK(a)));
   }
   return slots;
}

static uint32_t
hk_prolog_unaligned_slots(const struct agx_vs_prolog_key *prolog)
{
   uint32_t slots = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(prolog->attribs); ++i) {
      if (prolog->attribs[i].unaligned)
         slots |= BITFIELD_BIT(i);
   }
   return slots;
}

/* vb are the bound vertex buffers where VK_EXT_legacy_vertex_attributes is
 * enabled, else NULL: no attribute is then unaligned. */
static void
hk_vs_link_key_build(struct hk_device *dev, struct hk_shader *sw_vs, bool hw,
                     enum mesa_prim prim, bool indexed,
                     enum agx_index_size index_size, bool restart,
                     const struct vk_vertex_input_state *vi,
                     const uint16_t *vi_binding_strides,
                     const struct hk_addr_range *vb,
                     VkPipelineRobustnessBufferBehaviorEXT vi_robustness,
                     struct hk_fast_link_key_vs *key)
{
   *key = (struct hk_fast_link_key_vs){
      .prolog.hw = hw,
      .prolog.uniform_base = (sw_vs->info.agx3_indexed_sampler_valid
                                 ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS
                                 : 0) +
                             (sw_vs->info.agx3_gen1_fragment_rq ? 168 : 0),

      .prolog.robustness.level =
         hk_vertex_robustness_level(dev, sw_vs, vi_robustness),
      .prolog.robustness.soft_fault = agx_has_soft_fault(&dev->dev),
      .prolog.static_vi = !sw_vs->info.vs.use_prolog,
   };

   if (mesa_prim_has_adjacency(prim)) {
      if (restart)
         prim = u_decomposed_prim(prim);

      /* G17P materialises adjacency into an index buffer before the hardware
       * vertex program. Applying the remap again in the prolog is wrong. */
      if (hk_vs_link_key_uses_topology(dev))
         key->prolog.adjacency = prim;
   }

   if (key->prolog.adjacency || !key->prolog.hw) {
      key->prolog.sw_index_size_B =
         indexed ? agx_index_size_to_B(index_size) : 0;
   }

   static_assert(sizeof(key->prolog.component_mask) ==
                 sizeof(sw_vs->info.vs.attrib_components_read));
   BITSET_COPY(key->prolog.component_mask,
               sw_vs->info.vs.attrib_components_read);

   if (sw_vs->info.vs.use_prolog) {
      agx_fill_velem_keys(vi, sw_vs->info.vs.attribs_read,
                          key->prolog.attribs);

      u_foreach_bit(a, vi->attributes_valid) {
         if (!(sw_vs->info.vs.attribs_read & BITFIELD64_BIT(a)))
            continue;

         unsigned slot = util_bitcount64(sw_vs->info.vs.attribs_read &
                                         BITFIELD64_MASK(a));
         key->prolog.attribs[slot].stride =
            vi_binding_strides[vi->attributes[a].binding];
      }

      if (vb) {
         u_foreach_bit(slot, hk_vi_unaligned_slots(vi, vi_binding_strides, vb,
                                                   sw_vs->info.vs.attribs_read))
            key->prolog.attribs[slot].unaligned = true;
      }
   }
}

/* The bound fragment shader's flat and linear inputs among the varyings of a
 * hardware vertex program with a relocatable UVS layout, which place them
 * (agx_uvs_relocation_map()). Zero for any other program. */
static void
hk_uvs_fs_masks(struct hk_cmd_buffer *cmd, const struct hk_shader *vs,
                uint64_t *flat, uint64_t *linear)
{
   const struct hk_shader *fs = hk_bound_fs(cmd);
   const uint64_t written =
      fs && vs->info.uvs.relocatable ? vs->info.uvs.written : 0;
   *flat = written ? fs->info.fs.interp.flat & written : 0;
   *linear = written ? fs->info.fs.interp.linear & written : 0;
}

/* A relocatable vertex program is linked for the fragment layout, so a new
 * fragment shader can need a new link even when nothing else changed. */
static bool
hk_fast_link_vs_uvs_stale(struct hk_cmd_buffer *cmd, struct hk_shader *sw_vs)
{
   if (!sw_vs->info.uvs.relocatable)
      return false;

   const struct hk_fast_link_key_vs *key = &cmd->state.gfx.fast_link_vs.key;
   uint64_t flat, linear;
   hk_uvs_fs_masks(cmd, sw_vs, &flat, &linear);
   return key->uvs_flat != flat || key->uvs_linear != linear;
}

/* The linked program of the hardware vertex stage: the fast-linked vertex
 * shader, or a raster program linked without a prolog (post-tessellation,
 * geometry), which a relocatable UVS layout links per fragment layout. NULL
 * with the command buffer in error if that link fails. */
static struct hk_linked_shader *
hk_linked_hw_vs(struct hk_cmd_buffer *cmd, struct hk_shader *hw_vs,
                struct hk_shader *sw_vs, struct hk_linked_shader *linked_vs)
{
   if (hw_vs == sw_vs)
      return linked_vs;
   if (!hw_vs->info.uvs.relocatable)
      return hw_vs->only_linked;

   uint64_t flat, linear;
   hk_uvs_fs_masks(cmd, hw_vs, &flat, &linear);
   struct hk_linked_shader *linked =
      hk_only_linked_for_fs(hk_cmd_buffer_device(cmd), hw_vs, flat, linear);
   if (!linked) {
      mesa_loge("failed to link the vertex program for its fragment shader");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   return linked;
}

static void
hk_fill_fast_link_key_vs(struct hk_cmd_buffer *cmd, struct hk_shader *sw_vs,
                         struct hk_shader *hw_vs, bool indexed,
                         enum agx_index_size index_size, bool restart,
                         struct hk_fast_link_key_vs *key)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct hk_addr_range *vb =
      dev->vk.enabled_features.legacyVertexAttributes ? cmd->state.gfx.vb
                                                      : NULL;

   hk_vs_link_key_build(dev, sw_vs, sw_vs == hw_vs,
                        vk_topology_to_mesa(dyn->ia.primitive_topology),
                        indexed, index_size, restart, dyn->vi,
                        dyn->vi_binding_strides, vb,
                        dyn->vertex_input_robustness, key);
   hk_uvs_fs_masks(cmd, sw_vs, &key->uvs_flat, &key->uvs_linear);
}

static bool
hk_image_view_identity_swizzle(const VkComponentMapping *sw)
{
   return (sw->r == VK_COMPONENT_SWIZZLE_IDENTITY ||
           sw->r == VK_COMPONENT_SWIZZLE_R) &&
          (sw->g == VK_COMPONENT_SWIZZLE_IDENTITY ||
           sw->g == VK_COMPONENT_SWIZZLE_G) &&
          (sw->b == VK_COMPONENT_SWIZZLE_IDENTITY ||
           sw->b == VK_COMPONENT_SWIZZLE_B) &&
          (sw->a == VK_COMPONENT_SWIZZLE_IDENTITY ||
           sw->a == VK_COMPONENT_SWIZZLE_A);
}

static bool
hk_local_read_descriptors_match(const struct hk_cmd_buffer *cmd,
                                const struct hk_shader *fs,
                                const int8_t ia_to_rt[HK_MAX_RTS])
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   for (unsigned i = 0; i < fs->local_read.binding_count; ++i) {
      const struct hk_local_read_binding *b = &fs->local_read.bindings[i];
      if (b->ia_idx >= HK_MAX_RTS || b->set >= HK_MAX_SETS)
         return false;

      const int rt = ia_to_rt[b->ia_idx];
      if (rt < 0 || (unsigned)rt >= render->color_att_count)
         return false;

      const struct hk_attachment *att = &render->color_att[rt];
      const struct hk_image_view *iview = att->iview;
      if (!iview || iview->plane_count != 1 ||
          iview->vk.format != att->vk_format ||
          !hk_image_view_identity_swizzle(&iview->vk.swizzle))
         return false;

      if ((desc->buffer_active & BITFIELD_BIT(b->set)) ||
          (desc->push_active & BITFIELD_BIT(b->set)))
         return false;

      const struct hk_descriptor_set *set = desc->sets[b->set];
      if (!set || !set->mapped_ptr || !set->layout ||
          b->binding >= set->layout->binding_count)
         return false;

      const struct hk_descriptor_set_binding_layout *bl =
         &set->layout->binding[b->binding];
      if (bl->type != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
          (bl->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) ||
          b->elem >= bl->array_size)
         return false;

      const uint64_t offset = (uint64_t)bl->offset +
                              (uint64_t)b->elem * (uint64_t)bl->stride;
      const unsigned generation = set->layout->descriptor_generation;
      const struct hk_sampled_image_descriptor_layout layout =
         hk_sampled_image_descriptor_layout(generation);
      if (!layout.stride || offset + layout.stride > desc->set_sizes[b->set])
         return false;

      const uint8_t *record = (const uint8_t *)set->mapped_ptr + offset;
      const uint8_t *sw = record + layout.sampler;
      uint32_t index;
      memcpy(&index, sw + offsetof(struct hk_sampled_image_descriptor_sw,
                                   sampled_heap_index), sizeof(index));
      if (index != iview->planes[0].input_heap_index ||
          memcmp(record + layout.texture, &iview->planes[0].ia,
                 hk_texture_descriptor_size(generation)) != 0)
         return false;
   }

   return true;
}

static bool
hk_fs_link_key_build(const struct hk_device *dev, struct hk_shader *fs,
                     const struct hk_fs_link_inputs *in,
                     struct hk_fast_link_key_fs *key, bool report_errors)
{
   const struct vk_dynamic_graphics_state *dyn = in->dyn;
   unsigned samples = MAX2(dyn->ms.rasterization_samples, 1);
   unsigned tib_sample_mask = BITFIELD_MASK(dyn->ms.rasterization_samples);
   unsigned api_sample_mask = dyn->ms.sample_mask & tib_sample_mask;
   bool has_sample_mask = api_sample_mask != tib_sample_mask;
   bool nontrivial_force_early =
      fs && (fs->b.info.early_fragment_tests &&
             (fs->b.info.writes_sample_mask || fs->info.fs.writes_memory));
   bool epilog_discards = hk_fs_epilog_discards(fs, dyn, nontrivial_force_early);
   bool defer_api_sample_mask = hk_fs_defers_api_sample_mask(
      dev, fs, has_sample_mask, nontrivial_force_early, in->cull_distance_size);

   const bool native_samples = agx_chip_agx3_path(dev->dev.chip);
   if (native_samples && fs->info.fs.uses_sample_shading &&
       dyn->ms.rasterization_samples > 1) {
      if (report_errors)
         mesa_loge("G17P: per-sample fragment execution needs a fixed sample "
                   "count; refusing a %u-sample draw that requests it",
                   dyn->ms.rasterization_samples);
      return false;
   }

   if (native_samples &&
       fs->info.fs.epilog_key.sample_shading &&
       fs->info.fs.g17p_samples != samples) {
      if (report_errors)
         mesa_loge("G17P: fragment unrolled for %u samples cannot run a "
                   "%u-sample draw",
                   fs->info.fs.g17p_samples, dyn->ms.rasterization_samples);
      return false;
   }

   if (native_samples && fs->b.info.writes_sample_mask &&
       fs->info.fs.g17p_samples != samples) {
      if (report_errors)
         mesa_loge("G17P: fragment coverage updates compiled for %u samples "
                   "cannot run a %u-sample draw",
                   fs->info.fs.g17p_samples, dyn->ms.rasterization_samples);
      return false;
   }

   unsigned samples_shaded = 0;
   if (fs->info.fs.epilog_key.sample_shading &&
       !native_samples)
      samples_shaded = dyn->ms.rasterization_samples;

   *key = (struct hk_fast_link_key_fs){
      .prolog.statistics = in->statistics,
      .prolog.cull_distance_size = in->cull_distance_size,
      /* AGX2 must apply the API mask before an explicit-early main part
       * counts samples, just as upstream does. Only the native and M5 paths
       * fold that mask into their forced-early coverage word
       * (agx_nir_apply_api_mask_to_force_early()). */
      .prolog.api_sample_mask =
         has_sample_mask && !defer_api_sample_mask &&
               (!agx_chip_agx3_path(dev->dev.chip) ||
                !nontrivial_force_early)
            ? api_sample_mask
            : 0xff,
      .prolog.nr_samples = native_samples ? samples : 0,
      .nr_samples_shaded = samples_shaded,
   };

   bool prolog_discards =
      (has_sample_mask && !defer_api_sample_mask) ||
      key->prolog.cull_distance_size;
   if (key->prolog.statistics || prolog_discards) {
      key->prolog.run_zs_tests = !nontrivial_force_early &&
                                 !fs->b.info.writes_sample_mask &&
                                 !epilog_discards && prolog_discards;
      if (key->prolog.cull_distance_size)
         key->prolog.cf_base = fs->b.info.varyings.fs.nr_cf;
   }

   key->epilog = (struct agx_fs_epilog_key){
      .link = fs->info.fs.epilog_key,
      .colour_unit_range = fs->info.fs.colour_unit_range,
      .nr_samples = samples,
      .a2c_in_main = fs->info.fs.a2c_in_main,
      .blend.alpha_to_coverage = dyn->ms.alpha_to_coverage_enable,
      .blend.alpha_to_one = dyn->ms.alpha_to_one_enable,
      .blend.logicop_enable = dyn->cb.logic_op_enable,
      /* Only an enabled logic op selects a different epilog. */
      .blend.logicop_func = dyn->cb.logic_op_enable
                               ? vk_logic_op_to_pipe(dyn->cb.logic_op)
                               : 0,
      .defer_api_sample_mask = defer_api_sample_mask,
      .api_sample_mask = api_sample_mask,
   };
   if (hk_g17p_read_only_early_reject_in(dev, fs, in, samples,
                                         prolog_discards)) {
      key->prolog.run_zs_tests = true;
      key->epilog.link.already_ran_zs = true;
   }
   agx_fs_epilog_apply_device_policy(dev->dev.chip, &key->epilog);

   key->epilog.native_spills =
      agx_chip_native_or_m5(dev->dev.chip) &&
      agx_tilebuffer_spills(in->tib);
   if (key->epilog.native_spills) {
      uint16_t base;
      if (!hk_g17p_relocated_blend_constant_base(fs, &base) ||
          ALIGN_POT(base, 4) > 512 - 12)
         return false;
      key->epilog.emrt_heap_base = ALIGN_POT(base, 4);
      key->epilog.blend_constant_base = key->epilog.emrt_heap_base + 4;
      /* The M5 image-write encoder accepts the low 256 uniform halves. The
       * resource heaps occupy 0..7 and the root starts at 12; the mandatory
       * inline program can use the reserved 8..11 gap for its spill heap. */
      if (fs->info.fs.m5_inline_sample_shading &&
          !fs->info.agx3_gen1_fragment_rq &&
          fs->info.agx3_root_uniform == AGX_ABI_FUNI_ROOT)
         key->epilog.emrt_heap_base = 8;
   }

   if (!key->epilog.native_spills &&
       agx_chip_native_or_m5(dev->dev.chip) &&
       hk_uses_blend_constant(&dyn->cb) &&
       (fs->info.agx3_combined_sampler_valid ||
        fs->info.agx3_indexed_sampler_valid) &&
       !hk_g17p_relocated_blend_constant_base(
          fs, &key->epilog.blend_constant_base))
      return false;

   for (unsigned rt = 0; rt < ARRAY_SIZE(dyn->cal.color_map); ++rt) {
      int map = dyn->cal.color_map[rt];
      key->epilog.remap[rt] =
         map == MESA_VK_ATTACHMENT_UNUSED ? -1 : map;
   }

   key->epilog.link.already_ran_zs |= nontrivial_force_early;
   key->epilog.native_imageblock = in->tib->native_imageblock;
   key->epilog.max_sample_size_B = in->tib->max_sample_size_B;
   key->epilog.resident_mask = in->tib->resident_mask;
   key->epilog.first_mask = in->tib->first_mask;
   key->epilog.max_bytes_per_tile = in->tib->max_bytes_per_tile;
   key->epilog.max_samples_per_tile = in->tib->max_samples_per_tile;
   bool has_masked_rt = false;
   for (uint32_t i = 0; i < in->color_att_count; i++) {
      const VkFormat format = *(const VkFormat *)(
         (const uint8_t *)in->color_formats + i * in->color_formats_stride);
      key->epilog.rt_formats[i] = hk_format_to_pipe_format(format);
      if (agx_chip_native_or_m5(dev->dev.chip)) {
         const enum pipe_format logical = key->epilog.rt_formats[i];
         key->epilog.rt_formats[i] = hk_padded_image_format(logical);
         const enum pipe_format integer =
            hk_scaled_texture_format(key->epilog.rt_formats[i]);
         if (integer != PIPE_FORMAT_NONE) {
            key->epilog.rt_formats[i] = integer;
            key->epilog.scaled_formats[i] = logical;
         } else if (key->epilog.rt_formats[i] != logical) {
            key->epilog.blend_formats[i] = logical;
         }
      }

      const struct vk_color_blend_attachment_state *cb =
         &dyn->cb.attachments[i];
      bool write_enable = dyn->cb.color_write_enables & BITFIELD_BIT(i);
      unsigned write_mask = write_enable ? cb->write_mask : 0;
      if (format != VK_FORMAT_UNDEFINED && write_mask != BITFIELD_MASK(4))
         has_masked_rt = true;

      if (agx_chip_native_or_m5(dev->dev.chip) && !write_enable) {
         key->epilog.preserve_rt |= BITFIELD_BIT(i);
         key->epilog.blend.rt[i] = (struct agx_blend_rt_key){
            .colormask = BITFIELD_MASK(4),
            .mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
         };
      } else if (!cb->blend_enable) {
         key->epilog.blend.rt[i] = (struct agx_blend_rt_key){
            .colormask = write_mask,
            .mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
         };
      } else if (cb->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         key->epilog.blend.rt[i] = (struct agx_blend_rt_key){
            .colormask = write_mask,
            .advanced_blend = 1,
            .mode = agx_pack_blend_advanced(
               vk_advanced_blend_op_to_pipe(cb->color_blend_op),
               vk_blend_overlap_to_pipe(cb->blend_overlap),
               cb->src_premultiplied, cb->dst_premultiplied,
               cb->clamp_results),
         };
         assert(cb->clamp_results == false);
      } else {
         key->epilog.blend.rt[i] = (struct agx_blend_rt_key){
            .colormask = write_mask,
            .mode = agx_pack_blend_standard(
               vk_blend_op_to_pipe(cb->color_blend_op),
               vk_blend_factor_to_pipe(cb->src_color_blend_factor),
               vk_blend_factor_to_pipe(cb->dst_color_blend_factor),
               vk_blend_op_to_pipe(cb->alpha_blend_op),
               vk_blend_factor_to_pipe(cb->src_alpha_blend_factor),
               vk_blend_factor_to_pipe(cb->dst_alpha_blend_factor)),
         };
      }
   }

   /* Single-sample G18 word-MRT layouts whose formats all belong to the
    * native1130 set share the exact same tile layout (offsets and sample size)
    * as native1130. When a draw carries a partial or empty write mask (for
    * example dynamic colorWriteEnable=false alongside a partial channel mask),
    * use the native1130 epilog path so empty-mask targets are skipped instead
    * of emitting preserve_zero_mask reloads that mix loads with partial
    * stores on 3+ targets. */
   key->epilog.g18_native_mixed =
      agx_chip_has_cap(dev->dev.chip, AGX_CAP_NATIVE_MIXED_EPILOG) &&
      (agx_g18g_native_mixed_mask(in->tib) != 0 ||
       (has_masked_rt && agx_g18g_word_mrt_mask(in->tib) != 0 &&
        agx_g18g_native_mixed_epilog_mask(in->tib) != 0));

   if (fs && fs->local_read_nir && hk_local_read_tilebuffer(dev->dev.chip) &&
       !key->epilog.native_spills && !key->epilog.blend.logicop_enable &&
       !key->epilog.blend.alpha_to_coverage &&
       !key->epilog.blend.alpha_to_one && !key->epilog.defer_api_sample_mask &&
       !key->prolog.statistics && !key->prolog.run_zs_tests &&
       !key->prolog.cull_distance_size && key->prolog.api_sample_mask == 0xff &&
       !key->epilog.link.write_z && !key->epilog.link.write_s &&
       !agx_tilebuffer_spills(in->tib) && in->view_mask == 0 &&
       (key->nr_samples_shaded == 0 ||
        (fs->local_read_key.dev.encoding == AGX_ISA_ENCODING_AGX2 &&
         (samples == 2 || samples == 4))) &&
       (samples == 1 ||
        ((fs->local_read.ia_mask & ~fs->local_read.ms_mask) == 0 &&
         fs->local_read.uses_sample_shading))) {
      int8_t ia_to_rt[HK_MAX_RTS];
      memset(ia_to_rt, -1, sizeof(ia_to_rt));
      bool map_ok = fs->local_read.ia_mask != 0;

      u_foreach_bit(ia_idx, fs->local_read.ia_mask) {
         if (dyn->ial.depth_att == ia_idx || dyn->ial.stencil_att == ia_idx) {
            map_ok = false;
            break;
         }
         int matched_rt = -1;
         for (unsigned rt = 0; rt < in->color_att_count; ++rt) {
            if (dyn->ial.color_map[rt] == ia_idx) {
               if (matched_rt >= 0) {
                  map_ok = false;
                  break;
               }
               matched_rt = (int)rt;
            }
         }
         if (!map_ok || matched_rt < 0) {
            map_ok = false;
            break;
         }
         const enum pipe_format rt_fmt = key->epilog.rt_formats[matched_rt];
         if (rt_fmt == PIPE_FORMAT_NONE ||
             key->epilog.scaled_formats[matched_rt] != PIPE_FORMAT_NONE ||
             key->epilog.blend_formats[matched_rt] != PIPE_FORMAT_NONE ||
             in->tib->spilled[matched_rt] ||
             util_format_is_depth_or_stencil(rt_fmt) ||
             util_format_get_nr_components(rt_fmt) == 0) {
            map_ok = false;
            break;
         }
         ia_to_rt[ia_idx] = (int8_t)matched_rt;
      }

      if (map_ok &&
          (!in->cmd || hk_local_read_descriptors_match(in->cmd, fs, ia_to_rt))) {
         key->local_read.enabled = 1;
         memcpy(key->local_read.ia_to_rt, ia_to_rt, sizeof(ia_to_rt));
      }
   }

   /* Epilog constant clear-fill: when an opaque partial-MRT shader leaves
    * LOAD_OP_CLEAR attachment(s) untouched on the first stream of a pass and
    * no prior user draw has written them, materialize their constant clear
    * value in the epilog so the draw writes every live attachment and keeps
    * OPAQUE/PUNCH_THROUGH ISP HSR even across hardware partial renders. */
   if (in->cmd && in->cmd->current_cs.gfx && !in->cmd->in_meta &&
       !in->cmd->in_clear_attachments &&
       (key->epilog.g17p_tile_formats || key->epilog.native_epilog) && fs &&
       !fs->b.info.reads_tib && !key->local_read.enabled &&
       !key->epilog.native_spills && !key->epilog.blend.logicop_enable &&
       !key->epilog.preserve_rt && !key->epilog.blend.alpha_to_coverage &&
       !key->epilog.blend.alpha_to_one &&
       !key->epilog.link.sample_mask_after_force_early &&
       !key->epilog.defer_api_sample_mask && !key->epilog.link.broadcast_rt0 &&
       in->cmd->current_cs.gfx->bg_clear_fill_rt != 0) {
      const struct hk_cs *cs = in->cmd->current_cs.gfx;
      const unsigned opaque_blend = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

      uint8_t bound_mask = 0;
      uint8_t app_written_mask = 0;
      bool written_opaque = true;
      for (unsigned rt = 0; rt < ARRAY_SIZE(key->epilog.rt_formats); ++rt) {
         if (key->epilog.rt_formats[rt] == PIPE_FORMAT_NONE)
            continue;
         bound_mask |= BITFIELD_BIT(rt);
         const int loc = key->epilog.remap[rt];
         if (loc < 0 || !(key->epilog.link.loc_written & BITFIELD_BIT(loc)))
            continue;
         const unsigned comps =
            util_format_get_nr_components(key->epilog.rt_formats[rt]);
         if (key->epilog.blend.rt[rt].advanced_blend ||
             key->epilog.blend.rt[rt].mode != opaque_blend ||
             (key->epilog.blend.rt[rt].colormask & BITFIELD_MASK(comps)) !=
                BITFIELD_MASK(comps)) {
            written_opaque = false;
            break;
         }
         app_written_mask |= BITFIELD_BIT(rt);
      }

      const uint8_t unwritten_mask = bound_mask & ~app_written_mask;
      if (written_opaque && app_written_mask != 0 && unwritten_mask != 0 &&
          (cs->user_color_written_mask & unwritten_mask) == 0) {
         uint16_t candidate_cf = 0;
         bool all_live_covered = true;
         u_foreach_bit(rt, unwritten_mask) {
            if (!(cs->bg_live_mask & BITFIELD_BIT(rt)))
               continue;
            const unsigned cf = (cs->bg_clear_fill_rt >> (rt * 2)) & 3u;
            if (cf == AGX_EPILOG_CLEAR_FILL_NONE || in->tib->spilled[rt] ||
                key->epilog.scaled_formats[rt] != PIPE_FORMAT_NONE ||
                key->epilog.blend_formats[rt] != PIPE_FORMAT_NONE) {
               all_live_covered = false;
               break;
            }
            candidate_cf |= (uint16_t)(cf << (rt * 2));
         }

         if (all_live_covered && candidate_cf != 0) {
            key->epilog.clear_fill_rt = candidate_cf;
            u_foreach_bit(rt, agx_fs_epilog_clear_fill_mask(candidate_cf)) {
               key->epilog.blend.rt[rt] = (struct agx_blend_rt_key){
                  .colormask = BITFIELD_MASK(4),
                  .mode = opaque_blend,
               };
            }
         }
      }
   }

   return true;
}

/* Colour attachments a draw with this fragment link key writes: the
 * attachment is mapped to a location the shader writes (location 0 for
 * every attachment with gl_FragColor broadcast) and its write mask is not
 * empty, or, with preserved_written (M5), the epilog preserves it. */
static uint8_t
hk_fs_color_written(const struct hk_fast_link_key_fs *key,
                    bool preserved_written)
{
   const struct agx_fs_epilog_link_info *link = &key->epilog.link;
   uint8_t mask = 0;
   for (unsigned rt = 0; rt < ARRAY_SIZE(key->epilog.remap); ++rt) {
      const int loc = key->epilog.remap[rt];
      if (loc < 0)
         continue;
      const unsigned src = link->broadcast_rt0 ? 0 : loc;
      if ((link->loc_written & BITFIELD_BIT(src)) &&
          (key->epilog.blend.rt[rt].colormask ||
           (preserved_written &&
            (key->epilog.preserve_rt & BITFIELD_BIT(rt)))))
         mask |= BITFIELD_BIT(rt);
   }
   return mask;
}

static bool
hk_fill_fast_link_key_fs(struct hk_cmd_buffer *cmd, struct hk_shader *fs,
                         struct hk_shader *hw_vs,
                         struct hk_fast_link_key_fs *key, bool report_errors)
{
   const struct hk_fs_link_inputs in = hk_cmd_fs_link_inputs(cmd, hw_vs);
   return hk_fs_link_key_build(hk_cmd_buffer_device(cmd), fs, &in, key,
                               report_errors);
}

/* Link a fragment shader for the given state now, so the first draw with that
 * state finds the linked program instead of compiling at draw time. */
static void
hk_prelink_fragment(struct hk_device *dev, struct hk_api_shader *fs_api,
                    const struct hk_shader *hw_vs,
                    const struct vk_dynamic_graphics_state *dyn,
                    const VkFormat *color_formats, unsigned color_att_count,
                    bool depth, bool stencil, uint32_t view_mask)
{
   const unsigned samples = MAX2(dyn->ms.rasterization_samples, 1);
   if (hk_fs_build_sample_variant(dev, fs_api, samples) != VK_SUCCESS)
      return;
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   if (fs->b.info.writes_sample_mask)
      return;

   struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
      dev, color_formats, sizeof(VkFormat), color_att_count, samples,
      view_mask != 0, samples > 1 && view_mask != 0, 0);
   if (!hk_agx3_g17p_rt0_tile_layout_supported(&tib))
      return;

   const struct hk_fs_link_inputs in = {
      .dyn = dyn,
      .tib = &tib,
      .color_formats = color_formats,
      .color_formats_stride = sizeof(VkFormat),
      .color_att_count = color_att_count,
      .cull_distance_size = hw_vs ? hw_vs->info.cull_distance_array_size : 0,
      .view_mask = view_mask,
      .depth_attachment = depth,
      .stencil_attachment = stencil,
   };
   struct hk_fast_link_key_fs key;
   if (hk_fs_link_key_build(dev, fs, &in, &key, false))
      hk_prelink_fast_linked(dev, fs, &key);
}

void
hk_prelink_pipeline_fragment(struct hk_device *dev,
                             const struct hk_shader *hw_vs,
                             struct hk_api_shader *fs_api,
                             const struct vk_graphics_pipeline_state *state)
{
   static const enum mesa_vk_dynamic_graphics_state key_states[] = {
      MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES,
      MESA_VK_DYNAMIC_MS_SAMPLE_MASK,
      MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE,
      MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE,
      MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE,
      MESA_VK_DYNAMIC_CB_LOGIC_OP,
      MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT,
      MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES,
      MESA_VK_DYNAMIC_CB_BLEND_ENABLES,
      MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS,
      MESA_VK_DYNAMIC_CB_WRITE_MASKS,
   };

   if (!state->rp || !state->ms || !state->cb)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(key_states); ++i) {
      if (BITSET_TEST(state->dynamic, key_states[i]))
         return;
   }

   struct vk_dynamic_graphics_state dyn;
   struct vk_vertex_input_state vi;
   struct vk_sample_locations_state sl;
   vk_dynamic_graphics_state_init(&dyn);
   dyn.vi = &vi;
   dyn.ms.sample_locations = &sl;
   vk_dynamic_graphics_state_fill(&dyn, state);

   for (unsigned i = 0; i < dyn.cb.attachment_count; ++i) {
      if (dyn.cb.attachments[i].color_blend_op >= VK_BLEND_OP_ZERO_EXT &&
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED))
         return;
   }

   hk_prelink_fragment(
      dev, fs_api, hw_vs, &dyn, state->rp->color_attachment_formats,
      state->rp->color_attachment_count,
      state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED,
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED,
      state->mv ? state->mv->view_mask : 0);
}

/* A shader object has no state until it is drawn. Link a fragment shader for
 * the most common one: a single RGBA8 target, one sample, no blending, no
 * depth or stencil. */
void
hk_prelink_object_fragment(struct hk_device *dev, struct hk_api_shader *fs_api)
{
   struct vk_dynamic_graphics_state dyn;
   struct vk_vertex_input_state vi = {0};
   struct vk_sample_locations_state sl = {0};
   vk_dynamic_graphics_state_init(&dyn);
   dyn.vi = &vi;
   dyn.ms.sample_locations = &sl;
   dyn.ms.rasterization_samples = 1;
   dyn.ms.sample_mask = 0xffff;
   dyn.cb.attachment_count = 1;
   dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
      .write_mask = 0xf,
      .src_color_blend_factor = VK_BLEND_FACTOR_ONE,
      .dst_color_blend_factor = VK_BLEND_FACTOR_ZERO,
      .color_blend_op = VK_BLEND_OP_ADD,
      .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
      .dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO,
      .alpha_blend_op = VK_BLEND_OP_ADD,
   };

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   hk_prelink_fragment(dev, fs_api, NULL, &dyn, &format, 1, false, false, 0);
}

/* Pre-link a vertex shader at PSO/shader-object creation time so the first draw
 * does not stall on prolog compilation or link-table setup. Covers both
 * attribute-less shaders (all states) and complete graphics pipelines with
 * static vertex input state, including relocatable UVS fragment masks. */
void
hk_prelink_vertex(struct hk_device *dev, struct hk_api_shader *vs_api,
                  const struct hk_api_shader *fs_api,
                  const struct vk_graphics_pipeline_state *state,
                  bool hw_program, bool sw_program)
{
   static const struct vk_vertex_input_state no_vi;
   static const uint16_t no_strides[MESA_VK_MAX_VERTEX_BINDINGS];
   struct hk_fast_link_key_vs key;

   const struct hk_shader *fs = fs_api ? &fs_api->variants[0] : NULL;

   struct hk_shader *hw = &vs_api->variants[HK_VS_VARIANT_HW];
   if (hw_program && hw->compiled) {
      const struct vk_vertex_input_state *vi = NULL;
      uint16_t strides[MESA_VK_MAX_VERTEX_BINDINGS] = {0};
      const uint16_t *vi_strides = no_strides;
      if (!hw->info.vs.attribs_read) {
         vi = &no_vi;
      } else if (state && state->vi &&
                 !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI) &&
                 !BITSET_TEST(state->dynamic,
                              MESA_VK_DYNAMIC_VI_BINDING_STRIDES)) {
         vi = state->vi;
         u_foreach_bit(b, vi->bindings_valid)
            strides[b] = vi->bindings[b].stride;
         vi_strides = strides;
      }

      if (vi) {
         const enum mesa_prim prim =
            (state && state->ia &&
             !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY))
               ? vk_topology_to_mesa(state->ia->primitive_topology)
               : MESA_PRIM_TRIANGLES;
         const VkPipelineRobustnessBufferBehaviorEXT vi_robustness =
            state ? state->vertex_input_robustness
                  : VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT;
         hk_vs_link_key_build(dev, hw, true, prim, false, AGX_INDEX_SIZE_U32,
                              false, vi, vi_strides, NULL, vi_robustness, &key);
         if (fs && hw->info.uvs.relocatable && hw->info.uvs.written) {
            key.uvs_flat = fs->info.fs.interp.flat & hw->info.uvs.written;
            key.uvs_linear = fs->info.fs.interp.linear & hw->info.uvs.written;
         }
         hk_prelink_fast_linked(dev, hw, &key);
      }
   }

   struct hk_shader *sw = &vs_api->variants[HK_VS_VARIANT_SW];
   if (sw_program && sw->compiled && !sw->info.vs.attribs_read) {
      hk_vs_link_key_build(
         dev, sw, false, MESA_PRIM_TRIANGLES, false, AGX_INDEX_SIZE_U32, false,
         &no_vi, no_strides, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      hk_prelink_fast_linked(dev, sw, &key);

      const enum agx_index_size sizes[] = {
         AGX_INDEX_SIZE_U8, AGX_INDEX_SIZE_U16, AGX_INDEX_SIZE_U32};
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
         hk_vs_link_key_build(
            dev, sw, false, MESA_PRIM_TRIANGLES, true, sizes[i], false, &no_vi,
            no_strides, NULL,
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
         hk_prelink_fast_linked(dev, sw, &key);
      }
   }
}

/*
 * Does this draw republish render state, or does it reuse what the previous
 * draw in the same stream latched?
 *
 * This is the exact condition hk_flush_dynamic_state() uses to decide whether
 * it writes anything at all, hoisted so the split policy and the emitter
 * cannot drift apart.  It must be called at the point where every producer of
 * dirtiness -- the passthrough-GS bind, hk_flush_shaders(), the push-descriptor
 * flush -- has already run, otherwise it answers for a different draw than the
 * one that gets recorded.
 */
static inline bool
hk_fs_clear_fill_stale(const struct hk_cmd_buffer *cmd,
                       const struct hk_cs *cs)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!cs || !gfx->fast_link_fs.valid)
      return false;
   if (cs->bg_clear_fill_rt != gfx->fast_link_fs.bg_clear_fill_rt)
      return true;
   const uint8_t cf_mask =
      agx_fs_epilog_clear_fill_mask(gfx->fast_link_fs.key.epilog.clear_fill_rt);
   return (cs->user_color_written_mask & cf_mask) != 0;
}

static bool
hk_gfx_republishes_render_state(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);

   return vk_dynamic_graphics_state_any_dirty(dyn) || gfx->dirty ||
          hk_root_dirty(&gfx->descriptors) || gfx->shaders_dirty ||
          hk_fs_clear_fill_stale(cmd, cmd->current_cs.gfx) ||
          sw_vs->b.info.uses_draw_id || sw_vs->b.info.uses_base_param ||
          (gfx->linked[MESA_SHADER_VERTEX] &&
           gfx->linked[MESA_SHADER_VERTEX]->b.uses_base_param);
}

/* The AGX3 VertexProgramVariant state update for pipeline_program and, on
 * G17P, the native HAL200 bind tail: the vertex-program publication of every
 * draw that republishes render state.  Shared by hk_flush_dynamic_state_slow()
 * and hk_g17p_emit_indirect_record(), so both emit exactly the same records.
 * tail_match: see enum hk_g17p_bind_tail_match and
 * hk_g17p_emit_native_bind_tail().  Returns false, with
 * the command buffer error set and cs->current at the failed record, when
 * publication is refused. */
/* Minimum indirect multi-draw count required to hoist a pure root-only AGX3
 * vertex preamble out of per-draw constant programs into a single 1-thread
 * PREGFX compute dispatch. */
#define HK_PREAMBLE_HOIST_MIN_DRAWS 8u

static inline const struct agx_vdm_state_update_program_info *
hk_hw_vs_vdm_state_update(const struct hk_shader *hw_vs, bool hoisted_preamble)
{
   if (hoisted_preamble &&
       hw_vs->agx3_vdm_state_update_no_cprog.source_layout ==
          AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT)
      return &hw_vs->agx3_vdm_state_update_no_cprog;
   return &hw_vs->agx3_vdm_state_update;
}

static void
hk_maybe_hoist_vertex_preamble(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                               struct hk_shader *hw_vs,
                               struct hk_shader *sw_vs,
                               struct hk_linked_shader *linked_vs)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!gfx->g17p_hoist_preamble_requested || gfx->g17p_hoisted_preamble_va)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_native_or_m5(dev->dev.chip) || dev->dev.chip == AGX_CHIP_G18G ||
       cmd->in_meta || !cs || !gfx->root || !hw_vs || hw_vs != sw_vs ||
       !linked_vs || !hw_vs->b.info.agx3_preamble_hoistable ||
       !hw_vs->preamble_nir ||
       hw_vs->agx3_vdm_state_update_no_cprog.source_layout !=
          AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT ||
       !(linked_vs->b.uses_base_param || sw_vs->b.info.uses_draw_id) ||
       cs->m5_shader_writes_memory || gfx->shaders_write_memory ||
       gfx->xfb_enabled)
      return;

   for (unsigned i = 0; i < ARRAY_SIZE(cs->preamble_hoist); ++i) {
      if (cs->preamble_hoist[i].vs == hw_vs &&
          cs->preamble_hoist[i].root == gfx->root &&
          cs->preamble_hoist[i].out_va != 0) {
         gfx->g17p_hoisted_preamble_va = cs->preamble_hoist[i].out_va;
         return;
      }
   }

   struct hk_shader *preamble_cs = hk_shader_get_preamble_cs(dev, hw_vs);
   if (!preamble_cs)
      return;

   const size_t out_bytes =
      (size_t)hw_vs->b.info.agx3_preamble_out_size_halfs * 2u;
   struct agx_ptr out = hk_pool_alloc(cmd, out_bytes, 16);
   if (!out.cpu)
      return;
   memset(out.cpu, 0, out_bytes);

   if (!hk_dispatch_preamble_cs(cmd, preamble_cs, gfx->root, out.gpu))
      return;

   unsigned slot = cs->preamble_hoist_next++ & (ARRAY_SIZE(cs->preamble_hoist) - 1);
   cs->preamble_hoist[slot].vs = hw_vs;
   cs->preamble_hoist[slot].root = gfx->root;
   cs->preamble_hoist[slot].out_va = out.gpu;
   gfx->g17p_hoisted_preamble_va = out.gpu;
}

enum hk_g17p_bind_tail_match {
   HK_G17P_BIND_TAIL_UNKNOWN = 0,
   HK_G17P_BIND_TAIL_KNOWN_MATCH,
   /* Caller already proved prepared matches every input AND the current
    * HAL200 stream already latched the identical bind tail, fragment program,
    * and CULL word, so incremental emission elides the tail to 0 bytes. */
   HK_G17P_BIND_TAIL_ELIDED,
};

static bool
hk_agx3_publish_vertex_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             uint8_t **out_p, struct hk_shader *hw_vs,
                             uint64_t pipeline_program, struct agx_draw draw,
                             bool ordinary_draw_path,
                             enum hk_g17p_bind_tail_match tail_match,
                             bool *tail_emitted)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint8_t *out = *out_p;

   *tail_emitted = false;
   const bool hoisted_preamble = gfx->g17p_hoisted_preamble_va != 0;
   const struct agx_vdm_state_update_program_info *program =
      hk_hw_vs_vdm_state_update(hw_vs, hoisted_preamble);
   const bool pipeline_va_valid =
      pipeline_program != 0 && pipeline_program < (UINT64_C(1) << 48) &&
      (pipeline_program & UINT64_C(0x3f)) == 0;
   const enum agx_vdm_state_update_draw_path draw_path =
      agx_is_indirect(draw.b)
         ? (draw.indexed ? AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_INDEXED
                         : AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_NONINDEXED)
         : (draw.indexed ? AGX_VDM_STATE_UPDATE_DRAW_DIRECT_INDEXED
                         : AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED);
   /* The pipeline's rasterization-enabled bit selects the native vertex
    * template. TES and GS raster variants can write external memory just like
    * API vertex shaders and software XFB. Keep that program live when
    * rasterization is discarded; the independently packed PPP discard bits
    * still suppress fragments. */
   const bool rasterization_enabled = hk_native_vertex_template_enabled(
      hk_rast_discard(cmd), hw_vs->info.writes_external_memory,
      hk_g17p_xfb_vertex_side_effects(cmd, hw_vs));

   /* Every encoder input except the pipeline address, which occupies only
    * the two-word pipeline pair at bytes 8..15 (agx_vdm_state_update_pack())
    * and is packed by the same function with the same template field: a
    * draw whose other inputs match the last encoding reuses it. */
   const struct hk_g17p_vdm_update_key key = {
      .hw_vs = hw_vs,
      .draw_path = draw_path,
      .rasterization_enabled = rasterization_enabled,
      .provoking = gfx->provoking,
      .primitive_id = gfx->generate_primitive_id,
      .ordinary = ordinary_draw_path,
      .selector_valid = cs->agx3_active_context_selector_valid,
      .selector = cs->agx3_raw_active_context_selector,
      .hoisted_preamble = hoisted_preamble,
   };
   struct agx_vdm_state_update encoded;
   bool vdm_emitted = false;
   struct agx_vdm_state_vertex_pipeline_pair pair;
   const struct hk_g17p_vdm_update_key *memo = &gfx->g17p_vdm_update_memo.key;
   if (pipeline_va_valid && gfx->g17p_vdm_update_memo.valid &&
       memo->hw_vs == key.hw_vs && memo->selector == key.selector &&
       memo->draw_path == key.draw_path &&
       memo->provoking == key.provoking &&
       memo->rasterization_enabled == key.rasterization_enabled &&
       memo->primitive_id == key.primitive_id &&
       memo->ordinary == key.ordinary &&
       memo->selector_valid == key.selector_valid &&
       memo->hoisted_preamble == key.hoisted_preamble &&
       agx_vdm_state_vertex_pipeline_pair_pack(
          dev->dev.chip, pipeline_program,
          program->template_info.raw_state_load_count_18 << 3, &pair)) {
      static_assert(sizeof(pair.bytes) == 8, "pipeline pair is two words");
      const uint16_t vdm_len = gfx->g17p_vdm_update_memo.encoded.length;
      uint8_t vdm_bytes[AGX_VDM_STATE_UPDATE_LENGTH];
      memcpy(vdm_bytes, gfx->g17p_vdm_update_memo.encoded.bytes, vdm_len);
      memcpy(vdm_bytes + 8, pair.bytes, sizeof(pair.bytes));
      if (hk_cs_should_emit_agx3_vdm_vs(cs, vdm_bytes, vdm_len)) {
         memcpy(out, vdm_bytes, vdm_len);
         out += vdm_len;
         vdm_emitted = true;
      }
      goto tail;
   }

   const bool complete_program =
      pipeline_va_valid &&
      hk_agx3_vdm_live_source_layout(
         program, cs->agx3_active_context_selector_valid,
         ordinary_draw_path) ==
         AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;
   struct agx_vdm_state_update_draw_info info = {
      .source_layout = complete_program
            ? AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT
            : AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_UNSPECIFIED,
      .draw_path = draw_path,
      .rasterization_enabled = rasterization_enabled,
      /* hk already stores the actual hardware provoking vertex 0..2.
       * Apple's setter maps its API mode to this same value before
       * selecting one of the six templates. */
      .raw_provoking_selector = gfx->provoking,
      .template_info = program->template_info,
   };
   info.template_info.pipeline = pipeline_program;
   info.template_info.raw_vs_output_flag_6 = gfx->generate_primitive_id;
   info.template_info.raw_vs_output_count_1_extra =
      gfx->generate_primitive_id;
   info.template_info.raw_active_context_selector =
      cs->agx3_raw_active_context_selector;

   if (!hk_agx3_encode_vdm_state_update_draw(dev->dev.chip, &info,
                                             &encoded)) {
      const char *reason =
         !pipeline_va_valid ? "pipeline-va"
         : program->source_layout !=
              AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT
            ? "shader-layout"
         : !cs->agx3_active_context_selector_valid ? "active-context"
         : !ordinary_draw_path ? "transformed-draw"
                               : "template-fields";
      mesa_loge_once(
         "no complete AGX3 VertexProgramVariant state for %s: "
         "reason=%s pipeline=0x%" PRIx64
         " layout=%u active=%u/0x%08x ordinary=%u hw_eq_sw=%u "
         "draw=%u indexed=%u indirect=%u restart=%u raster=%u "
         "provoking=%u prim_id=%u topology=%u template="
         "%u/%u/%u/%u/%u/%u/%u/%u",
         agx_chip_name(dev->dev.chip), reason, pipeline_program,
         (unsigned)program->source_layout,
         cs->agx3_active_context_selector_valid,
         cs->agx3_raw_active_context_selector, ordinary_draw_path,
         hw_vs == hk_bound_sw_vs(gfx), (unsigned)info.draw_path, draw.indexed,
         agx_is_indirect(draw.b), draw.restart,
         info.rasterization_enabled, info.raw_provoking_selector,
         gfx->generate_primitive_id,
         (unsigned)dyn->ia.primitive_topology,
         info.template_info.raw_state_load_count_12,
         info.template_info.raw_state_load_count_18,
         info.template_info.raw_vs_output_count_0,
         info.template_info.raw_vs_output_count_2,
         info.template_info.raw_vs_output_count_1_extra,
         info.template_info.raw_vs_output_selector,
         info.template_info.raw_vs_output_flag_6,
         info.template_info.pre_hal300_flag_group_nonzero);
      vk_command_buffer_set_error(&cmd->vk,
                                  VK_ERROR_FEATURE_NOT_PRESENT);
      cs->current = out;
      return false;
   }

   /* Keep both words of the packed 48-bit vertex-pipeline pair.  The
    * Metal witness's 0x01000000/0x00004a00 pair decodes to its own
    * 0x10000128000 pipeline allocation; substituting only the second
    * word redirects Honeykrisp to an unrelated shader container.
    */

   if (hk_cs_should_emit_agx3_vdm_vs(cs, encoded.bytes, encoded.length)) {
      memcpy(out, encoded.bytes, encoded.length);
      out += encoded.length;
      vdm_emitted = true;
   }
   gfx->g17p_vdm_update_memo.key = key;
   gfx->g17p_vdm_update_memo.encoded = encoded;
   gfx->g17p_vdm_update_memo.pipeline_program = pipeline_program;
   gfx->g17p_vdm_update_memo.valid = true;

tail:
   if (unlikely(dev->frame_anatomy) && vdm_emitted) {
      cs->anatomy_vdm++;
      if (pipeline_program != cs->anatomy_last_program)
         cs->anatomy_vdm_new++;
      cs->anatomy_last_program = pipeline_program;
   }
   if (tail_match != HK_G17P_BIND_TAIL_ELIDED &&
       hk_vertex_state_has_bind_tail(dev->dev.chip)) {
      if (!hk_g17p_emit_native_bind_tail(
             cmd, cs, &out, tail_match == HK_G17P_BIND_TAIL_KNOWN_MATCH,
             agx_chip_native_agx3(dev->dev.chip), tail_emitted)) {
         mesa_loge("failed to emit native HAL200 bind tail for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk,
                                     VK_ERROR_FEATURE_NOT_PRESENT);
         cs->current = out;
         return false;
      }
   }

   *out_p = out;
   return true;
}

static inline void
hk_flush_vertex_attribs_root(struct hk_cmd_buffer *cmd,
                             const struct hk_shader *sw_vs)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   unsigned slot = 0;
   bool base_changed = false;
   bool clamp_changed = false;
   bool stride_changed = false;
   u_foreach_bit(a, sw_vs->info.vs.attribs_read) {
      uint64_t base;
      uint32_t clamp;
      uint32_t stride;
      if (dyn->vi->attributes_valid & BITFIELD_BIT(a)) {
         struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
         struct hk_addr_range vb = gfx->vb[attr.binding];
         __typeof__(gfx->vb_format_memo[0]) *memo = &gfx->vb_format_memo[slot];
         if (memo->vk_format != attr.format || !memo->interchange_align) {
            memo->vk_format = attr.format;
            memo->format = hk_format_to_pipe_format(attr.format);
            memo->interchange_align = util_format_get_blocksize(
               agx_vbo_internal_format(memo->format));
         }
         clamp = agx_calculate_vbo_clamp(
            vb.addr, memo->format, vb.range,
            dyn->vi_binding_strides[attr.binding], attr.offset, &base);
         stride =
            dyn->vi_binding_strides[attr.binding] / memo->interchange_align;
      } else {
         base = AGX_ZERO_PAGE_ADDRESS;
         clamp = 0;
         stride = 0;
      }

      base_changed |= desc->root.draw.attrib_base[slot] != base;
      clamp_changed |= desc->root.draw.attrib_clamps[slot] != clamp;
      stride_changed |= desc->root.draw.attrib_strides[slot] != stride;
      desc->root.draw.attrib_base[slot] = base;
      desc->root.draw.attrib_clamps[slot] = clamp;
      desc->root.draw.attrib_strides[slot] = stride;
      ++slot;
   }

   if (stride_changed)
      hk_root_mark_dirty(desc);
   else if (base_changed || clamp_changed)
      hk_root_mark_vb_dirty(desc, base_changed, clamp_changed);
   gfx->root_vertex_buffer_generation = gfx->vertex_buffer_generation;
}

/* Direct draws use an immutable parameter block, reused while the values
 * match. Indirect draws always retain the execution-time GPU pointer. */
static inline void
hk_flush_draw_params_and_id(struct hk_cmd_buffer *cmd,
                            const struct hk_shader *sw_vs,
                            const struct hk_linked_shader *linked_vs,
                            uint32_t draw_id, struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (linked_vs->b.uses_base_param) {
      if (agx_is_indirect(draw.b)) {
         gfx->draw_params =
            draw.b.ptr +
            (draw.indexed ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
                          : offsetof(VkDrawIndirectCommand, firstVertex));
         gfx->g17p_draw_params_host_valid = false;
      } else {
         hk_cmd_upload_draw_params(
            cmd, draw.indexed ? draw.index_bias : draw.start,
            draw.start_instance);
      }
   } else {
      gfx->draw_params = 0;
      gfx->g17p_draw_params_host_valid = false;
   }

   if (sw_vs->b.info.uses_draw_id) {
      hk_cmd_upload_draw_id(cmd, draw_id);
   } else {
      gfx->draw_id_ptr = 0;
      gfx->g17p_draw_id_host_valid = false;
   }
}

static void
hk_update_effective_fragment_pass_type(struct hk_cmd_buffer *cmd,
                                       struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];

   if (!linked_fs) {
      gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
      return;
   }

   agx_unpack(NULL, &linked_fs->b.fragment_control, FRAGMENT_CONTROL, fc);
   const uint8_t linked_pass = fc.pass_type;
   if (agx_chip_isa(dev->dev.chip) != AGX_ISA_AGX3) {
      gfx->effective_fragment_pass_type = linked_pass;
      return;
   }

   const struct hk_shader *fs = hk_bound_fs(cmd);
   if (fs && linked_fs->g17p_layout)
      fs = linked_fs->g17p_layout;
   if (fs)
      fs = hk_linked_shader_source((struct hk_shader *)fs, linked_fs);

   const bool tag_write_disable = fc.tag_write_disable;
   const bool promote_pt_for_full_quads =
      agx_chip_native_agx3(dev->dev.chip) &&
      gfx->render.tilebuffer.nr_samples == 1 && fs &&
      fs->b.info.needs_full_quads && !fs->b.info.needs_quad_derivatives;
   const uint8_t color_written =
      linked_fs->partial_mrt_opaque_eligible
         ? linked_fs->partial_mrt_written_mask
         : gfx->fast_link_fs.color_written;
   const uint8_t preserved_color_mask =
      cs->bg_live_mask | cs->user_color_written_mask;

   gfx->effective_fragment_pass_type = hk_partial_mrt_hsr_select_pass_type(
      linked_pass, linked_fs->partial_mrt_opaque_eligible, tag_write_disable,
      hk_rast_discard(cmd), cmd->in_clear_attachments,
      promote_pt_for_full_quads, color_written, preserved_color_mask,
      &cs->opaque_color_written);

   if (!hk_rast_discard(cmd) && !tag_write_disable &&
       !cmd->in_begin_rendering_clear)
      cs->user_color_written_mask |= gfx->fast_link_fs.app_color_written;
}

struct hk_agx2_vertex_state {
   struct agx_vdm_state_packed header;
   struct agx_counts_packed counts;
   struct agx_vdm_state_vertex_shader_word_1_packed shader;
   struct agx_vdm_state_vertex_outputs_packed outputs;
   struct agx_vdm_state_vertex_unknown_packed control;
   uint32_t padding;
};

static struct hk_agx2_vertex_state
hk_agx2_pack_vertex_state(struct hk_cmd_buffer *cmd, const struct hk_shader *vs)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx2_vertex_state state = {
      .counts = vs->counts,
      .outputs = vs->info.uvs.vdm,
   };
   static_assert(sizeof(state) ==
                 ALIGN_POT(AGX_VDM_STATE_LENGTH +
                           AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH +
                           AGX_VDM_STATE_VERTEX_SHADER_WORD_1_LENGTH +
                           AGX_VDM_STATE_VERTEX_OUTPUTS_LENGTH +
                           AGX_VDM_STATE_VERTEX_UNKNOWN_LENGTH, 8));

   agx_pack(&state.header, VDM_STATE, cfg) {
      cfg.vertex_shader_word_0_present = true;
      cfg.vertex_shader_word_1_present = true;
      cfg.vertex_outputs_present = true;
      cfg.vertex_unknown_present = true;
   }
   agx_pack(&state.control, VDM_STATE_VERTEX_UNKNOWN, cfg) {
      cfg.flat_shading_control = translate_vdm_vertex(gfx->provoking);
      cfg.unknown_4 = cfg.unknown_5 = hk_rast_discard(cmd);
      cfg.generate_primitive_id = gfx->generate_primitive_id;
   }
   return state;
}

static bool
hk_agx2_publish_vertex_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             uint8_t **out,
                             struct hk_agx2_vertex_state *state,
                             uint64_t program)
{
   if (unlikely(program > UINT32_MAX)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   agx_pack(&state->shader, VDM_STATE_VERTEX_SHADER_WORD_1, cfg)
      cfg.pipeline = program;

   if (hk_cs_should_emit_agx2_vdm_vs(cs, state, sizeof(*state))) {
      memcpy(*out, state, sizeof(*state));
      *out += sizeof(*state);
   }
   return true;
}

static __attribute__((noinline)) void
hk_flush_dynamic_state_slow(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            uint32_t draw_id, struct agx_draw draw,
                            bool ordinary_draw_path,
                            bool *g17p_native_bind_tail_emitted_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   struct hk_graphics_state *gfx = &cmd->state.gfx;

   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);
   bool g17p_native_ppp_handled = false;
   *g17p_native_bind_tail_emitted_out = false;

   /* The caller admits ordinary draws plus the bounded passthrough-GS XFB
    * route.  Reject every other software-transformed draw even if no state is
    * dirty, otherwise it could inherit a preceding draw's AGX3 state. */
   if (agx_chip_command_stream_generation(dev->dev.chip) !=
          AGX_CS_GENERATION_AGX2 &&
       !ordinary_draw_path) {
      mesa_loge("no grounded AGX3 VertexProgramVariant state for transformed "
                "draw path on %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* hk_ensure_cs_has_space() clears cs->g17p_bind_tail.valid across a VDM
    * chunk link so native AGX3 streams republish their VDM vertex state and
    * full HAL200 bind tail in the continuation chunk. Honor that even on a
    * clean draw so the new chunk latches a valid bind tail and re-arms
    * direct_draw_fast instead of falling back on every subsequent draw. */
   const bool need_g17p_bind_tail =
      agx_chip_native_agx3(dev->dev.chip) && !cs->g17p_bind_tail.valid;
   if (!hk_gfx_republishes_render_state(cmd) && !need_g17p_bind_tail)
      return;
   if (unlikely(dev->frame_anatomy))
      cs->anatomy_republish++;

   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   assert(cs->current + 0x1000 < cs->end && "already ensured space");
   uint8_t *out = cs->current;

   struct hk_shader *fs = hk_bound_fs(cmd);
   bool gt_dirty = IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL) ||
                   IS_SHADER_DIRTY(GEOMETRY);
   const bool native_mesh = gfx->shaders[MESA_SHADER_MESH] != NULL;
   bool vgt_dirty = IS_SHADER_DIRTY(VERTEX) || IS_SHADER_DIRTY(MESH) || gt_dirty;
   bool fs_dirty = IS_SHADER_DIRTY(FRAGMENT);
   if (native_mesh && gfx->linked[MESA_SHADER_VERTEX] != hw_vs->only_linked) {
      gfx->fast_link_vs.valid = false;
      gfx->linked[MESA_SHADER_VERTEX] = hw_vs->only_linked;
      gfx->linked_dirty |= BITFIELD_BIT(MESA_SHADER_VERTEX);
   }
   if (IS_DIRTY(CB_BLEND_CONSTANTS) &&
       memcmp(desc->root.draw.blend_constant, dyn->cb.blend_constants,
              sizeof(dyn->cb.blend_constants))) {
      static_assert(sizeof(desc->root.draw.blend_constant) ==
                       sizeof(dyn->cb.blend_constants),
                    "common size");

      memcpy(desc->root.draw.blend_constant, dyn->cb.blend_constants,
             sizeof(dyn->cb.blend_constants));
      hk_root_mark_dirty(desc);
   }

   if (IS_DIRTY(MS_SAMPLE_MASK)) {
      const uint16_t sample_mask = dyn->ms.sample_mask;
      if (desc->root.draw.api_sample_mask != sample_mask) {
         desc->root.draw.api_sample_mask = sample_mask;
         hk_root_mark_dirty(desc);
      }
   }

   /* Mesh lines read the bias from the root (hk_shader.c line_bias_root_B).
    * G16G sets it only on devices that can draw meshes, so its other devices
    * keep their root uploads. */
   if (IS_DIRTY(VP_VIEWPORTS) &&
       (agx_chip_g17p_or_m5(dev->dev.chip) ||
        (agx_chip_gen1_mesh(dev->dev.chip) &&
         dev->vk.enabled_features.meshShader))) {
      const float height = dyn->vp.viewports[0].height;
      const float bias = height != 0.0f ? 1.0f / (32.0f * height) : 0.0f;
      if (desc->root.line_y_bias != bias) {
         desc->root.line_y_bias = bias;
         hk_root_mark_dirty(desc);
      }
   }

   if (IS_DIRTY(VP_VIEWPORTS) || IS_DIRTY(VP_VIEWPORT_COUNT) ||
       IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(VP_DEPTH_CLAMP_RANGE)) {
      float clamp[2];
      hk_fs_depth_clamp_range(dyn, clamp);
      if (memcmp(desc->root.fs_depth_clamp, clamp, sizeof(clamp))) {
         memcpy(desc->root.fs_depth_clamp, clamp, sizeof(clamp));
         hk_root_mark_dirty(desc);
      }
   }

   if (IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)) {
      const float clip_z_coeff =
         dyn->vp.depth_clip_negative_one_to_one ? 0.5f : 0.0f;
      if (desc->root.clip_z_coeff != clip_z_coeff) {
         desc->root.clip_z_coeff = clip_z_coeff;
         hk_root_mark_dirty(desc);
      }
   }

   if (IS_DIRTY(RS_RASTERIZATION_STREAM)) {
      const uint16_t stream = dyn->rs.rasterization_stream;
      if (desc->root.draw.rasterization_stream != stream) {
         desc->root.draw.rasterization_stream = stream;
         hk_root_mark_dirty(desc);
      }

      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE);
   }

   if (fs_dirty || IS_DIRTY(DS_DEPTH_TEST_ENABLE) ||
       IS_DIRTY(DS_DEPTH_COMPARE_OP)) {

      const struct hk_rendering_state *render = &cmd->state.gfx.render;
      bool has_z = render->depth_att.vk_format != VK_FORMAT_UNDEFINED;
      bool z_test = has_z && dyn->ds.depth.test_enable;

      const uint16_t force_never_in_shader =
         z_test && dyn->ds.depth.compare_op == VK_COMPARE_OP_NEVER && fs &&
         fs->info.fs.writes_memory;

      if (desc->root.draw.force_never_in_shader != force_never_in_shader) {
         desc->root.draw.force_never_in_shader = force_never_in_shader;
         hk_root_mark_dirty(desc);
      }
   }

   const bool fs_may_early_reject =
      hk_g17p_fs_may_read_only_early_reject(dev, fs);
   const bool fs_stats_enabled = hk_stat_enabled(hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT));

   if (fs_dirty || IS_DIRTY(MS_ALPHA_TO_COVERAGE_ENABLE) ||
       IS_DIRTY(MS_RASTERIZATION_SAMPLES) || IS_DIRTY(MS_SAMPLE_MASK) ||
       IS_DIRTY(DS_DEPTH_TEST_ENABLE) || IS_DIRTY(DS_DEPTH_WRITE_ENABLE) ||
       IS_DIRTY(DS_DEPTH_COMPARE_OP) ||
       IS_DIRTY(DS_DEPTH_BOUNDS_TEST_ENABLE) ||
       IS_DIRTY(DS_STENCIL_TEST_ENABLE) ||
       (gfx->dirty & HK_DIRTY_OCCLUSION) || hk_root_dirty(desc)) {
      /* The main shader must not run tests if another linked part will. */
      bool nontrivial_force_early =
         fs && (fs->b.info.early_fragment_tests &&
                (fs->b.info.writes_sample_mask || fs->info.fs.writes_memory));

      bool epilog_discards =
         hk_fs_epilog_discards(fs, dyn, nontrivial_force_early);

      bool read_only_early_reject = false;
      if (fs_may_early_reject) {
         const unsigned early_reject_samples =
            MAX2(dyn->ms.rasterization_samples, 1);
         const unsigned early_reject_full_mask =
            BITFIELD_MASK(dyn->ms.rasterization_samples);
         const bool early_reject_has_api_mask =
            (dyn->ms.sample_mask & early_reject_full_mask) !=
            early_reject_full_mask;
         const bool early_reject_defer_api_mask = hk_fs_defers_api_sample_mask(
            dev, fs, early_reject_has_api_mask, nontrivial_force_early,
            hw_vs->info.cull_distance_array_size);
         const bool early_reject_prolog_discards =
            (early_reject_has_api_mask && !early_reject_defer_api_mask) ||
            hw_vs->info.cull_distance_array_size;
         read_only_early_reject = hk_g17p_read_only_early_reject(
            cmd, fs, early_reject_samples, early_reject_prolog_discards,
            fs_stats_enabled);
      }

      const uint16_t no_epilog_discard =
         !epilog_discards && !read_only_early_reject ? UINT16_MAX : 0;
      /* A main part compiled with the selector folded (AGX3 static state)
       * always tests; nothing else may then own the tests. */
      assert(!(fs && fs->info.fs.static_tests && !no_epilog_discard) &&
             "folded depth/stencil test selector disagrees with the draw");
      const uint16_t alpha_to_coverage = dyn->ms.alpha_to_coverage_enable;
      if (desc->root.draw.no_epilog_discard != no_epilog_discard ||
          desc->root.draw.alpha_to_coverage != alpha_to_coverage) {
         desc->root.draw.no_epilog_discard = no_epilog_discard;
         desc->root.draw.alpha_to_coverage = alpha_to_coverage;
         hk_root_mark_dirty(desc);
      }
   }

   /* A software vertex prolog fetches the indices itself, so its key names
    * the draw's index size (hk_fill_fast_link_key_vs()). That changes between
    * an indexed and a non-indexed draw without any state becoming dirty. */
   const struct agx_vs_prolog_key *linked_prolog = &gfx->fast_link_vs.key.prolog;
   const bool sw_index_size_changed =
      gfx->fast_link_vs.valid &&
      (linked_prolog->adjacency || !linked_prolog->hw) &&
      linked_prolog->sw_index_size_B !=
         (draw.indexed ? agx_index_size_to_B(draw.index_size) : 0);
   const bool vi_robustness_changed =
      gfx->fast_link_vs.valid && !native_mesh &&
      linked_prolog->robustness.level !=
         hk_vertex_robustness_level(dev, sw_vs, dyn->vertex_input_robustness);
   /* Nor does a vertex buffer bound at a new offset, which can make an
    * attribute unaligned (hk_vi_unaligned_slots()). */
   const bool vi_unaligned_changed =
      gfx->fast_link_vs.valid && !native_mesh &&
      dev->vk.enabled_features.legacyVertexAttributes &&
      sw_vs->info.vs.use_prolog && (gfx->dirty & HK_DIRTY_VB) &&
      hk_vi_unaligned_slots(dyn->vi, dyn->vi_binding_strides, gfx->vb,
                            sw_vs->info.vs.attribs_read) !=
         hk_prolog_unaligned_slots(linked_prolog);

   if (!native_mesh &&
       (vgt_dirty || !gfx->fast_link_vs.valid || sw_index_size_changed ||
        (sw_vs->info.vs.use_prolog &&
         (IS_DIRTY(VI) || IS_DIRTY(VI_BINDINGS_VALID) ||
          IS_DIRTY(VI_BINDING_STRIDES))) ||
        (hk_vs_link_key_uses_topology(dev) &&
         IS_DIRTY(IA_PRIMITIVE_TOPOLOGY)) ||
        vi_robustness_changed || vi_unaligned_changed ||
        hk_fast_link_vs_uvs_stale(cmd, sw_vs))) {
      struct hk_fast_link_key_vs key;
      hk_fill_fast_link_key_vs(cmd, sw_vs, hw_vs, draw.indexed,
                               draw.index_size, draw.restart, &key);

      if (!hk_update_fast_linked(cmd, sw_vs, &key)) {
         cs->current = out;
         return;
      }

   }

   if (!native_mesh && (IS_DIRTY(VI) || IS_DIRTY(VI_BINDINGS_VALID) ||
       IS_DIRTY(VI_BINDING_STRIDES) || vgt_dirty ||
       (gfx->dirty & HK_DIRTY_VB))) {
      hk_flush_vertex_attribs_root(cmd, sw_vs);
   }

   const bool fs_early_reject_dirty =
      fs_may_early_reject &&
      (IS_DIRTY(DS_DEPTH_TEST_ENABLE) || IS_DIRTY(DS_DEPTH_WRITE_ENABLE) ||
       IS_DIRTY(DS_DEPTH_COMPARE_OP) ||
       IS_DIRTY(DS_DEPTH_BOUNDS_TEST_ENABLE) ||
       IS_DIRTY(DS_STENCIL_TEST_ENABLE) ||
       (gfx->dirty & HK_DIRTY_OCCLUSION));

   if (IS_SHADER_DIRTY(FRAGMENT) || !gfx->fast_link_fs.valid ||
       (vgt_dirty && hw_vs->info.cull_distance_array_size !=
                        gfx->fast_link_fs.key.prolog.cull_distance_size) ||
       IS_DIRTY(MS_RASTERIZATION_SAMPLES) || IS_DIRTY(MS_SAMPLE_MASK) ||
       IS_DIRTY(MS_ALPHA_TO_COVERAGE_ENABLE) ||
       IS_DIRTY(MS_ALPHA_TO_ONE_ENABLE) || IS_DIRTY(CB_LOGIC_OP) ||
       IS_DIRTY(CB_LOGIC_OP_ENABLE) || IS_DIRTY(CB_WRITE_MASKS) ||
       IS_DIRTY(CB_COLOR_WRITE_ENABLES) || IS_DIRTY(CB_ATTACHMENT_COUNT) ||
       IS_DIRTY(CB_BLEND_ENABLES) || IS_DIRTY(CB_BLEND_EQUATIONS) ||
       IS_DIRTY(CB_BLEND_ADVANCED) ||
       IS_DIRTY(COLOR_ATTACHMENT_MAP) || IS_DIRTY(INPUT_ATTACHMENT_MAP) ||
       (fs && fs->local_read_nir &&
        gfx->fast_link_fs.desc_gen != desc->generation) ||
       fs_early_reject_dirty ||
       /* The only root-derived input of the fragment key is whether the
        * fragment-invocation statistic is enabled. Other root changes (a
        * descriptor bind, push constants, vertex buffers) leave the key and
        * so the linked fragment program unchanged; rebuilding it for every
        * such draw dominated root-only state changes. */
       fs_stats_enabled != gfx->fast_link_fs.key.prolog.statistics ||
       hk_fs_clear_fill_stale(cmd, cs)) {

      struct hk_fast_link_key_fs key;
      if (!hk_fill_fast_link_key_fs(cmd, fs, hw_vs, &key, true)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         cs->current = out;
         return;
      }

      if (!hk_update_fast_linked(cmd, fs, &key)) {
         cs->current = out;
         return;
      }
      gfx->fast_link_fs.app_color_written =
         gfx->linked[MESA_SHADER_FRAGMENT]->fs_color_written;
      gfx->fast_link_fs.color_written =
         gfx->fast_link_fs.app_color_written |
         agx_fs_epilog_clear_fill_mask(key.epilog.clear_fill_rt);
      gfx->fast_link_fs.bg_clear_fill_rt = cs ? cs->bg_clear_fill_rt : 0;
      gfx->fast_link_fs.reads_tib =
         fs->b.info.reads_tib ||
         gfx->linked[MESA_SHADER_FRAGMENT]->uses_local_read_tile;
      gfx->fast_link_fs.desc_gen = desc->generation;
   }
   gfx->render.color_written |= gfx->fast_link_fs.app_color_written;
   gfx->render.color_read |= gfx->fast_link_fs.reads_tib;

   hk_flush_draw_params_and_id(cmd, sw_vs, gfx->linked[MESA_SHADER_VERTEX],
                               draw_id, draw);

   bool topology_changed = false;
   if (IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || gt_dirty || vgt_dirty || IS_SHADER_DIRTY(MESH)) {
      enum mesa_prim prim = native_mesh ? hw_vs->info.mesh.prim : hk_rast_prim(cmd);
      const unsigned topology = translate_hw_primitive_topology(prim);

      topology_changed = topology != gfx->topology && IS_SHADER_DIRTY(MESH);
      gfx->topology = topology;
      gfx->object_type = translate_object_type(prim);
   }

   /* The selector depends on the topology, which binding or unbinding a
    * mesh shader changes without dirtying the IA state. */
   if (IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || IS_DIRTY(RS_PROVOKING_VERTEX) ||
       topology_changed) {
      unsigned provoking = hk_provoking_selector(dyn, gfx->topology);

      if (provoking != gfx->provoking) {
         gfx->provoking = provoking;
         gfx->dirty |= HK_DIRTY_PROVOKING;

         gfx->descriptors.root.draw.provoking = provoking;
         hk_root_mark_dirty(&gfx->descriptors);
      }
   }

   /* With attachmentless rendering, we don't know the sample count until draw
    * time, so we do a late tilebuffer fix up. But with rasterizer discard,
    * rasterization_samples might be 0.
    *
    * Note that we ignore dyn->ms.rasterization_samples when we do have a sample
    * count from an attachment. In Vulkan, these have to match anyway, but DX12
    * drivers are robust against this scenarios and vkd3d-proton will go out of
    * spec here. No reason we can't be robust here too.
    */
   if (dyn->ms.rasterization_samples && !gfx->render.tilebuffer.nr_samples) {
      agx_tilebuffer_set_samples(&gfx->render.tilebuffer,
                                 dyn->ms.rasterization_samples);

      /* The provisional attachmentless layout was admitted at begin time;
       * enforce the hardware contract again once the sample count is known.
       */
      if (agx_chip_native_agx3(dev->dev.chip) &&
          !(gfx->render.g17p_rt0_layout_supported =
               hk_agx3_g17p_rt0_tile_layout_supported(
                  &gfx->render.tilebuffer))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      cs->tib = gfx->render.tilebuffer;
   }

   if (IS_DIRTY(MS_SAMPLE_LOCATIONS) || IS_DIRTY(MS_SAMPLE_LOCATIONS_ENABLE) ||
       IS_DIRTY(MS_RASTERIZATION_SAMPLES)) {

      uint64_t ctrl;
      if (dyn->ms.sample_locations_enable) {
         ctrl = hk_pack_ppp_multisamplectrl(dyn->ms.sample_locations);
      } else {
         ctrl = hk_default_sample_positions(dyn->ms.rasterization_samples);
      }

      bool dont_commit = cmd->in_meta || dyn->ms.rasterization_samples == 0;

      if ( !cs->has_sample_locations) {
         cs->ppp_multisamplectl = ctrl;

         /* If we're in vk_meta, do not commit to the sample locations yet.
          * vk_meta doesn't care, but the app will!
          */
         cs->has_sample_locations |= !dont_commit;
      } else {
         assert(dont_commit || cs->ppp_multisamplectl == ctrl);
      }

      if (gfx->descriptors.root.draw.ppp_multisamplectl != (uint32_t)ctrl ||
          gfx->descriptors.root.ppp_multisamplectl_hi != (ctrl >> 32)) {
         gfx->descriptors.root.draw.ppp_multisamplectl = (uint32_t)ctrl;
         gfx->descriptors.root.ppp_multisamplectl_hi = ctrl >> 32;
         hk_root_mark_dirty(&gfx->descriptors);
      }
   }

   /* Link varyings before uploading tessellation state, becuase the
    * gfx->generate_primitive_id boolean needs to be plumbed.
    */
   /* Fast-link updates above may replace either object.  Never carry the
    * admission snapshot into the authoritative path: doing so was the r246
    * correctness regression and made every later consumer see stale linkage. */
   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   bool linked_vs_dirty = IS_LINKED_DIRTY(VERTEX);
   bool linked_fs_dirty = IS_LINKED_DIRTY(FRAGMENT);
   hk_update_effective_fragment_pass_type(cmd, cs);
   const bool prepared_varyings =
      agx_chip_native_agx3(dev->dev.chip) &&
      hk_g17p_prepared_bind_tail_matches(cmd, &gfx->g17p_bind_tail);
   /* Between here and the bind-tail emission below only the root can move
    * one of the tail's inputs (varyings are relinked only when this is
    * false), so the emission reuses this answer while the root is unchanged
    * instead of comparing the whole snapshot again. */
   const uint64_t prepared_varyings_root = gfx->root;

   if (!prepared_varyings &&
       ((gfx->dirty & HK_DIRTY_PROVOKING) || vgt_dirty || linked_fs_dirty)) {
      unsigned bindings = linked_fs->b.cf.nr_bindings;
      if (bindings) {
         size_t linkage_size =
            AGX_CF_BINDING_HEADER_LENGTH + (bindings * AGX_CF_BINDING_LENGTH);

         const bool native_vit = agx_chip_agx3_path(dev->dev.chip);
         struct agx_ptr t =
            hk_pool_usc_alloc(cmd, linkage_size, native_vit ? 64 : 16);
         if (!t.cpu)
            return;

         agx_link_varyings_vs_fs(
            t.cpu, &gfx->linked_varyings, hw_vs->info.uvs.user_size,
            &linked_fs->b.cf, gfx->provoking, 0, &gfx->generate_primitive_id);

         if (agx_chip_uses_shade_model_5(dev->dev.chip))
            agx_cf_bindings_select_perspective(t.cpu, &linked_fs->b.cf);

         gfx->varyings = native_vit ? t.gpu : agx_usc_addr(&dev->dev, t.gpu);
      } else {
         gfx->varyings = 0;
      }

      gfx->dirty |= HK_DIRTY_VARYINGS;
   }

   if (
       (gfx->shaders[MESA_SHADER_TESS_EVAL] ||
        gfx->shaders[MESA_SHADER_GEOMETRY] || linked_vs->sw_indexing)) {
      const uint64_t old_outputs = desc->root.draw.vertex_outputs;
      const uint64_t vertex_params = hk_upload_vertex_params(cmd, draw);
      if (desc->root.draw.vertex_params != vertex_params ||
          desc->root.draw.vertex_outputs != old_outputs) {
         desc->root.draw.vertex_params = vertex_params;
         hk_root_mark_dirty(desc);
      }
   }

   struct agx_ptr tess_args = {0};
   if (gfx->shaders[MESA_SHADER_TESS_EVAL]) {
      tess_args = hk_pool_alloc(cmd, sizeof(struct poly_tess_params), 4);
      if (gfx->descriptors.root.draw.tess_params != tess_args.gpu) {
         gfx->descriptors.root.draw.tess_params = tess_args.gpu;
         hk_root_mark_dirty(&gfx->descriptors);
      }
   }

   if (gfx->shaders[MESA_SHADER_GEOMETRY]) {
      const uint64_t geometry_params = hk_upload_geometry_params(cmd, draw);
      if (gfx->descriptors.root.draw.geometry_params != geometry_params) {
         gfx->descriptors.root.draw.geometry_params = geometry_params;
         hk_root_mark_dirty(&gfx->descriptors);
      }
   }

   /* On !layer_as_varying hardware (AGX2), fragment shaders read gl_Layer from
    * the hardware rasterizer layer (nir_load_layer_id), so do not force
    * hardware layer 0 if the bound fragment shader reads gl_Layer. */
   {
      const struct hk_shader *fs = hk_bound_fs(cmd);
      const bool fs_reads_hw_layer =
         !agx_chip_agx3_path(dev->dev.chip) && fs && fs->info.fs.reads_layer;
      const uint16_t no_attachments =
         gfx->render.no_attachments && !fs_reads_hw_layer;
      if (gfx->descriptors.root.draw.no_attachments != no_attachments) {
         gfx->descriptors.root.draw.no_attachments = no_attachments;
         hk_root_mark_dirty(&gfx->descriptors);
      }
   }

   /* Root must be uploaded after the above, which touch the root. */
   if ((agx_chip_native_or_m5(dev->dev.chip) ||
        agx_chip_command_stream_generation(dev->dev.chip) ==
           AGX_CS_GENERATION_AGX2) &&
       hk_root_upload_needs_growth(gfx->descriptors.uploaded_root_size,
                                   hk_gfx_root_descriptor_size(cmd)))
      hk_root_mark_dirty(&gfx->descriptors);
   if (hk_root_dirty(&gfx->descriptors)) {
      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   }

   /* The root owns only the stable pointer to this block.  Its contents are
    * per-draw state and must be populated even when the root itself is already
    * complete.  In particular, an indirect draw writes the GPU addresses of
    * the three execution-time grid records here; tying this fill to a root
    * re-upload leaves those addresses zero on the prepared-root path.
    *
    * Tess parameters consume the final root address, so allocate their stable
    * storage before root publication and fill it only after publication. */
   if (tess_args.cpu) {
      assert(gfx->root);
      hk_upload_tess_params(cmd, tess_args.cpu, draw);
   }

   /* Hardware dynamic state must be deferred until after the root and fast
    * linking, since it will use the root address and the linked shaders.
    */
   /* Any dirty G17P draw must publish HAL200 state. In particular, stencil,
    * depth and line-width changes do not necessarily dirty the VS or root.
    * Letting those changes fall through to hk_flush_ppp_state() emits the
    * legacy aggregate layout into an otherwise native stream. The initial
    * draw hid this because all shader state was dirty on stream creation. */
   if (agx_chip_native_agx3(dev->dev.chip) ||
      (gfx->dirty & (HK_DIRTY_PROVOKING | HK_DIRTY_VARYINGS)) ||
      IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE) || linked_vs_dirty || vgt_dirty ||
      hk_root_dirty(&gfx->descriptors) || gfx->draw_id_ptr || gfx->draw_params ||
      IS_DIRTY(RS_DEPTH_BIAS_ENABLE) || IS_DIRTY(RS_DEPTH_BIAS_FACTORS) ||
      IS_DIRTY(VP_SCISSORS) || IS_DIRTY(VP_SCISSOR_COUNT) ||
      IS_DIRTY(VP_VIEWPORTS) || IS_DIRTY(VP_VIEWPORT_COUNT) ||
      IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
      IS_DIRTY(RS_DEPTH_CLIP_ENABLE) || IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) ||
      IS_DIRTY(VP_DEPTH_CLAMP_RANGE)) {

      /* TODO: Do less often? */
      hk_reserve_scratch(cmd, cs, hw_vs);

      struct hk_linked_shader *linked_hw_vs =
         hk_linked_hw_vs(cmd, hw_vs, sw_vs, linked_vs);
      if (!linked_hw_vs) {
         cs->current = out;
         return;
      }
      if (!native_mesh)
         hk_maybe_hoist_vertex_preamble(cmd, cs, hw_vs, sw_vs, linked_vs);
      const uint64_t pipeline_program = native_mesh
         ? hk_upload_native_mesh_program(cmd, hw_vs, linked_hw_vs, false, false)
         : hk_upload_usc_words(cmd, hw_vs, linked_hw_vs);
      if (native_mesh) {
         bool task;
         struct hk_shader *object = hk_native_mesh_object(gfx, &task);
         const uint64_t object_program = hk_upload_native_mesh_program(
            cmd, object, object->only_linked, true, task);
         uint32_t mesh_dimensions[3] = {hw_vs->b.info.workgroup_size[0],
            hw_vs->b.info.workgroup_size[1],hw_vs->b.info.workgroup_size[2]};
         uint32_t mesh_threadgroup;
         if (!agx_vdm_mesh_threadgroup_pack(mesh_dimensions,&mesh_threadgroup)) {
            vk_command_buffer_set_error(&cmd->vk,VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         if (agx_chip_gen1_mesh(dev->dev.chip) &&
             (!hw_vs->info.mesh.max_vertices ||
              hw_vs->info.mesh.max_vertices > 256 ||
              !hw_vs->info.mesh.max_primitives ||
              hw_vs->info.mesh.max_primitives > 256 ||
              hw_vs->b.info.local_size > 32768 ||
              hw_vs->b.info.has_preamble || object->b.info.has_preamble)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         struct agx_vdm_mesh_state_info state = {
            


            .raw_prefix = {agx_chip_gen1_mesh(dev->dev.chip)
                           ? hw_vs->info.uvs.size |
                             ((hw_vs->info.uvs.size + 1) << 8)
                           : 0x500u|hw_vs->info.uvs.size,
                           agx_chip_gen1_mesh(dev->dev.chip)
                              ? 0x30 |
                                (hw_vs->info.mesh.primitive_stride_B ? 0x80 : 0)
                              : 0, 0, 0},
            .object_pipeline = object_program,
            .mesh_pipeline = pipeline_program,
            .raw_object_template = 0,
            

            .raw_mesh_template = 0x40,
            



            .raw_tail = {0,
               agx_chip_gen1_mesh(dev->dev.chip)
                  ? ((hw_vs->info.mesh.max_primitives - 1) & 0x1ff) |
                    (((hw_vs->info.mesh.max_primitives - 1) >> 4) << 16)
                  : 1,
               mesh_threadgroup,
               agx_chip_gen1_mesh(dev->dev.chip)
                  ? DIV_ROUND_UP(hw_vs->info.mesh.primitive_stride_B *
                                 hw_vs->info.mesh.max_primitives, 4) : 0,
               0},
         };
         /* G17P replays views rather than amplifying them in hardware. Its
          * ordinary mesh output extent uses the same encoding as G17S.
          * Threadgroup memory is allocated separately by the shader program.
          */
         if ((agx_chip_gen1_mesh(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip))) {
            if (!agx_vdm_m5_mesh_set_output_limits(
                   &state, hw_vs->info.mesh.max_vertices,
                   hw_vs->info.mesh.max_primitives, hw_vs->info.uvs.size)) {
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
         }
         if (agx_chip_g17_m5(dev->dev.chip)) {
            /* Native object->mesh kicks with task mesh storage bound size
             * tail[0] in 1 KiB payload slot units to cover the optional 16 B
             * child-grid record plus the task payload. Payload-free task kicks
             * without task mesh storage keep the mesh-only value. */
            if (task && hk_m5_task_record(dev->dev.params.features)) {
               if (!agx_vdm_m5_mesh_set_task_payload(
                      &state, object->info.mesh.payload_size_B)) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_FEATURE_NOT_PRESENT);
                  return;
               }
            }
         }
         if (!agx_vdm_mesh_state_pack(dev->dev.chip, &state, out)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         out += AGX_VDM_MESH_STATE_LENGTH;
         hk_cs_invalidate_vdm_vertex_state(cs);
         if (agx_chip_gen1_mesh(dev->dev.chip)) {
            bool mesh_tail_emitted = false;
            if (!hk_g17p_emit_native_bind_tail(cmd, cs, &out, false, false,
                                               &mesh_tail_emitted)) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               cs->current = out;
               return;
            }
            g17p_native_ppp_handled = true;
            *g17p_native_bind_tail_emitted_out = mesh_tail_emitted;
         }
      } else switch (agx_chip_command_stream_generation(dev->dev.chip)) {
      case AGX_CS_GENERATION_AGX2: {
         struct hk_agx2_vertex_state state = hk_agx2_pack_vertex_state(cmd, hw_vs);
         if (!hk_agx2_publish_vertex_state(cmd, cs, &out, &state, pipeline_program)) {
            cs->current = out;
            return;
         }
         break;
      }

      case AGX_CS_GENERATION_G15:
      case AGX_CS_GENERATION_HAL200:
      case AGX_CS_GENERATION_HAL300: {
         bool tail_emitted = false;
         if (!hk_agx3_publish_vertex_state(
                cmd, cs, &out, hw_vs, pipeline_program, draw,
                ordinary_draw_path,
                (prepared_varyings && gfx->root == prepared_varyings_root)
                   ? HK_G17P_BIND_TAIL_KNOWN_MATCH
                   : HK_G17P_BIND_TAIL_UNKNOWN,
                &tail_emitted))
            return;
         *g17p_native_bind_tail_emitted_out =
            hk_vertex_state_bind_tail(dev->dev.chip, tail_emitted);
         if (agx_chip_native_agx3(dev->dev.chip))
            g17p_native_ppp_handled = true;
         break;
      }

      default:
         mesa_loge("unknown command-stream generation for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cmd->vk,
                                     VK_ERROR_FEATURE_NOT_PRESENT);
         cs->current = out;
         return;
      }
   }

   /* A pure cull/winding update needs new immutable fragment state, but
    * leaves the vertex program and its VDM state unchanged. */
   if (agx_chip_native_agx3(dev->dev.chip) && !g17p_native_ppp_handled &&
       (IS_DIRTY(RS_CULL_MODE) || IS_DIRTY(RS_FRONT_FACE))) {
      bool cull_tail_emitted = false;
      if (!hk_g17p_emit_native_bind_tail(cmd, cs, &out, false, false,
                                         &cull_tail_emitted)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         cs->current = out;
         return;
      }
      g17p_native_ppp_handled = true;
      *g17p_native_bind_tail_emitted_out = cull_tail_emitted;
   }

   if (!g17p_native_ppp_handled && IS_DIRTY(RS_DEPTH_BIAS_FACTORS)) {
      bool exact = dyn->rs.depth_bias.exact;
      bool force_unorm =
         dyn->rs.depth_bias.representation ==
         VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;

      const float slope_scale = dyn->rs.depth_bias.slope_factor;
      const float clamp = dyn->rs.depth_bias.clamp;
      const float depth_bias =
         dyn->rs.depth_bias.constant_factor /
         hk_depth_bias_factor(render->depth_att.vk_format, exact, force_unorm);
      uint8_t record[AGX_DEPTH_BIAS_LENGTH];

      static_assert(AGX_DEPTH_BIAS_LENGTH ==
                    AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH);
      if (agx_chip_command_stream_generation(dev->dev.chip) ==
          AGX_CS_GENERATION_HAL300) {
         const struct agx_ppp_hal300_depth_bias_record_fields fields = {
            .depth_bias_raw = fui(depth_bias),
            .slope_scale_raw = fui(slope_scale),
            .clamp_raw = fui(clamp),
         };
         struct agx_ppp_hal300_depth_bias_record exact_record;
         if (!agx_ppp_hal300_depth_bias_record_pack(
                dev->dev.chip, &fields, &exact_record)) {
            mesa_loge("no grounded HAL300 depth-bias record for %s",
                      agx_chip_name(dev->dev.chip));
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            cs->current = out;
            return;
         }
         memcpy(record, exact_record.bytes, exact_record.length);
      } else {
         agx_pack(record, DEPTH_BIAS, cfg) {
            cfg.depth_bias = depth_bias;
            cfg.slope_scale = slope_scale;
            cfg.clamp = clamp;
         }
      }

      void *ptr =
         util_dynarray_grow_bytes(&cs->depth_bias, 1, sizeof(record));
      memcpy(ptr, record, sizeof(record));
   }

   /* Hardware viewport/scissor state is entangled with depth bias. */
   if (!g17p_native_ppp_handled &&
       (IS_DIRTY(RS_DEPTH_BIAS_FACTORS) || IS_DIRTY(VP_SCISSORS) ||
       IS_DIRTY(VP_SCISSOR_COUNT) || IS_DIRTY(VP_VIEWPORTS) ||
       IS_DIRTY(VP_VIEWPORT_COUNT) ||
       IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
       IS_DIRTY(RS_DEPTH_CLIP_ENABLE) || IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) ||
       IS_DIRTY(VP_DEPTH_CLAMP_RANGE))) {

      hk_flush_vp_state(cmd, cs, &out);
      if (vk_command_buffer_has_error(&cmd->vk)) {
         cs->current = out;
         return;
      }
   }

   if (!g17p_native_ppp_handled)
      hk_flush_ppp_state(cmd, cs, &out);

   cs->current = out;

   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   vk_dynamic_graphics_state_clear_dirty(dyn);
   gfx->shaders_dirty = 0;
   gfx->linked_dirty = 0;
   gfx->dirty = 0;
   hk_root_mark_clean(&gfx->descriptors);

}

static inline bool
hk_dyn_only_cull_dirty(const struct vk_dynamic_graphics_state *dyn)
{
   for (unsigned i = 0; i < ARRAY_SIZE(dyn->dirty); ++i) {
      BITSET_WORD w = dyn->dirty[i];
      if (i == BITSET_BITWORD(MESA_VK_DYNAMIC_RS_CULL_MODE))
         w &= ~BITSET_BIT(MESA_VK_DYNAMIC_RS_CULL_MODE);
      if (i == BITSET_BITWORD(MESA_VK_DYNAMIC_RS_FRONT_FACE))
         w &= ~BITSET_BIT(MESA_VK_DYNAMIC_RS_FRONT_FACE);
      if (w)
         return false;
   }
   return true;
}

/* Guarded fast draw flush for native AGX3 (G15 / G16G / G17P) streams when
 * only descriptors, push constants, vertex buffers, draw parameters, draw IDs,
 * or (on HAL200) cull/front-face state moved since the last draw in this
 * render stream. Everything else falls back to hk_flush_dynamic_state_slow(). */
static __attribute__((hot)) bool
hk_g17p_flush_dynamic_state_fast(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 uint32_t draw_id, struct agx_draw draw,
                                 bool ordinary_draw_path,
                                 bool *g17p_native_bind_tail_emitted_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   const bool is_native_agx3 = agx_chip_native_agx3(dev->dev.chip);
   if (!is_native_agx3 || !ordinary_draw_path ||
       (gfx->g17p_hoist_preamble_requested && !gfx->g17p_hoisted_preamble_va))
      return false;

   const bool any_dyn_dirty = vk_dynamic_graphics_state_any_dirty(dyn);
   if ((unlikely(any_dyn_dirty) && !hk_dyn_only_cull_dirty(dyn)) ||
       gfx->shaders_dirty || gfx->linked_dirty || (gfx->dirty & ~HK_DIRTY_VB))
      return false;

   if (!gfx->fast_link_vs.valid || !gfx->fast_link_fs.valid ||
       !gfx->fast_link_vs.key.prolog.hw ||
       gfx->fast_link_vs.key.prolog.adjacency ||
       gfx->shaders[MESA_SHADER_MESH] || gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_TESS_CTRL])
      return false;

   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   if (!linked_vs || !linked_fs || linked_vs->sw_indexing)
      return false;

   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);
   struct hk_shader *fs = hk_bound_fs(cmd);
   if (!hw_vs || !sw_vs || !fs || hw_vs != sw_vs)
      return false;

   /* A vertex buffer bound at a new offset can make an attribute unaligned
    * (or aligned again) without any dynamic state becoming dirty. The VS
    * prolog then needs relinking, which only the slow path does. */
   if (unlikely((gfx->dirty & HK_DIRTY_VB) &&
                dev->vk.enabled_features.legacyVertexAttributes &&
                sw_vs->info.vs.use_prolog) &&
       hk_vi_unaligned_slots(dyn->vi, dyn->vi_binding_strides, gfx->vb,
                             sw_vs->info.vs.attribs_read) !=
          hk_prolog_unaligned_slots(&gfx->fast_link_vs.key.prolog))
      return false;

   if (linked_fs->g17p_layout)
      fs = linked_fs->g17p_layout;
   fs = hk_linked_shader_source(fs, linked_fs);

   struct hk_descriptor_state *desc = &gfx->descriptors;
   if (desc->root.draw.pipeline_stats_flags ||
       gfx->fast_link_fs.key.prolog.statistics)
      return false;

   struct hk_g17p_prepared_bind_tail *prepared = &gfx->g17p_bind_tail;
   const uint8_t viewport_count = MAX2(dyn->vp.viewport_count, 1);
   const bool dyn_gen_match = prepared->dynamic_generation == dyn->generation;
   if (!cs->g17p_bind_tail.valid || !gfx->g17p_bind_tail_memo.valid ||
       cs->g17p_bind_tail.state_compact !=
          gfx->g17p_bind_tail_memo.state_compact ||
       cs->scissor.size != cs->g17p_bind_tail.scissor_size ||
       cs->depth_bias.size != cs->g17p_bind_tail.depth_bias_size ||
       cs->g17p_bind_tail.viewport_count != viewport_count ||
       gfx->g17p_bind_tail_memo.hw_vs != hw_vs ||
       gfx->g17p_bind_tail_memo.fs != fs ||
       (unlikely(!dyn_gen_match) &&
        !hk_g17p_bind_tail_dyn_matches_slow(dyn, &gfx->g17p_bind_tail_dyn,
                                            true)) ||
       prepared->in_meta != cmd->in_meta ||
       prepared->linked_vs != linked_vs ||
       prepared->linked_fs != linked_fs ||
       prepared->render_samples != gfx->render.tilebuffer.nr_samples ||
       prepared->render_color_count != gfx->render.color_att_count ||
       prepared->render_view_mask != gfx->render.view_mask)
      return false;

   uint32_t new_cull_word = cs->g17p_bind_tail.cull_word;
   bool cull_changed = false;
   bool cull_matches_prepared =
      prepared->cull_word == cs->g17p_bind_tail.cull_word;
   if (unlikely(any_dyn_dirty || !dyn_gen_match || !cull_matches_prepared)) {
      if (any_dyn_dirty ||
          gfx->g17p_bind_tail_dyn.cull_mode != dyn->rs.cull_mode ||
          gfx->g17p_bind_tail_dyn.front_face != dyn->rs.front_face ||
          !cull_matches_prepared) {
         if (!agx_ppp_hal200_cull_mode_pack(
                dev->dev.chip, dyn->rs.cull_mode, hk_g17p_front_face_ccw(cmd),
                gfx->g17p_bind_tail_memo.cull_word, &new_cull_word))
            return false;
         cull_changed = new_cull_word != cs->g17p_bind_tail.cull_word;
         cull_matches_prepared =
            !cull_changed &&
            gfx->g17p_bind_tail_dyn.cull_mode == dyn->rs.cull_mode &&
            gfx->g17p_bind_tail_dyn.front_face == dyn->rs.front_face &&
            prepared->cull_word == cs->g17p_bind_tail.cull_word;
         if (cull_matches_prepared)
            prepared->dynamic_generation = dyn->generation;
      } else {
         prepared->dynamic_generation = dyn->generation;
      }
   }

   const size_t gfx_root_size = hk_gfx_root_size_from_stages(
      hw_vs->root_descriptor_size, true, hk_bound_fs(cmd)->root_descriptor_size,
      sizeof(struct hk_root_descriptor_table));
   const bool root_needs_growth =
      hk_root_upload_needs_growth(desc->uploaded_root_size, gfx_root_size);

   if (!hk_root_dirty(desc) &&
       agx_chip_native_or_m5(dev->dev.chip) &&
       root_needs_growth)
      return false;

   if (hk_fast_link_vs_uvs_stale(cmd, sw_vs))
      return false;

   *g17p_native_bind_tail_emitted_out = false;

   /* When only push constants, dynamic buffer offsets, and/or VB attrib
    * bases/clamps changed since the root was uploaded, and the fragment
    * program (which keeps following the uploaded root) cannot observe any of
    * those dirty bytes, the vertex program can be launched over narrow copies
    * or patched buffer VAs while keeping gfx->root and the HAL200 bind tail
    * intact (hk_agx3_try_push_only_vs_program()). Once it has been, a draw
    * that changes nothing keeps that launch as a clean root would keep its
    * own. */
   const bool vs_preamble_bypass_ok =
      !hw_vs->b.info.has_preamble ||
      (hw_vs->b.info.agx3_root_uniform_usage_valid &&
       !hw_vs->b.info.agx3_preamble_uses_root_uniform &&
       !gfx->g17p_hoisted_preamble_va);
   const bool bypass_draw_ok = !agx_is_indirect(draw.b) &&
                               vs_preamble_bypass_ok &&
                               !root_needs_growth;
   const bool fs_ignores_dirty =
      bypass_draw_ok && hk_root_bypass_dirty(desc) &&
      hk_root_reads_ignore_dirty(fs->info.agx3_root_reads,
                                 fs->info.agx3_dynbuf_reads,
                                 fs->info.agx3_push_read_dwords, desc);

   const bool republishes_base_param =
      sw_vs->b.info.uses_base_param || linked_vs->b.uses_base_param;
   const bool uses_draw_id = sw_vs->b.info.uses_draw_id;
   if (!gfx->dirty && hk_root_launch_current(desc, fs_ignores_dirty) &&
       !republishes_base_param && !uses_draw_id) {
      if (unlikely(cull_changed)) {
         assert(cs->current + 0x1000 < cs->end && "already ensured space");
         uint8_t *out = cs->current;
         if (!hk_g17p_emit_cull_ppp_update(cmd, cs, &out, new_cull_word))
            return false;
         cs->current = out;
      }
      if (unlikely(any_dyn_dirty || cull_changed)) {
         gfx->g17p_bind_tail_dyn.cull_mode = dyn->rs.cull_mode;
         gfx->g17p_bind_tail_dyn.front_face = dyn->rs.front_face;
         prepared->cull_word = new_cull_word;
         prepared->dynamic_generation = dyn->generation;
         prepared->fs_record_in_tail_valid =
            prepared->valid &&
            prepared->fragment_program ==
               gfx->g17p_bind_tail_memo.fs_fields.stage_program &&
            new_cull_word == gfx->g17p_bind_tail_memo.cull_word;
         if (any_dyn_dirty)
            vk_dynamic_graphics_state_clear_dirty(dyn);
      }
      return true;
   }

   if (unlikely(dev->frame_anatomy))
      cs->anatomy_republish++;

   const bool vb_dirty = (gfx->dirty & HK_DIRTY_VB) != 0;
   if (unlikely(vb_dirty))
      hk_flush_vertex_attribs_root(cmd, sw_vs);

   gfx->render.color_written |= gfx->fast_link_fs.color_written;
   gfx->render.color_read |= gfx->fast_link_fs.reads_tib;

   hk_flush_draw_params_and_id(cmd, sw_vs, linked_vs, draw_id, draw);

   /* hk_flush_vertex_attribs_root() may have marked VB base/clamp dirty (or
    * HK_ROOT_DIRTY_OTHER if strides changed) since fs_ignores_dirty was
    * decided. The root stays dirty after a bypassed launch, so the next draw
    * that needs all of it, through any path, uploads it. */
   const bool try_bypass =
      unlikely(vb_dirty)
         ? (bypass_draw_ok && hk_root_bypass_dirty(desc) &&
            hk_root_reads_ignore_dirty(fs->info.agx3_root_reads,
                                       fs->info.agx3_dynbuf_reads,
                                       fs->info.agx3_push_read_dwords, desc))
         : fs_ignores_dirty;
   uint64_t pipeline_program = 0;
   if (try_bypass)
      pipeline_program =
         hk_agx3_try_push_only_vs_program(cmd, hw_vs, linked_vs);
   const bool root_bypass = pipeline_program != 0;

   if (!root_bypass && hk_root_dirty(desc)) {
      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   }

   assert(cs->current + 0x1000 < cs->end && "already ensured space");
   uint8_t *out = cs->current;

   hk_reserve_scratch(cmd, cs, hw_vs);
   if (!root_bypass)
      pipeline_program = hk_upload_usc_words(cmd, hw_vs, linked_vs);

   const bool desc_gen_match =
      root_bypass
         ? prepared->non_dynbuf_descriptor_generation ==
              desc->non_dynbuf_generation
         : prepared->descriptor_generation == desc->generation;
   const bool vb_gen_match =
      prepared->vertex_buffer_generation == gfx->vertex_buffer_generation ||
      (root_bypass &&
       !(fs->info.agx3_root_reads &
         (HK_ROOT_READS_ADDRESS | HK_ROOT_READS_VERTEX_INPUT)));
   const bool tail_known_match =
      cull_matches_prepared && prepared->valid && desc_gen_match &&
      vb_gen_match && prepared->root == gfx->root &&
      prepared->fragment_dma_set_base ==
         hk_g17p_dma_set_base_from_index(cmd, prepared->fragment_dma_set_index);
#if defined(MESA_DEBUG) && MESA_DEBUG
   assert(!tail_known_match ||
          hk_g17p_prepared_bind_tail_matches_impl(cmd, prepared, !root_bypass));
#endif
   const enum hk_g17p_bind_tail_match tail_match =
      (is_native_agx3 && tail_known_match &&
       prepared->fragment_program == cs->g17p_bind_tail.fs_program &&
       prepared->cull_word == cs->g17p_bind_tail.cull_word)
         ? HK_G17P_BIND_TAIL_ELIDED
         : (tail_known_match ? HK_G17P_BIND_TAIL_KNOWN_MATCH
                             : HK_G17P_BIND_TAIL_UNKNOWN);

   bool tail_emitted = false;
   if (!hk_agx3_publish_vertex_state(cmd, cs, &out, hw_vs, pipeline_program,
                                     draw, true, tail_match, &tail_emitted))
      return true;
   *g17p_native_bind_tail_emitted_out =
      hk_vertex_state_bind_tail(dev->dev.chip, tail_emitted);

   cs->current = out;
   if (vk_command_buffer_has_error(&cmd->vk))
      return true;

   if (unlikely(any_dyn_dirty))
      vk_dynamic_graphics_state_clear_dirty(dyn);
   gfx->dirty = 0;
   if (root_bypass)
      hk_root_mark_bypass_launched(desc);
   else
      hk_root_mark_clean(desc);
   return true;
}

/* Consecutive hardware draws may only change the graphics root. Their linked
 * shaders and fixed-function state are already published in this stream. */
static bool
hk_agx2_flush_root(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                   bool ordinary_draw_path, uint32_t draw_id,
                   struct agx_draw draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   if (!hk_root_dirty(desc) || !ordinary_draw_path || !gfx->root || cmd->in_meta ||
       agx_is_indirect(draw.b) ||
       agx_chip_command_stream_generation(dev->dev.chip) !=
          AGX_CS_GENERATION_AGX2 ||
       gfx->dirty || gfx->shaders_dirty || gfx->linked_dirty ||
       vk_dynamic_graphics_state_any_dirty(dyn) || dev->frame_anatomy ||
       (dyn->ms.rasterization_samples && !gfx->render.tilebuffer.nr_samples))
      return false;

   if (!gfx->shaders[MESA_SHADER_VERTEX] || gfx->shaders[MESA_SHADER_MESH] ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] || gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY])
      return false;

   struct hk_shader *vs = hk_bound_hw_vs(gfx);
   struct hk_shader *fs = hk_bound_fs(cmd);
   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   if (!fs || !linked_vs || !linked_fs || fs->local_read_nir ||
       !gfx->fast_link_vs.valid || !gfx->fast_link_fs.valid ||
       !gfx->fast_link_vs.key.prolog.hw || gfx->fast_link_vs.key.prolog.adjacency ||
       linked_vs->sw_indexing || hk_fast_link_vs_uvs_stale(cmd, vs) ||
       gfx->fast_link_vs.key.prolog.robustness.level !=
          hk_vertex_robustness_level(dev, vs, dyn->vertex_input_robustness) ||
       hk_stat_enabled(hk_pipeline_stat_addr(
          cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT)) !=
          gfx->fast_link_fs.key.prolog.statistics ||
       hk_fs_clear_fill_stale(cmd, cs))
      return false;

   gfx->render.color_written |= gfx->fast_link_fs.app_color_written;
   gfx->render.color_read |= gfx->fast_link_fs.reads_tib;
   hk_flush_draw_params_and_id(cmd, vs, linked_vs, draw_id, draw);
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   if (!gfx->root)
      return true;

   hk_reserve_scratch(cmd, cs, vs);
   uint64_t program = hk_upload_usc_words(cmd, vs, linked_vs);
   if (vk_command_buffer_has_error(&cmd->vk))
      return true;

   uint8_t *out = cs->current;
   struct hk_agx2_vertex_state state = hk_agx2_pack_vertex_state(cmd, vs);
   if (!hk_agx2_publish_vertex_state(cmd, cs, &out, &state, program))
      return true;
   hk_flush_ppp_state(cmd, cs, &out);
   cs->current = out;
   if (!vk_command_buffer_has_error(&cmd->vk))
      hk_root_mark_clean(desc);
   return true;
}

static __attribute__((hot)) void
hk_flush_dynamic_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       uint32_t draw_id, struct agx_draw draw,
                       bool ordinary_draw_path,
                       bool *g17p_native_bind_tail_emitted_out)
{
   if (hk_agx2_flush_root(cmd, cs, ordinary_draw_path, draw_id, draw)) {
      *g17p_native_bind_tail_emitted_out = false;
      return;
   }

   if (hk_g17p_flush_dynamic_state_fast(cmd, cs, draw_id, draw,
                                        ordinary_draw_path,
                                        g17p_native_bind_tail_emitted_out))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   if (likely(hk_root_only_flush_supported(dev->dev.chip, cs) &&
              ordinary_draw_path && !dev->frame_anatomy &&
              !vk_dynamic_graphics_state_any_dirty(dyn) &&
              !(gfx->dirty & ~HK_DIRTY_VB) &&
              !gfx->shaders_dirty && !gfx->linked_dirty &&
              !gfx->shaders[MESA_SHADER_TESS_EVAL] &&
              !gfx->shaders[MESA_SHADER_GEOMETRY] &&
              !gfx->shaders[MESA_SHADER_MESH] &&
              gfx->fast_link_vs.valid && gfx->fast_link_fs.valid &&
              gfx->fast_link_vs.key.prolog.hw &&
              !gfx->fast_link_vs.key.prolog.adjacency &&
              !(dyn->ms.rasterization_samples &&
                !gfx->render.tilebuffer.nr_samples) &&
              gfx->linked[MESA_SHADER_VERTEX] &&
              !gfx->linked[MESA_SHADER_VERTEX]->sw_indexing &&
              gfx->linked[MESA_SHADER_FRAGMENT])) {
      *g17p_native_bind_tail_emitted_out = false;
      struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
      struct hk_shader *fs = hk_bound_fs(cmd);
      struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
      struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
      struct hk_shader *fs_src = hk_linked_shader_source(fs, linked_fs);
      struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);

      /* A vertex program that reads the draw parameters (base vertex or
       * instance) or the draw index takes them through its uniform loader,
       * so it is relaunched for every draw. The root and the fragment
       * program stay as they are when nothing they read changed. Indirect
       * draws read the parameters from the indirect buffer and keep the
       * general path. */
      const bool vs_draw_params =
         linked_vs->b.uses_base_param || hw_vs->b.info.uses_draw_id;
      const bool launch_here =
         (!vs_draw_params || (!agx_is_indirect(draw.b) && sw_vs == hw_vs)) &&
         !fs_src->info.agx3_gen1_fragment_rq;

      /* Vertex buffers bound at new addresses change only the attribute
       * bases and clamps in the root (or the strides, which dirty the whole
       * root), unless an attribute becomes unaligned and the prolog has to
       * be relinked, which only the general path does. */
      const bool vb_dirty = (gfx->dirty & HK_DIRTY_VB) != 0;
      const bool vb_admit =
         !vb_dirty ||
         (launch_here && sw_vs == hw_vs &&
          !(dev->vk.enabled_features.legacyVertexAttributes &&
            sw_vs->info.vs.use_prolog &&
            hk_vi_unaligned_slots(dyn->vi, dyn->vi_binding_strides, gfx->vb,
                                  sw_vs->info.vs.attribs_read) !=
               hk_prolog_unaligned_slots(&gfx->fast_link_vs.key.prolog)));

      if (vb_admit && !hk_fast_link_vs_uvs_stale(cmd, hw_vs) &&
          hk_stat_enabled(hk_pipeline_stat_addr(
             cmd,
             VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT)) ==
             gfx->fast_link_fs.key.prolog.statistics) {
         struct hk_descriptor_state *desc = &gfx->descriptors;
         if (vb_dirty) {
            hk_flush_vertex_attribs_root(cmd, sw_vs);
            gfx->dirty &= ~HK_DIRTY_VB;
         }
         const bool vs_preamble_bypass_ok =
            !hw_vs->b.info.has_preamble ||
            (hw_vs->b.info.agx3_root_uniform_usage_valid &&
             !hw_vs->b.info.agx3_preamble_uses_root_uniform &&
             !gfx->g17p_hoisted_preamble_va);
         const bool bypass_launch_fits =
            hk_root_bypass_dirty(desc) && !agx_is_indirect(draw.b) &&
            vs_preamble_bypass_ok &&
            hk_root_reads_ignore_dirty(fs_src->info.agx3_root_reads,
                                       fs_src->info.agx3_dynbuf_reads,
                                       fs_src->info.agx3_push_read_dwords,
                                       desc) &&
            !hk_root_upload_needs_growth(
               desc->uploaded_root_size,
               hk_gfx_root_size_from_stages(
                  hw_vs->root_descriptor_size, true, fs->root_descriptor_size,
                  sizeof(struct hk_root_descriptor_table)));

         if (hk_root_launch_current(desc, bypass_launch_fits) &&
             !vs_draw_params)
            return;

         if (launch_here) {
            /* hk_flush_gfx_state() reserves HK_GFX_DRAW_RESERVATION (0x2000)
             * bytes via hk_ensure_cs_has_space() before calling us, matching
             * hk_flush_dynamic_state_slow(). */
            assert(cs->current + 0x1000 < cs->end &&
                   "HK_GFX_DRAW_RESERVATION already ensured space");
            gfx->render.color_written |= gfx->fast_link_fs.color_written;
            gfx->render.color_read |= gfx->fast_link_fs.reads_tib;

            if (vs_draw_params)
               hk_flush_draw_params_and_id(cmd, sw_vs, linked_vs, draw_id,
                                           draw);

            uint64_t pipeline_program = 0;
            if (bypass_launch_fits)
               pipeline_program =
                  hk_agx3_try_push_only_vs_program(cmd, hw_vs, linked_vs);
            const bool root_bypass = pipeline_program != 0;

            const uint64_t prev_fs_root = gfx->fs_root;
            if (!root_bypass) {
               if (hk_root_dirty(desc)) {
                  gfx->root = hk_cmd_buffer_upload_root(
                     cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
                  if (unlikely(!gfx->root))
                     return;
               }
               pipeline_program = hk_upload_usc_words(cmd, hw_vs, linked_vs);
            }

            uint8_t *out = cs->current;
            if (unlikely(vk_command_buffer_has_error(&cmd->vk))) {
               cs->current = out;
               return;
            }

            bool tail_emitted = false;
            if (unlikely(!hk_agx3_publish_vertex_state(
                   cmd, cs, &out, hw_vs, pipeline_program, draw, true,
                   HK_G17P_BIND_TAIL_UNKNOWN, &tail_emitted)))
               return;
            *g17p_native_bind_tail_emitted_out =
               hk_vertex_state_bind_tail(dev->dev.chip, tail_emitted);

            if (!root_bypass) {
               const bool verify = unlikely(dev->dev.debug & AGX_DBG_VERIFY);
               const bool use_shadow =
                  verify || !gfx->root_cpu_cached || !gfx->fs_root_cpu_cached;
               const uint64_t fs_root = hk_agx3_fragment_root_select(
                  gfx, fs_src->info.agx3_root_reads,
                  fs_src->info.agx3_dynbuf_reads, fs_src->root_descriptor_size,
                  true, use_shadow);
               if (fs_root != prev_fs_root) {
                  const uint64_t fragment_program =
                     hk_upload_usc_words(cmd, fs, linked_fs);
                  if (unlikely(vk_command_buffer_has_error(&cmd->vk))) {
                     cs->current = out;
                     return;
                  }
                  if (fragment_program != cs->m5_ppp_emitted.fragment_program &&
                      unlikely(!hk_m5_emit_ppp_fragment_program(
                         cmd, cs, &out, fragment_program))) {
                     cs->current = out;
                     return;
                  }
               }
            }

            cs->current = out;
            if (root_bypass)
               hk_root_mark_bypass_launched(desc);
            else
               hk_root_mark_clean(desc);
            return;
         }
      }
   }

   hk_flush_dynamic_state_slow(
      cmd, cs, draw_id, draw, ordinary_draw_path,
      g17p_native_bind_tail_emitted_out);
}

/* Whether a GPU-rewritten draw that turns out empty (a zero count, or a
 * record predicated off by an indirect count) has somewhere to continue.
 * The G17P and HAL300 record families replace such a draw with a stream link
 * (agx_vdm_draw_robust_index), whose target hk_emit_robust_index() computes
 * for every AGX3 path chip (native AGX3, M5, and G18G). */
static bool
hk_robust_index_has_empty_continuation(const struct hk_device *dev)
{
   const enum agx_chip records =
      agx_vdm_index_list_record_chip(agx_chip_record_family(dev->dev.chip));
   const bool links = records == AGX_CHIP_G17P ||
                      agx_vdm_index_list_direct_is_hal300_inline(records);
   return !links || agx_chip_agx3_path(dev->dev.chip);
}

/* Whether a draw already converted to the rewrite's indexed-indirect form
 * (hk_draw_as_indexed_indirect) may be rewritten on this device: the rewrite
 * needs an empty-draw continuation and an Index List the record chip packs.
 * Otherwise the draw is refused, robust or oversized alike. */
bool
hk_robust_index_rewrite_admitted(const struct hk_device *dev,
                                 struct agx_draw draw,
                                 enum agx_primitive topology)
{
   const struct agx_draw probe = agx_draw_indexed(
      1, 1, 0, 0, 0, AGX_ZERO_PAGE_ADDRESS, 4, draw.index_size, draw.restart);
   return draw.b.ptr && hk_robust_index_has_empty_continuation(dev) &&
          agx_vdm_draw_supported(agx_vdm_index_list_record_chip(dev->dev.chip),
                                 probe, topology);
}

/* Whether a conditionally lowered direct draw's accessed index span stays
 * within 32-bit byte addressing from the unrelocated index buffer base.
 * Beyond UINT32_MAX bytes, keep the draw on the 64-bit software rewrite
 * instead of handing a >= 4 GiB scaled firstIndex to a native indirect packet. */
static bool
hk_conditional_direct_fits_32bit_bytes(const struct agx_draw *d)
{
   if (!d->b.count[0] || !d->b.count[1])
      return true;

   const uint64_t start_B = (uint64_t)d->start << d->index_size;
   const uint64_t count_B = (uint64_t)d->b.count[0] << d->index_size;
   return start_B <= UINT32_MAX && count_B <= UINT32_MAX - start_B;
}

bool
hk_needs_index_robustness(struct hk_cmd_buffer *cmd, struct agx_draw *draw,
                          const struct agx_draw *conditional_direct)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (!draw->indexed)
      return false;

   /* Geometry or tessellation use robust software index buffer fetch anyway */
   if (gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL])
      return false;

   /* Soft fault does not cover the hardware index buffer fetch, use the zero
    * page instead.
    */
   if (draw->index_buffer_range_B == 0 ||
       (agx_chip_agx3_path(dev->dev.chip) &&
        draw->index_buffer == AGX_ZERO_PAGE_ADDRESS &&
        draw->index_buffer_range_B == 4)) {
      draw->index_buffer = AGX_ZERO_PAGE_ADDRESS;
      draw->index_buffer_range_B = 4;
      draw->start = 0;
      return false;
   }

   /* Indirect packets encode the index-buffer range in 32-bit dwords, so an
    * oversized binding (> UINT32_MAX * 4 bytes, e.g. 16 GiB or 16 GiB + 4)
    * cannot be represented natively and must lower through the software
    * rewrite even when no robustness features are enabled. The same applies
    * to a conditionally lowered direct draw whose accessed byte span exceeds
    * UINT32_MAX from the unrelocated base. Where that rewrite has no
    * continuation for an empty draw, the draw is refused at admission instead
    * (agx_vdm_draw_supported), as before. */
   if (agx_is_indirect(draw->b) &&
       hk_robust_index_has_empty_continuation(dev)) {
      uint32_t unused_size_word = 0;
      if (!agx_draw_indirect_index_buffer_size_word(*draw, &unused_size_word) ||
          (conditional_direct &&
           !hk_conditional_direct_fits_32bit_bytes(conditional_direct)))
         return true;
   }

   const struct hk_api_shader *api_vs = gfx->shaders[MESA_SHADER_VERTEX];
   const struct hk_shader *vs =
      api_vs ? &api_vs->variants[HK_VS_VARIANT_HW] : NULL;
   if (hk_vertex_robustness_level(
          dev, vs, cmd->vk.dynamic_graphics_state.vertex_input_robustness) ==
       AGX_ROBUSTNESS_DISABLED)
      return false;

   /* A conditionally lowered direct draw has an immutable indirect record:
    * apply the direct draw's exact range test instead of conservatively
    * treating it as application-authored indirect data, provided its accessed
    * span stays within 32-bit byte addressing. */
   if (agx_is_indirect(draw->b)) {
      if (conditional_direct) {
         if (!hk_conditional_direct_fits_32bit_bytes(conditional_direct))
            return true;
         return agx_direct_draw_overreads_indices(*conditional_direct);
      }

      /* Where agx_chip_vdm_indirect_index_bounds() holds, the indirect VDM
       * INDEX_LIST bounds index fetches in dword units and substitutes index
       * 0 for out-of-range indices (both partial and fully out-of-bounds
       * draws, including with primitive restart and vertex offsets). When the index buffer range fits within 32-bit byte
       * bounds, the base and range are 4-byte aligned, the index type is 16-
       * or 32-bit, and the address/range stay within the 48-bit VA limit,
       * hardware bounds are exact and no pre-graphics robust index rewrite
       * pass is needed.
       *
       * Oversized bindings (> UINT32_MAX, including 4 GiB and 4 GiB + 4),
       * unaligned 16-bit ranges, and 8-bit index buffers retain their full
       * 64-bit byte range and take the software rewrite path. */
      const uint64_t va_limit = UINT64_C(1) << 48;
      if (agx_chip_vdm_indirect_index_bounds(dev->dev.chip) &&
          draw->index_size != AGX_INDEX_SIZE_U8 &&
          draw->index_buffer_range_B <= UINT32_MAX &&
          (draw->index_buffer & 3) == 0 &&
          (draw->index_buffer_range_B & 3) == 0 &&
          draw->index_buffer < va_limit &&
          draw->index_buffer_range_B <= va_limit - draw->index_buffer)
         return false;

      return true;
   }

   return agx_direct_draw_overreads_indices(*draw);
}

static void
hk_nir_passthrough_gs_native(struct nir_builder *b, const void *key)
{
   poly_nir_passthrough_gs(b, key);
   b->shader->info.internal = false;
}

static void
hk_handle_passthrough_gs(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];

   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   if (!IS_SHADER_DIRTY(VERTEX) && !IS_SHADER_DIRTY(GEOMETRY) &&
       !IS_SHADER_DIRTY(TESS_CTRL) && !IS_SHADER_DIRTY(TESS_EVAL) &&
       !(gs && gs->is_passthrough && IS_DIRTY(IA_PRIMITIVE_TOPOLOGY)))
      return;

   /* If there's an application geometry shader, there's nothing to un/bind */
   if (gs && !gs->is_passthrough)
      return;

   /* Determine if we need a geometry shader to emulate XFB, or to rasterize
    * a TES whose native ray queries run in its compute variant (the queries
    * and the application's stores then execute before rasterization, and
    * the passthrough's raster program replays outputs only). */
   struct hk_shader *last_sw = hk_bound_sw_vs_before_gs(gfx);
   uint32_t xfb_outputs = last_sw->info.xfb_info.output_count;
   const bool tes_rq = gfx->shaders[MESA_SHADER_TESS_EVAL] &&
                       last_sw->compiled &&
                       last_sw->info.agx3_gen1_fragment_rq &&
                       hk_tes_ray_queries_in_compute(
                          hk_cmd_buffer_device(cmd));
   /* A spilling VS/TES on a queue without vertex scratch runs once on the
    * compute engine. The passthrough rasterizes its saved outputs. */
   const struct hk_api_shader *last = gfx->shaders[MESA_SHADER_TESS_EVAL] ?:
                                      gfx->shaders[MESA_SHADER_VERTEX];
   bool needs_gs = xfb_outputs || tes_rq ||
      hk_vertex_scratch_needs_compute(&hk_cmd_buffer_device(cmd)->dev,
                                      &last->variants[HK_VS_VARIANT_HW]);

   /* If we don't need a GS but we do have a passthrough, unbind it */
   if (!needs_gs) {
      if (gs != NULL) {
         assert(gs->is_passthrough);
         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, NULL);
      }
      return;
   }

   /* Else, we need to bind a passthrough GS */
   size_t key_size = poly_passthrough_gs_key_size(xfb_outputs);
   struct poly_passthrough_gs_key *key = alloca(key_size);

   *key = (struct poly_passthrough_gs_key){
      .prim = u_decomposed_prim(hk_gs_in_prim(cmd)),
      .outputs = last_sw->b.info.outputs,
      .clip_distance_array_size = last_sw->info.clip_distance_array_size,
      .cull_distance_array_size = last_sw->info.cull_distance_array_size,
   };

   for (uint32_t i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++) {
      unsigned num_comps = 0;
      switch (i) {
         case VARYING_SLOT_TESS_LEVEL_OUTER:
         case VARYING_SLOT_TESS_LEVEL_INNER:
         case VARYING_SLOT_BOUNDING_BOX1:
            num_comps = 4;
            break;
         default:
            num_comps = nir_slot_num_components(i, MESA_SHADER_VERTEX);
            break;
      }
      key->output_components[i] = num_comps ?: 4;

      /* We don't care about VS varying types in AGX, just set everything to
       * uint32 to improve cache hits. */
      key->output_types[i] = nir_type_uint32;
   }

   if (xfb_outputs) {
      typed_memcpy(key->xfb_stride, last_sw->info.xfb_stride,
                   ARRAY_SIZE(key->xfb_stride));

      memcpy(&key->xfb_info, &last_sw->info.xfb_info,
             nir_xfb_info_size(xfb_outputs));
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   perf_debug(cmd, "Binding passthrough GS for%s\n", xfb_outputs ? " XFB" : "");

   VkResult result;
   gs = hk_meta_shader(dev, hk_nir_passthrough_gs_native, key, key_size,
                       &result);
   if (!gs) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   gs->is_passthrough = true;
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, gs);
}

struct hk_robust_index_batch;
static void hk_flush_robust_index_batch(struct hk_cmd_buffer *cmd,
                                        struct hk_robust_index_batch *batch);

static void
hk_end_graphics_for_draw(struct hk_cmd_buffer *cmd,
                         struct hk_robust_index_batch *batch)
{
   if (batch)
      hk_flush_robust_index_batch(cmd, batch);
   hk_cmd_buffer_end_graphics(cmd);
}

static __attribute__((hot)) struct hk_cs *
hk_flush_gfx_state(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                   struct agx_draw *draw, bool *needs_idx_robust,
                   bool *g17p_native_bind_tail_emitted,
                   const struct agx_draw *conditional_direct,
                   struct hk_robust_index_batch *batch)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;

   /* Consumes the dirty state the cached direct draw is checked against. */
   hk_agx3_direct_draw_fast_drop(gfx);

   /* Every stage hk_flush_shaders() reads has to actually be bound.  Binding
    * VK_NULL_HANDLE for a stage is how CmdBindShadersEXT *unbinds* it, and it
    * is also what a client gets when we refuse to compile that stage's shader
    * -- so this is the point where a compiler refusal would otherwise walk
    * into the draw path.
    *
    * The fragment stage already has an answer: hk_cmd_bind_graphics_shader()
    * substitutes dev->null_fs for a null bind.  Apply it to a stage that was
    * never bound at all, so the substitution does not depend on the client
    * having called CmdBindShadersEXT for it.
    *
    * The vertex stage has no such substitute, and hk_bound_hw_vs() indexes
    * ->variants[] off the bound API shader: with none bound that is a wild
    * pointer a few bytes above zero, which hk_flush_shaders() dereferences
    * for its UVS layout and then publishes to the VDM.  Fail the draw closed
    * instead.
    */
   if (gfx->shaders[MESA_SHADER_FRAGMENT] == NULL)
      hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, NULL);

   /* The device may have created its first sparse-residency buffer, view with
    * minLod > base, or sampler that needs custom-border emulation since these
    * shaders were bound. */
   if (unlikely(gfx->sparse_bda_free_stages) &&
       p_atomic_read(&hk_device_physical(dev)->sparse_bda_residency)) {
      u_foreach_bit(stage, gfx->sparse_bda_free_stages)
         hk_cmd_bind_graphics_shader(cmd, stage, gfx->shaders[stage]);
   }
   if (unlikely(gfx->min_lod_free_stages) &&
       p_atomic_read(&hk_device_physical(dev)->min_lod_emulation)) {
      u_foreach_bit(stage, gfx->min_lod_free_stages)
         hk_cmd_bind_graphics_shader(cmd, stage, gfx->shaders[stage]);
   }
   if (unlikely(gfx->border_free_stages) &&
       p_atomic_read(&hk_device_physical(dev)->border_emulation)) {
      u_foreach_bit(stage, gfx->border_free_stages)
         hk_cmd_bind_graphics_shader(cmd, stage, gfx->shaders[stage]);
   }

   if (gfx->shaders[MESA_SHADER_VERTEX] == NULL &&
       gfx->shaders[MESA_SHADER_MESH] == NULL) {
      mesa_loge("draw with no vertex shader bound; dropping it");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return NULL;
   }

   if (unlikely(gfx->occlusion.pending_pool) &&
       !hk_ensure_occlusion_query_for_draw(cmd))
      return NULL;

   /* An ordered render continuation (hk_m5_pass_merge_begin()) ends before a
    * draw that could break its memory equivalence; the draw goes to a
    * continuation stream ordered after the whole merged pass. Meta draws
    * inside the pass (attachment clears) neither write memory nor read the
    * attachments through it. */
   if (unlikely(cmd->current_cs.gfx && cmd->current_cs.gfx->m5_ordered) &&
       !cmd->in_meta) {
      const char *hazard = hk_m5_ordered_draw_hazard(cmd);
      if (hazard) {
         if (batch)
            hk_flush_robust_index_batch(cmd, batch);
         hk_m5_pass_merge_end_ordered(cmd, hazard);
      }
   }

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   if (cs)
      cs->m5_shader_writes_memory |=
         gfx->shaders_write_memory || gfx->xfb_enabled;

   /* Submit-time render packing continues across an ordered dependency only
    * into and out of streams whose draws hk_m5_ordered_draw_hazard() would
    * pass; shader memory writes and transform feedback are tracked above. */
   if (cs && !cmd->in_meta &&
       (cmd->state.conditional.active ||
        gfx->shaders[MESA_SHADER_TESS_CTRL] ||
        gfx->shaders[MESA_SHADER_TESS_EVAL] ||
        gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_TASK] ||
        gfx->shaders[MESA_SHADER_MESH] ||
        mesa_prim_has_adjacency(vk_topology_to_mesa(
           cmd->vk.dynamic_graphics_state.ia.primitive_topology))))
      cs->render_pack_unsafe = true;

   if (!cs)
      return NULL;

   /* Annoyingly,
    * VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT is
    * render pass state on Imaginapple but draw state in Vulkan. In practice,
    * Proton never changes it within a render pass, but we technically need to
    * handle the switch regardless. Do so early since `cs` will be invalidated
    * if we need to split the render pass to switch representation mid-frame.
    *
    * Note we only do this dance with depth bias is actually enabled to avoid
    * senseless control stream splits with DXVK.
    */
   /* A split later in this function may need to reapply unchanged API state
    * to a fresh render. */
   const bool dbias_selected = dyn->rs.depth_bias.enable;
   const bool dbias_is_int =
      dbias_selected &&
      ((dyn->rs.depth_bias.representation ==
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT) ||
       (hk_depth_stencil_plane_format(gfx->render.depth_att.vk_format, 0) ==
        VK_FORMAT_D16_UNORM));

   if (dbias_selected) {
      /* Attempt to set dbias_is_int per the draw requirement. If this fails,
       * flush the control stream and set it on the new control stream.
       */
      bool succ = u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
      if (!succ) {
         perf_debug(cmd, "Splitting control stream due to depth bias");

         hk_end_graphics_for_draw(cmd, batch);
         cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
         if (!cs)
            return NULL;

         succ = u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
         assert(succ && "can always set tri-state on a new control stream");
      }
   }

   /* A render pass instance continued in the previous instance's stream
    * (hk_m5_pass_merge_begin()) may commit other sample locations than that
    * stream already holds; a stream holds one set. Such a draw goes to a
    * continuation stream, as it would have in the instance's own stream. */
   if (unlikely(cs->m5_continued_pass) && cs->has_sample_locations &&
       !cmd->in_meta && dyn->ms.rasterization_samples != 0) {
      const uint64_t ctrl =
         dyn->ms.sample_locations_enable
            ? hk_pack_ppp_multisamplectrl(dyn->ms.sample_locations)
            : hk_default_sample_positions(dyn->ms.rasterization_samples);
      if (cs->ppp_multisamplectl != ctrl) {
         perf_debug(cmd, "Splitting continued render for sample locations");

         hk_end_graphics_for_draw(cmd, batch);
         cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
         if (!cs)
            return NULL;
         if (dbias_selected) {
            ASSERTED bool succ =
               u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
            assert(succ && "can always set tri-state on a new control stream");
         }
      }
   }

   hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
   if (vk_command_buffer_has_error(&cmd->vk))
      return NULL;

#ifndef NDEBUG
   if (unlikely(dev->dev.debug & AGX_DBG_DIRTY)) {
      hk_cmd_buffer_dirty_all(cmd);
   }
#endif

   /* Merge tess info before GS construction since that depends on
    * gfx->tess.prim
    */
   if ((IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) &&
       gfx->shaders[MESA_SHADER_TESS_CTRL]) {
      struct hk_api_shader *tcs = gfx->shaders[MESA_SHADER_TESS_CTRL];
      struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
      struct hk_shader *tese = hk_any_variant(tes);
      struct hk_shader *tesc = hk_only_variant(tcs);

      gfx->tess.info =
         hk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (gfx->tess.info.points) {
         gfx->tess.prim = MESA_PRIM_POINTS;
      } else if (gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES) {
         gfx->tess.prim = MESA_PRIM_LINES;
      } else {
         gfx->tess.prim = MESA_PRIM_TRIANGLES;
      }
   }

   /* TODO: Try to reduce draw overhead of this */
   if (unlikely(gfx->shaders_dirty || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY)) &&
       !gfx->shaders[MESA_SHADER_MESH])
      hk_handle_passthrough_gs(cmd, *draw);
   if (vk_command_buffer_has_error(&cmd->vk))
      return NULL;

   if (unlikely(gfx->shaders_dirty || vk_dynamic_graphics_state_any_dirty(dyn)))
      hk_flush_shaders(cmd);

   const bool geom = gfx->shaders[MESA_SHADER_GEOMETRY];
   const bool tess = gfx->shaders[MESA_SHADER_TESS_EVAL];
   bool adj =
      dyn->ia.primitive_topology >= VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY &&
      dyn->ia.primitive_topology <=
         VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
   adj &= !geom;
   *needs_idx_robust =
      draw->indexed ? hk_needs_index_robustness(cmd, draw, conditional_direct)
                    : false;
   const bool needs_heap = geom || tess || (*needs_idx_robust && !adj) ||
      (adj && (draw->restart ||
               (agx_chip_agx3_path(dev->dev.chip) &&
                agx_is_indirect(draw->b))));

   /* The G17P robust-index producer emits the same native HAL200 indexed
    * body as an ordinary draw, only after a pre-graphics compute pass has
    * bounded the index range.  It therefore needs the ordinary render-state
    * publication path as well; the generated body carries the matching
    * context-relative selector when that publication is fresh. */
   const bool g17p_robust_index_path =
      agx_chip_agx3_path(dev->dev.chip) &&
      *needs_idx_robust;
   const bool ordinary_draw_path =
      !geom && !tess && !adj &&
      (!*needs_idx_robust || g17p_robust_index_path);
   /* Geometry and tessellation draw their compute-generated vertices through
    * the bound hardware vertex program: poly's geometry raster variant, or
    * the evaluation shader after the software or hardware tessellator. It
    * publishes its render state exactly like an ordinary draw's. */
   /* An adjacency topology with no application geometry shader keeps the
    * hardware vertex program and only makes it fetch its own indices, so it
    * publishes render state exactly as a geometry or tessellation draw does.
    * Excluding it left hk_flush_dynamic_state() refusing the draw, and every
    * adjacency topology failed at vkEndCommandBuffer with
    * VK_ERROR_FEATURE_NOT_PRESENT. */
   const bool g17p_transformed_path =
      agx_chip_agx3_path(dev->dev.chip) &&
      (geom || tess || adj);
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   /* An earlier BY_REGION input-attachment barrier stayed inside this physical
    * render pass on the assumption that subsequent input-attachment reads will
    * consume on-chip tile memory. If a draw's fragment shader reads input
    * attachments via the DRAM texture path instead, split the pass now before
    * any draw records are emitted so its texture fetch sees the flushed writes. */
   if (unlikely(gfx->render.kept_local_read_barrier) && !cmd->in_meta) {
      struct hk_shader *fs = hk_bound_fs(cmd);
      if (fs && fs->info.fs.has_input_attachments) {
         bool on_chip = false;
         bool lr_enabled = false;
         if (fs->local_read_nir) {
            struct hk_fast_link_key_fs lr_key;
            if (hk_fill_fast_link_key_fs(cmd, fs, hk_bound_hw_vs(gfx), &lr_key,
                                         false)) {
               lr_enabled = lr_key.local_read.enabled;
               if (hk_update_fast_linked(cmd, fs, &lr_key)) {
                  gfx->fast_link_fs.app_color_written =
                     hk_fs_color_written(&lr_key, agx_chip_g17_m5(dev->dev.chip));
                  gfx->fast_link_fs.color_written =
                     gfx->fast_link_fs.app_color_written |
                     agx_fs_epilog_clear_fill_mask(lr_key.epilog.clear_fill_rt);
                  gfx->fast_link_fs.bg_clear_fill_rt =
                     cs ? cs->bg_clear_fill_rt : 0;
                  gfx->fast_link_fs.reads_tib =
                     fs->b.info.reads_tib ||
                     (gfx->linked[MESA_SHADER_FRAGMENT] &&
                      gfx->linked[MESA_SHADER_FRAGMENT]->uses_local_read_tile);
                  gfx->fast_link_fs.desc_gen = desc->generation;
                  on_chip = gfx->linked[MESA_SHADER_FRAGMENT] &&
                            gfx->linked[MESA_SHADER_FRAGMENT]->uses_local_read_tile;
                  if (gfx->linked_dirty & BITFIELD_BIT(MESA_SHADER_FRAGMENT))
                     gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
               }
            }
         }
         if (hk_barrier_local_read_draw_needs_split(
                gfx->render.kept_local_read_barrier, cmd->in_meta,
                fs->info.fs.has_input_attachments, on_chip)) {
            perf_debug(cmd, "Splitting pass for DRAM input-attachment read (lr_nir=%u lr_en=%u)",
                       fs->local_read_nir != NULL, lr_enabled);
            hk_end_graphics_for_draw(cmd, batch);
            cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
            if (!cs)
               return NULL;
            if (dbias_selected) {
               ASSERTED bool succ =
                  u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
               assert(succ && "can always set tri-state on a new control stream");
            }
            hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
            if (vk_command_buffer_has_error(&cmd->vk))
               return NULL;
         }
      }
   }

   /* HAL200's indexed draw packet carries its own native restart-state
    * record. Geometry/XFB lowers even a non-indexed API draw to that packet,
    * so emitting the legacy state here as well produces two consecutive
    * restart records before the synthetic indexed draw. */
   if ((draw->restart || geom) && !agx_chip_agx3_path(dev->dev.chip))
      hk_flush_index(cmd, cs);

   /* The HAL200 draw-state selector holds 16-bit scissor and
    * depth-bias indices. A stream whose arrays are about to exceed that
    * (only reachable with >65k distinct scissor/depth-bias states) is ended
    * before the republication instead of failing the draw. */
   const unsigned ppp_margin = AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS + 1;
   const bool ppp_index_limit =
      agx_chip_native_agx3(dev->dev.chip) &&
      (cs->scissor.size / AGX_SCISSOR_LENGTH + ppp_margin > UINT16_MAX ||
       cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH + ppp_margin > UINT16_MAX);

   if (unlikely(ppp_index_limit) && cs->stats.cmds > 0 &&
       hk_gfx_republishes_render_state(cmd)) {
      hk_end_graphics_for_draw(cmd, batch);
      cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
      if (!cs)
         return NULL;

      if (dbias_selected) {
         ASSERTED bool succ = u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
         assert(succ && "can always set tri-state on a new control stream");
      }

      hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
   }

   /* Reject heap allocation failure after any render-pass split above (which
    * resets cmd->heap_slot_assigned) and before parameter upload or lowering
    * can dereference the heap. Direct adjacency without restart uses no heap. */
   if (needs_heap && !hk_cmd_ensure_geometry_heap(cmd))
      return NULL;

   hk_flush_dynamic_state(cmd, cs, draw_id, *draw,
                          ordinary_draw_path || g17p_transformed_path,
                          g17p_native_bind_tail_emitted);
   cmd->state.gfx.render.barrier_shader_writes |=
      gfx->shaders_write_memory || gfx->xfb_enabled;
   return cs;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindIndexBuffer2KHR(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                          VkDeviceSize offset, VkDeviceSize size,
                          VkIndexType indexType)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);

   vk_cmd_set_index_buffer_type(&cmd->vk, indexType);

   hk_cmd_mark_gfx_used(cmd);
   cmd->state.gfx.index = (struct hk_index_buffer_state){
      .buffer = hk_buffer_addr_range(buffer, offset, size, true),
      .size = agx_translate_index_size(vk_index_type_to_bytes(indexType)),
   };
}

void
hk_cmd_bind_vertex_buffer(struct hk_cmd_buffer *cmd, uint32_t vb_idx,
                          struct hk_addr_range addr_range)
{
   static_assert(AGX_MAX_VBUFS <= 32, "bound_vb_mask is a 32-bit mask");
   assert(vb_idx < ARRAY_SIZE(cmd->state.gfx.vb));

   /* An identical rebind leaves every consumer's input unchanged. Dirtiness
    * already pending (e.g. after state invalidation) is kept as it is. */
   if (cmd->state.gfx.vb[vb_idx].addr == addr_range.addr &&
       cmd->state.gfx.vb[vb_idx].range == addr_range.range)
      return;

   hk_cmd_mark_gfx_used(cmd);
   cmd->state.gfx.vb[vb_idx] = addr_range;
   if (addr_range.range)
      cmd->state.gfx.bound_vb_mask |= BITFIELD_BIT(vb_idx);
   else
      cmd->state.gfx.bound_vb_mask &= ~BITFIELD_BIT(vb_idx);
   cmd->state.gfx.dirty |= HK_DIRTY_VB;
   cmd->state.gfx.vertex_buffer_generation++;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                         uint32_t bindingCount, const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets,
                         const VkDeviceSize *pSizes,
                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pStrides) {
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount,
                                        pStrides);
   }

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(hk_buffer, buffer, pBuffers[i]);
      uint32_t idx = firstBinding + i;

      uint64_t size = pSizes ? pSizes[i] : VK_WHOLE_SIZE;
      const struct hk_addr_range addr_range =
         hk_buffer_addr_range(buffer, pOffsets[i], size, true);

      hk_cmd_bind_vertex_buffer(cmd, idx, addr_range);
   }
}

static bool
hk_set_view_index(struct hk_cmd_buffer *cmd, uint32_t view_idx)
{
   if (cmd->state.gfx.render.view_mask) {
      cmd->state.gfx.descriptors.root.draw.view_index = view_idx;
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);
   }

   return true;
}

/*
 * Iterator macro to duplicate a draw for each enabled view (when multiview is
 * enabled, else always view 0). Along with hk_lower_multiview, this forms the
 * world's worst multiview lowering.
 */
#define hk_foreach_view(cmd)                                                   \
   u_foreach_bit(view_idx, cmd->state.gfx.render.view_mask ?: 1)               \
      if (hk_set_view_index(cmd, view_idx))

static void
hk_ia_update(struct hk_cmd_buffer *cmd, struct agx_draw draw,
             uint64_t ia_vertices, uint64_t ia_prims, uint64_t vs_invocations,
             uint64_t c_prims, uint64_t c_inv)
{
   perf_debug(cmd, "Input assembly counters");

   uint64_t draw_ptr;
   if (agx_is_indirect(draw.b)) {
      draw_ptr = draw.b.ptr;
   } else {
      uint32_t desc[] = {draw.b.count[0], draw.b.count[1], 0};
      draw_ptr = hk_pool_upload(cmd, &desc, sizeof(desc), 4);
   }

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);

   bool geom = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
   bool tess = cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL];

   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Clipper counters depend on geom/tess outputs and must be written with the
    * geom/tess output. They are updated as IA counters only when geom/tess is
    * not used. G17P represents a counter that is not written by the writable
    * scratch page, like a disabled one.
    */
   if (geom || tess) {
      c_prims =
         agx_chip_native_agx3(dev->dev.chip) ? AGX_SCRATCH_PAGE_ADDRESS : 0;
      c_inv = c_prims;
   }

   uint32_t patch_size = dyn->ts.patch_control_points;

   if (draw.restart) {
      uint32_t index_size_B = agx_index_size_to_B(draw.index_size);
      /* The range helper removes firstIndex for direct draws. Adjust its
       * matching base too; indirect draws retain their original base/range
       * and read firstIndex from the application draw descriptor.
       */
      uint64_t index_buffer = agx_draw_index_buffer(draw);

      if (agx_chip_native_agx3(dev->dev.chip)) {
         /* Disabled statistics are represented by the writable scratch page,
          * so all five addresses are valid. Use the native specialization
          * that does not need to reduce nullable 64-bit pointers. */
         libagx_increment_ia_restart_nonnull(
            cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX, ia_vertices,
            ia_prims, vs_invocations, c_prims, c_inv, draw_ptr,
            index_buffer, agx_draw_index_range_el(draw),
            dyn->ia.primitive_restart_index, index_size_B, prim, patch_size);
      } else {
         libagx_increment_ia_restart(
            cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX, ia_vertices,
            ia_prims, vs_invocations, c_prims, c_inv, draw_ptr,
            index_buffer, agx_draw_index_range_el(draw),
            dyn->ia.primitive_restart_index, index_size_B, prim, patch_size);
      }
   } else {
      libagx_increment_ia(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX,
                          ia_vertices, ia_prims, vs_invocations, c_prims, c_inv,
                          draw_ptr, prim, patch_size);
   }
}

/* The draw-state selector record names the stream's latest viewport_count
 * scissor and depth-bias records. A draw record carries its context offset
 * only right after a fresh bind tail; consecutive tails that select the same
 * records share one upload. */
static bool
hk_g17p_draw_state_offset(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          uint32_t *offset)
{
   const unsigned viewport_count =
      MAX2(cmd->vk.dynamic_graphics_state.vp.viewport_count, 1);

   if (cs->g17p_draw_state.offset &&
       cs->g17p_draw_state.scissor_size == cs->scissor.size &&
       cs->g17p_draw_state.depth_bias_size == cs->depth_bias.size &&
       cs->g17p_draw_state.viewport_count == viewport_count) {
      *offset = cs->g17p_draw_state.offset;
      return true;
   }

   struct agx_ptr state = hk_pool_vdm_alloc(cmd, 8, 4);
   if (!state.cpu ||
       !hk_g17p_upload_draw_indices(state.cpu, 8, state.gpu,
                                    cs->scissor.size, cs->depth_bias.size,
                                    viewport_count, offset))
      return false;

   cs->g17p_draw_state.offset = *offset;
   cs->g17p_draw_state.scissor_size = cs->scissor.size;
   cs->g17p_draw_state.depth_bias_size = cs->depth_bias.size;
   cs->g17p_draw_state.viewport_count = viewport_count;
   return true;
}

/* The primitives of the HAL200 direct Index List tables: 0, 1, 3, 5, 6, 9,
 * 11, 13, 14 and 15. */
static inline bool
hk_g17p_draw_primitive_supported(enum agx_primitive topology)
{
   return topology < 16 && (UINT32_C(0xea6b) >> topology) & 1;
}

/* The restart State Update policy for native AGX3 indexed direct draws. Native
 * AGX3 chips keep the VDM stream's restart index across draws, so emit the
 * record only when hk_g17p_restart_state_needed(). Shared by
 * hk_g17p_emit_draw() and the cached direct-draw emitter
 * (hk_agx3_arm_direct_draw_fast()), so both emit the same record sequence. */
static inline bool
hk_hal200_restart_record_every_draw(enum agx_chip chip)
{
   return false;
}

static inline bool
hk_hal200_indexed_restart_record(enum agx_chip chip, bool tail_emitted,
                                 const struct hk_cs *cs, uint32_t restart_index)
{
   return hk_hal200_restart_record_every_draw(chip) ||
          hk_g17p_restart_state_needed(tail_emitted, cs->restart_index_set,
                                       cs->restart_index, restart_index);
}

/* The G17P draw record after any state publication: the context-relative
 * draw-state selector record when a fresh bind tail precedes it, then the
 * HAL200 draw body (indirect, indexed or direct).  Shared by hk_draw_impl()
 * and hk_g17p_emit_indirect_record().  Returns false with the command buffer
 * error set when the draw cannot be encoded. */
static bool
hk_g17p_emit_draw(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint8_t *out,
                  struct agx_draw draw, enum agx_primitive topology,
                  bool tail_emitted)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* The selector completes a fresh bind tail. Without one the draw record
    * starts at its body; a bare selector would be parsed as a header. */
   uint32_t draw_state_offset = 0;
   if (tail_emitted && !hk_g17p_draw_state_offset(cmd, cs, &draw_state_offset))
      goto refused;

   if (agx_is_indirect(draw.b)) {
      const struct agx_vdm_hal200_indirect_draw_fields fields = {
         /* Not emitted without a fresh tail, but packed regardless. */
         .draw_state_context_offset = tail_emitted ? draw_state_offset : 4,
         .primitive = (uint8_t)topology,
         .indexed = draw.indexed,
         .index_size_B =
            draw.indexed ? agx_index_size_to_B(draw.index_size) : 0,
         .restart_enable = draw.restart,
         /* Geometry/XFB lowers a non-indexed API draw to a synthetic
          * indexed draw, which restarts at its own fixed value. */
         .restart_index = hk_draw_restart_index(cmd, draw),
         .index_buffer = draw.index_buffer,
         .index_buffer_range_B = draw.index_buffer_range_B,
         /* Unlike PPP and stream-link pointers, the Index List
          * indirect-argument pointer is a native absolute 48-bit VA.
          * Compacting it by the render-context base makes hardware
          * read an unmapped address and silently skip the draw. */
         .indirect_buffer = draw.b.ptr,
      };
      struct agx_vdm_hal200_indirect_draw encoded;
      size_t emitted;
      if (!agx_vdm_hal200_indirect_draw_pack(dev->dev.chip, &fields,
                                              &encoded) ||
          !agx_vdm_hal200_draw_emit(dev->dev.chip, encoded.bytes,
                                    encoded.length, tail_emitted, out,
                                    (uint8_t *)cs->end - out, &emitted))
         goto refused;
      cs->current = out + emitted;
      /* An indexed indirect packet carries its own restart State Update. */
      cs->restart_index_set = false;
      return true;
   }

   if (!hk_g17p_draw_primitive_supported(topology) || !draw.b.count[1])
      goto refused;

   uint32_t w[10];
   unsigned n = 0;
   bool restart_record = false;
   uint32_t restart_index = 0;
   if (tail_emitted)
      w[n++] = draw_state_offset;

   if (draw.indexed) {
      /* Native direct indexed draws: Metal puts a restart State Update
       * before every indexed draw (restart disabled or not). G17P, where this
       * was tested (T6040), only emits it when the stream's restart index
       * changes or after a bind tail (hk_g17p_restart_state_needed()); other
       * native chips keep it on every draw. The index buffer is relocated to
       * the first index, and its remaining length is rounded up to dwords
       * minus one. The whole requested span must lie inside the bound range,
       * except the one-dword zero page that stands in for a null index
       * buffer. */
      const unsigned index_size_B = agx_index_size_to_B(draw.index_size);
      const uint64_t range_B = draw.index_buffer_range_B;
      const uint64_t offset_B = (uint64_t)draw.start * index_size_B;
      const uint64_t count_B = (uint64_t)draw.b.count[0] * index_size_B;
      const bool zero_indices = draw.index_buffer == AGX_ZERO_PAGE_ADDRESS &&
                                range_B == 4 && draw.start == 0;
      const uint64_t limit = UINT64_C(1) << 48;
      if (draw.index_size > AGX_INDEX_SIZE_U32 || !draw.index_buffer ||
          (draw.index_buffer & (index_size_B - 1)) ||
          draw.index_buffer >= limit || !range_B ||
          range_B > limit - draw.index_buffer || !draw.b.count[0] ||
          offset_B >= range_B ||
          (!zero_indices && count_B > range_B - offset_B)) {
         mesa_loge("native G17P indexed draw requires a valid "
                   "uint8/uint16/uint32 range");
         goto refused;
      }

      const uint64_t ib = draw.index_buffer + offset_B;
      const uint64_t rem_B = range_B - offset_B;
      const uint64_t max_dwords_B = (uint64_t)UINT32_MAX * 4;
      const uint64_t dwords =
         rem_B >= max_dwords_B
            ? (uint64_t)UINT32_MAX
            : (rem_B + (ib & 3) + 3) >> 2;
      restart_index = hk_draw_restart_index(cmd, draw);
      restart_record = hk_hal200_indexed_restart_record(
         dev->dev.chip, tail_emitted, cs, restart_index);
      if (restart_record) {
         w[n++] = UINT32_C(0x40000001);
         w[n++] = restart_index;
      }
      w[n++] = UINT32_C(0x61f00000) | (uint32_t)((ib >> 32) & 0xff) |
               ((uint32_t)topology << 8) |
               ((uint32_t)draw.index_size << 17) |
               (draw.restart ? UINT32_C(1) << 16 : 0);
      w[n++] = (uint32_t)ib;
      w[n++] = draw.b.count[0];
      w[n++] = draw.b.count[1];
      w[n++] = (uint32_t)(int32_t)draw.index_bias;
      w[n++] = (uint32_t)((dwords > UINT32_MAX ? UINT32_MAX : dwords) - 1);
      w[n++] = (uint32_t)((ib >> 40) & 0xff);
   } else {
      if (!draw.b.count[0])
         goto refused;

      w[n++] = (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
               ((uint32_t)topology << 8);
      w[n++] = draw.b.count[0];
      w[n++] = draw.b.count[1];
      w[n++] = draw.start;
   }

   if ((size_t)((uint8_t *)cs->end - out) < n * 4)
      goto refused;

   memcpy(out, w, n * 4);
   cs->current = out + n * 4;
   if (restart_record) {
      cs->restart_index = restart_index;
      cs->restart_index_set = true;
   }
   return true;

refused:
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   return false;
}

/* Capture the selected last producer and active hardware scissor bounds at
 * each successful emission, never infer them from the command buffer's final
 * bindings. Only attachmentless passes inspect these counters at submit time.
 * Every emitter that adds to stats.cmds notes the same number of draws here:
 * a draw it does not note makes the pass keep its full size and layer count.
 */
static void
hk_note_attachmentless_draws(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             uint32_t draws)
{
   if (!hk_attachmentless_render(cs))
      return;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_shader *vs = hk_bound_hw_vs(gfx);
   bool layer_zero;
   if (gfx->render.view_mask)
      layer_zero = false;
   else if (vs && vs->info.default_layer_zero)
      layer_zero = true;
   else
      /* The root field forces layer 0 only in programs hk_lower_hw_vs()
       * lowered; a mesh program stores its own layer. */
      layer_zero = gfx->descriptors.root.draw.no_attachments &&
                   !gfx->shaders[MESA_SHADER_MESH];

   if (layer_zero)
      cs->layer_zero_draws += draws;
   else
      cs->layer_zero_unknown = true;

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   if (!dyn->rs.rasterizer_discard_enable) {
      const unsigned count = hk_effective_viewport_count(cmd);
      unsigned minx[HK_MAX_VIEWPORTS] = {0}, miny[HK_MAX_VIEWPORTS] = {0};
      unsigned maxx[HK_MAX_VIEWPORTS] = {0}, maxy[HK_MAX_VIEWPORTS] = {0};

      hk_compute_vp_scissor_rects(dyn, cs->cr.width, cs->cr.height, count, minx,
                                  miny, maxx, maxy);
      for (unsigned i = 0; i < count; ++i) {
         if (minx[i] < maxx[i] && miny[i] < maxy[i]) {
            cs->attachmentless_max_x = MAX2(cs->attachmentless_max_x, maxx[i]);
            cs->attachmentless_max_y = MAX2(cs->attachmentless_max_y, maxy[i]);
         }
      }
   }
   cs->attachmentless_bounded_draws += draws;
}

/* An upper bound of the primitives one view of an API draw submits, or
 * UINT64_MAX when recording cannot bound it: an indirect count, or geometry
 * and tessellation stages, whose amplification is not bounded cheaply.
 * Primitive restart only lowers the true count; adjacency topologies (which
 * without a geometry shader rasterize their base primitives) are counted as
 * one primitive per vertex. */
static inline uint64_t
hk_draw_primitive_bound(const struct hk_cmd_buffer *cmd,
                        const struct agx_draw *draw)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (agx_is_indirect(draw->b) || gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL])
      return UINT64_MAX;

   const uint64_t n = draw->b.count[0];
   uint64_t primitives;
   switch (cmd->vk.dynamic_graphics_state.ia.primitive_topology) {
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      primitives = n / 2;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      primitives = n >= 1 ? n - 1 : 0;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      primitives = n / 3;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      primitives = n >= 2 ? n - 2 : 0;
      break;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return UINT64_MAX;
   default:
      primitives = n;
      break;
   }

   /* Both factors are below 2^32, so the product fits. */
   return primitives * draw->b.count[1];
}

/* Scoped to one API multi-draw. There is no pending repair across API
 * commands, barriers, or render stream changes. */
struct hk_robust_index_batch {
   struct agx_ptr jobs;
   uint32_t count;
   uint32_t capacity;
   uint32_t chunk_size;
   struct hk_cs *cs;
   struct agx_draw draw;
   uint32_t restart_index;
};

/* The chip whose VDM records libagx writes for this device: the record family,
 * with G18G writing G17G's records. */
static enum agx_chip
hk_libagx_record_chip(const struct hk_device *dev)
{
   return agx_vdm_index_list_record_chip(
      agx_chip_record_family(dev->dev.chip));
}

static void
hk_flush_robust_index_batch(struct hk_cmd_buffer *cmd,
                            struct hk_robust_index_batch *batch)
{
   if (!batch->count || vk_command_buffer_has_error(&cmd->vk))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct agx_draw *draw = &batch->draw;
   libagx_draw_robust_index_batch(cmd, agx_1d(32 * batch->count),
                                  AGX_BARRIER_ALL | AGX_PREGFX, batch->jobs.gpu,
                                  hk_heap(cmd),
                                  dev->dev.printf_buffer_address,
                                  draw->index_buffer,
                                  draw->index_buffer_range_B, draw->restart,
                                  batch->restart_index,
                                  hk_libagx_record_chip(dev),
                                  cmd->state.gfx.topology, draw->index_size,
                                  batch->count);
   const size_t used_B =
      (size_t)batch->count * sizeof(struct libagx_robust_index_draw);
   batch->jobs.cpu = (uint8_t *)batch->jobs.cpu + used_B;
   batch->jobs.gpu += used_B;
   batch->capacity -= batch->count;
   batch->cs->stats.robust_index_dispatches++;
   batch->cs->stats.robust_index_batches++;
   batch->count = 0;
}

/* Records of one allocation for hk_cs::robust_index_pending. */
#define HK_ROBUST_INDEX_PENDING_JOBS 64

/* Launches the robust-index repairs pending on the pre-graphics stream
 * (hk_cs::robust_index_pending): one workgroup per draw. */
void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   const uint32_t count = cs->robust_index_pending.count;
   if (!count)
      return;

   /* Taken off the stream first: the launch asks for the stream again. */
   const uint64_t jobs = cs->robust_index_pending.jobs.gpu;
   const size_t used_B = (size_t)count * sizeof(struct libagx_robust_index_job);
   cs->robust_index_pending.jobs.cpu =
      (uint8_t *)cs->robust_index_pending.jobs.cpu + used_B;
   cs->robust_index_pending.jobs.gpu += used_B;
   cs->robust_index_pending.capacity -= count;
   cs->robust_index_pending.count = 0;
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* Repairs are only ever pending on the stream in the pre-graphics slot,
    * which is where the launch goes. Fail the recording rather than leave
    * the draws' reserved control stream words unwritten. */
   if (cmd->current_cs.pre_gfx != cs) {
      assert(!"robust-index repairs pending outside the pre-graphics slot");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   libagx_draw_robust_index_jobs(
      cmd, agx_1d(32 * count), AGX_BARRIER_ALL | AGX_PREGFX, jobs,
      cs->robust_index_pending.heap, dev->dev.printf_buffer_address,
      cs->robust_index_pending.restart, cs->robust_index_pending.restart_index,
      hk_libagx_record_chip(dev), cs->robust_index_pending.topology,
      cs->robust_index_pending.index_size);
}

/* Adds one draw's repair to the pre-graphics stream's pending launch. Returns
 * false when the caller has to launch it by itself. */
static bool
hk_queue_robust_index(struct hk_cmd_buffer *cmd, struct hk_cs *gfx,
                      const struct libagx_robust_index_job *job,
                      struct agx_draw draw, enum agx_primitive topology,
                      uint32_t restart_index)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Only on the AGX3C/HAL300 helper dispatch path
    * (hk_dispatch_precomp_m5()): the stream window and native queue handling
    * below are that path's. The other paths keep a launch per draw. */
   if (!agx_chip_g17_m5(dev->dev.chip))
      return false;

   /* The first use in a render queues the heap's reset. */
   const uint64_t heap = hk_heap(cmd);
   if (vk_command_buffer_has_error(&cmd->vk))
      return true;

   struct hk_cs *pre;
   for (;;) {
      /* Everything a launch does to the stream when it asks for it, except
       * launching the repairs already pending there. */
      cmd->state.robust_index_recording = true;
      pre = hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
      cmd->state.robust_index_recording = false;
      if (!pre)
         return true;

      /* A launch into such a stream may have to open the next one
       * (hk_cmd_buffer_m5_window_cs()). */
      if (pre->m5_native_rq)
         return false;

      if (!pre->robust_index_pending.count ||
          (pre->robust_index_pending.count <
              pre->robust_index_pending.capacity &&
           pre->robust_index_pending.heap == heap &&
           pre->robust_index_pending.restart == draw.restart &&
           pre->robust_index_pending.restart_index == restart_index &&
           pre->robust_index_pending.topology == topology &&
           pre->robust_index_pending.index_size == draw.index_size))
         break;

      hk_flush_robust_index_pending(cmd, pre);
      if (vk_command_buffer_has_error(&cmd->vk))
         return true;
   }

   if (!pre->robust_index_pending.capacity) {
      pre->robust_index_pending.jobs = hk_pool_alloc(
         cmd, HK_ROBUST_INDEX_PENDING_JOBS * sizeof(*job), 8);
      if (!pre->robust_index_pending.jobs.cpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return true;
      }
      pre->robust_index_pending.capacity = HK_ROBUST_INDEX_PENDING_JOBS;
   }

   if (!pre->robust_index_pending.count) {
      pre->robust_index_pending.heap = heap;
      pre->robust_index_pending.restart = draw.restart;
      pre->robust_index_pending.restart_index = restart_index;
      pre->robust_index_pending.topology = topology;
      pre->robust_index_pending.index_size = draw.index_size;
      gfx->stats.robust_index_dispatches++;
      gfx->stats.robust_index_batches++;
   }
   ((struct libagx_robust_index_job *)pre->robust_index_pending.jobs.cpu)
      [pre->robust_index_pending.count++] = *job;
   return true;
}

static void
hk_emit_robust_index(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     struct agx_draw draw, enum agx_primitive topology,
                     bool tail_emitted, struct hk_robust_index_batch *batch)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t draw_state_offset = 0;
   if (agx_chip_native_agx3(dev->dev.chip) && tail_emitted) {
      if (!hk_g17p_draw_state_offset(cmd, cs, &draw_state_offset)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   }

   size_t size_B = libagx_draw_robust_index_vdm_size(
      hk_libagx_record_chip(dev), tail_emitted);
   uint64_t target = hk_cs_alloc_for_indirect(cs, size_B);

   uint64_t empty_draw_jump = 0;
   if (agx_chip_native_agx3(dev->dev.chip)) {
      const uint64_t compact = hk_g17p_vdm_compact(cmd, target + size_B);
      if (!compact || compact >= (UINT64_C(1) << 40)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      empty_draw_jump = compact;
   } else if (agx_chip_hal300_path(dev->dev.chip)) {
      if (!agx_m5_vdm_compact(target + size_B, &empty_draw_jump)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   }

   const struct libagx_robust_index_draw job = {
      .vdm = target,
      .command = draw.b.ptr,
      .empty_draw_jump = empty_draw_jump,
      .draw_state_offset = draw_state_offset,
      .render_state_emitted = tail_emitted,
   };
   const uint32_t restart_index = hk_draw_restart_index(cmd, draw);
   cs->stats.robust_index_draws++;
   if (batch) {
      if (batch->count > 0 && batch->cs != cs) {
         assert(!"robust-index batch crossed graphics control stream split");
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      if (batch->count == batch->capacity)
         hk_flush_robust_index_batch(cmd, batch);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      if (!batch->capacity) {
         batch->jobs = hk_pool_alloc(
            cmd,
            (size_t)batch->chunk_size * sizeof(struct libagx_robust_index_draw),
            8);
         if (!batch->jobs.cpu)
            return;
         batch->capacity = batch->chunk_size;
      }
      if (unlikely(batch->count >= batch->capacity))
         return;
      ((struct libagx_robust_index_draw *)batch->jobs.cpu)[batch->count++] =
         job;
      batch->cs = cs;
      batch->draw = draw;
      batch->restart_index = restart_index;
   } else if (hk_queue_robust_index(
                 cmd, cs,
                 &(struct libagx_robust_index_job){
                    .vdm = target,
                    .command = draw.b.ptr,
                    .empty_draw_jump = empty_draw_jump,
                    .draw_state_offset = draw_state_offset,
                    .render_state_emitted = tail_emitted,
                    .index_buffer = draw.index_buffer,
                    .index_buffer_range_B = draw.index_buffer_range_B,
                 },
                 draw, topology, restart_index)) {
      /* Launched with the repairs of the draws around it. */
   } else {
      libagx_draw_robust_index(
         cmd, agx_1d(32), AGX_BARRIER_ALL | AGX_PREGFX, target, hk_heap(cmd),
         dev->dev.printf_buffer_address, draw.b.ptr, draw.index_buffer,
         draw.index_buffer_range_B, draw.restart, restart_index,
         hk_libagx_record_chip(dev), topology, draw_state_offset,
         tail_emitted, empty_draw_jump, draw.index_size);
      cs->stats.robust_index_dispatches++;
   }
   /* An empty robust-index draw overwrites the slot with a Stream Link. */
   if (agx_chip_native_agx3(dev->dev.chip))
      cs->g17p_bind_tail.valid = false;
}

/* G17P and M5: a draw whose pre-rasterization shaders may read images
 * orders its render's vertex half after the image barriers before it
 * (HK_SYNC_GFX_IMG). Software tessellation, geometry, task and mesh stages
 * are assumed to read.
 *
 * An image barrier's memory dependency covers only its image, but its
 * execution dependency covers all work in its stages, so vertex work that
 * writes memory (stores, atomics, transform feedback) is ordered after it
 * too: a write after an earlier pass's read of another resource may rely on
 * that execution dependency alone. */
static inline void
hk_note_pre_raster_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!hk_sync_image_class(cmd) ||
       (cs->sync.vtx_img_unsafe && cs->sync.vtx_images_epoch == cmd->sync.epoch))
      return;

   const struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   if (!hw_vs || hw_vs->info.writes_external_memory || gfx->xfb_enabled ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_TASK] ||
       gfx->shaders[MESA_SHADER_MESH]) {
      hk_sync_vertex_images(cmd, cs);
      return;
   }

   if (!hw_vs->info.reads_images)
      return;

   const struct hk_descriptor_state *desc = &gfx->descriptors;
   if (desc->buffer_active) {
      hk_sync_vertex_images(cmd, cs);
      return;
   }

   uint64_t draw_bloom = 0;
   for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
      if (desc->push_active & BITFIELD_BIT(s)) {
         if (!desc->push[s] || desc->push[s]->vs_img_unsafe) {
            hk_sync_vertex_images(cmd, cs);
            return;
         }
         draw_bloom |= desc->push[s]->vs_img_bloom;
      } else if (desc->sets[s]) {
         const struct hk_descriptor_set *set = desc->sets[s];
         if (!set->layout || set->layout->has_uab_vs_images ||
             __atomic_load_n(&set->vs_img_unsafe, __ATOMIC_RELAXED)) {
            hk_sync_vertex_images(cmd, cs);
            return;
         }
         draw_bloom |= __atomic_load_n(&set->vs_img_bloom, __ATOMIC_RELAXED);
      }
   }

   hk_sync_vertex_images_bloom(cmd, cs, draw_bloom);
}

static inline void
hk_copy_small_inline(void *dst_v, const void *src_v, uint32_t size)
{
   uint8_t *dst = dst_v;
   const uint8_t *src = src_v;
   uint32_t off = 0;

   while (off + 16 <= size) {
      uint64_t a, b;
      memcpy(&a, src + off, 8);
      memcpy(&b, src + off + 8, 8);
      memcpy(dst + off, &a, 8);
      memcpy(dst + off + 8, &b, 8);
      off += 16;
   }
   if (off + 8 <= size) {
      uint64_t a;
      memcpy(&a, src + off, 8);
      memcpy(dst + off, &a, 8);
      off += 8;
   }
   if (off + 4 <= size) {
      uint32_t a;
      memcpy(&a, src + off, 4);
      memcpy(dst + off, &a, 4);
      off += 4;
   }
   while (off < size) {
      dst[off] = src[off];
      off++;
   }
}

/* Whether the bound vertex shaders and their linked program can take the cached
 * direct-draw emitter at all. Depends only on the bound shaders and the linked
 * program, so a failure is remembered per linked program
 * (hk_agx3_direct_draw_fast::unsupported_linked_vs). */
static inline bool
hk_agx3_direct_draw_fast_shaders_supported(const struct hk_shader *hw_vs,
                                           const struct hk_shader *sw_vs,
                                           const struct hk_linked_shader *linked_vs)
{
   return hw_vs && hw_vs == sw_vs && linked_vs && !linked_vs->sw_indexing &&
          !hw_vs->b.info.has_preamble && !hw_vs->b.info.uses_draw_id &&
          !sw_vs->b.info.uses_base_param && !linked_vs->b.uses_base_param;
}

/* Arm the cached steady-state direct-draw emitter after a standard direct draw
 * completes cleanly. Every key snapshotted here is re-verified in O(1) before
 * any fast-path draw emits bytes, so state mutations outside bypassable push
 * constants and dynamic UBO offsets always fall back to hk_draw_impl(). */
ATTRIBUTE_NOINLINE void
hk_agx3_arm_direct_draw_fast(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             uint16_t draw_id, struct agx_draw draw,
                             bool needs_idx_robust, bool geom, bool tess,
                             bool adj)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   fast->valid = false;
   fast->push_bypass_ready = false;
   fast->push_inline_imm = false;
   fast->inline_push_loader = NULL;
   fast->dynbuf_bypass_ready = false;
   fast->push_range_count = 0;
   fast->dynbuf_range_count = 0;

   const enum agx_chip chip = dev->dev.chip;
   const bool is_native_agx3 = agx_chip_native_agx3(chip);
   const bool is_m5 = agx_chip_g17_m5(chip);
   const bool needs_bind_tail_on_vdm_update = false;
   if ((!is_native_agx3 && !is_m5) || cmd->in_meta || dev->frame_anatomy ||
       draw_id != 0 || agx_is_indirect(draw.b) || needs_idx_robust ||
       geom || tess || adj ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] || gfx->shaders[MESA_SHADER_MESH] ||
       gfx->render.view_mask || hk_attachmentless_render(cs) ||
       hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                       cmd->conditional_meta) ||
       desc->root.draw.pipeline_stats_flags || hk_prims_generated_active(cmd) ||
       gfx->xfb_enabled || cs->m5_ordered ||
       gfx->occlusion.pending_pool ||
       gfx->occlusion.mode != AGX_VISIBILITY_MODE_NONE ||
       !gfx->render.first_draw_seen ||
       gfx->dirty || gfx->shaders_dirty || gfx->linked_dirty ||
       desc->push_dirty ||
       vk_dynamic_graphics_state_any_dirty(dyn) ||
       hk_sync_xfer_pending(&cmd->sync) ||
       vk_command_buffer_has_error(&cmd->vk))
      return;

#ifndef NDEBUG
   if (dev->dev.debug & AGX_DBG_DIRTY)
      return;
#endif

   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);
   struct hk_shader *fs = hk_bound_fs(cmd);
   if (!hk_agx3_direct_draw_fast_shaders_supported(hw_vs, sw_vs, linked_vs)) {
      fast->unsupported_linked_vs = linked_vs;
      return;
   }
   if (!fs || !linked_fs || gfx->g17p_hoisted_preamble_va ||
       !gfx->fast_link_vs.valid || !gfx->fast_link_fs.valid ||
       !gfx->fast_link_vs.key.prolog.hw ||
       gfx->fast_link_vs.key.prolog.adjacency ||
       hk_fast_link_vs_uvs_stale(cmd, sw_vs))
      return;

   uint32_t draw_state_offset = 0;
   if (is_native_agx3) {
      if (!cs->g17p_bind_tail.valid ||
          !hk_g17p_draw_primitive_supported(gfx->topology))
         return;
      if (needs_bind_tail_on_vdm_update) {
         const struct hk_g17p_prepared_bind_tail *prepared =
            &gfx->g17p_bind_tail;
         const unsigned scissor_bytes =
            prepared->viewport_count * AGX_SCISSOR_LENGTH;
         const unsigned depth_bias_bytes =
            prepared->viewport_count * AGX_DEPTH_BIAS_LENGTH;
         const bool same_tail =
            prepared->valid && prepared->fs_record_in_tail_valid &&
            prepared->viewport_count > 0 &&
            prepared->tail.length > 0 &&
            prepared->tail.length <= sizeof(prepared->tail.bytes) &&
            cs->scissor.size == cs->g17p_bind_tail.scissor_size &&
            cs->depth_bias.size == cs->g17p_bind_tail.depth_bias_size &&
            cs->g17p_bind_tail.viewport_count == prepared->viewport_count &&
            cs->scissor.size >= scissor_bytes &&
            cs->depth_bias.size >= depth_bias_bytes &&
            !memcmp((const uint8_t *)cs->scissor.data + cs->scissor.size -
                       scissor_bytes,
                    prepared->scissors, scissor_bytes) &&
            !memcmp((const uint8_t *)cs->depth_bias.data + cs->depth_bias.size -
                       depth_bias_bytes,
                    prepared->depth_bias, depth_bias_bytes);
         /* Reuse only the selector already published by the ordinary draw. */
         if (!same_tail || !cs->g17p_draw_state.offset ||
             cs->g17p_draw_state.scissor_size != cs->scissor.size ||
             cs->g17p_draw_state.depth_bias_size != cs->depth_bias.size ||
             cs->g17p_draw_state.viewport_count != prepared->viewport_count)
            return;
         draw_state_offset = cs->g17p_draw_state.offset;
      }
   } else {
      if (!cs->m5_ppp_emitted_valid)
         return;
      if (!agx_vdm_draw_supported(agx_vdm_index_list_record_chip(chip), draw,
                                  gfx->topology))
         return;
   }

   if (!gfx->g17p_vdm_update_memo.valid ||
       gfx->g17p_vdm_update_memo.encoded.length != AGX_VDM_STATE_UPDATE_LENGTH)
      return;

   uint32_t draw_header_word = 0;
   uint32_t restart_index = 0;
   bool emit_restart_record = false;
   if (draw.indexed) {
      const unsigned index_size_B = agx_index_size_to_B(draw.index_size);
      const uint64_t limit = UINT64_C(1) << 48;
      if (draw.index_size > AGX_INDEX_SIZE_U32 || !draw.index_buffer ||
          draw.index_buffer == AGX_ZERO_PAGE_ADDRESS ||
          (draw.index_buffer & (index_size_B - 1)) ||
          draw.index_buffer >= limit || !draw.index_buffer_range_B ||
          draw.index_buffer_range_B > limit - draw.index_buffer)
         return;
      restart_index = hk_draw_restart_index(cmd, draw);
      if (is_native_agx3) {
         /* Cache only draws whose record need does not depend on the stream:
          * a record on every draw, or none while the stream holds the index. */
         emit_restart_record = hk_hal200_restart_record_every_draw(chip);
         if (!emit_restart_record &&
             hk_hal200_indexed_restart_record(chip, false, cs, restart_index))
            return;
         draw_header_word =
            UINT32_C(0x61f00000) | ((uint32_t)gfx->topology << 8) |
            ((uint32_t)draw.index_size << 17) |
            (draw.restart ? UINT32_C(1) << 16 : 0);
      } else if (draw.restart &&
                 (!cs->restart_index_set || cs->restart_index != restart_index)) {
         return;
      }
   } else if (is_native_agx3) {
      draw_header_word = (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
                         ((uint32_t)gfx->topology << 8);
   }

   static_assert(sizeof(fast->vdm_words) == AGX_VDM_STATE_UPDATE_LENGTH,
                 "VDM state update is 7 words");
   memcpy(fast->vdm_words, gfx->g17p_vdm_update_memo.encoded.bytes,
          sizeof(fast->vdm_words));
   const struct agx_vdm_state_update_program_info *program =
      hk_hw_vs_vdm_state_update(hw_vs, false);
   fast->vdm_raw_template = program->template_info.raw_state_load_count_18 << 3;
   if (fast->vdm_raw_template & ~AGX_VDM_STATE_VERTEX_PIPELINE_TEMPLATE_MASK)
      return;

   struct hk_shader *fs_src =
      linked_fs->g17p_layout ? linked_fs->g17p_layout : fs;
   fs_src = hk_linked_shader_source(fs_src, linked_fs);
   const size_t gfx_root_size = hk_gfx_root_size_from_stages(
      hw_vs->root_descriptor_size, true, fs->root_descriptor_size,
      sizeof(struct hk_root_descriptor_table));
   const bool root_growth_ok =
      !hk_root_upload_needs_growth(desc->uploaded_root_size, gfx_root_size);

   fast->fs_root_reads = fs_src->info.agx3_root_reads;
   fast->fs_dynbuf_reads = fs_src->info.agx3_dynbuf_reads;
   fast->fs_push_read_dwords = fs_src->info.agx3_push_read_dwords;
   if (root_growth_ok &&
       !(fs_src->info.agx3_root_reads & HK_ROOT_READS_ADDRESS)) {
      hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, linked_vs, fast);
   }

   fast->cs = cs;
   fast->cs_chunk_gpu = cs->chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = gfx->root;
   fast->sync_epoch = cmd->sync.epoch;
   fast->border_free_stages = gfx->border_free_stages;
   fast->min_lod_free_stages = gfx->min_lod_free_stages;
   fast->sparse_bda_free_stages = gfx->sparse_bda_free_stages;
   fast->bind_tail_compact =
      is_native_agx3 ? cs->g17p_bind_tail.state_compact : 0;
   fast->draw_state_offset = draw_state_offset;
   fast->draw_header_word = draw_header_word;
   fast->index_buffer = gfx->index.buffer;
   fast->index_size = draw.index_size;
   fast->restart_index = restart_index;
   fast->restart_enable = draw.restart;
   fast->emit_restart_record = emit_restart_record;
   fast->topology = (uint8_t)gfx->topology;
   fast->indexed = draw.indexed;
   fast->is_native_agx3 = is_native_agx3;
   fast->needs_bind_tail_on_vdm_update = needs_bind_tail_on_vdm_update;
   fast->valid = true;
}

static inline bool
hk_agx3_fast_direct_draw_begin(struct hk_cmd_buffer *cmd, bool indexed,
                               size_t draw_bytes, uint8_t **out_p)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   if (unlikely(!fast->valid || fast->indexed != indexed))
      return false;

   struct hk_cs *cs = cmd->current_cs.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const uint8_t dirty_mask = desc->root_change.dirty_mask;

   /* Pushed descriptor sets are uploaded, and non_dynbuf_generation advanced,
    * only when hk_draw_impl() flushes them. A pending push must take that
    * path, or the draw reads the previously uploaded set. */
   if (unlikely(cs != fast->cs || cs->chunk.gpu != fast->cs_chunk_gpu ||
                dyn->generation != fast->dyn_generation ||
                vk_dynamic_graphics_state_any_dirty(dyn) ||
                desc->non_dynbuf_generation != fast->non_dynbuf_generation ||
                desc->push_dirty != 0 ||
                gfx->vertex_buffer_generation != fast->vertex_buffer_generation ||
                gfx->root != fast->root ||
                cmd->sync.epoch != fast->sync_epoch ||
                hk_sync_xfer_pending(&cmd->sync) ||
                (gfx->dirty | gfx->shaders_dirty | gfx->linked_dirty) != 0 ||
                (dirty_mask & ~(HK_ROOT_DIRTY_PUSH | HK_ROOT_DIRTY_DYNBUF)) != 0 ||
                cmd->in_meta || cmd->state.conditional.active ||
                gfx->occlusion.pending_pool != NULL ||
                gfx->occlusion.mode != AGX_VISIBILITY_MODE_NONE ||
                gfx->xfb_enabled || desc->root.draw.pipeline_stats_flags != 0 ||
                gfx->prims_generated_query[0] != 0 || cs->m5_ordered ||
                dev->frame_anatomy ||
                vk_command_buffer_has_error(&cmd->vk)))
      return false;

#ifndef NDEBUG
   if (unlikely(dev->dev.debug & AGX_DBG_DIRTY))
      return false;
#endif

   /* A stage bound without sparse-buffer guards, image-view minLod, or
    * custom-border emulation switches to its guarded/emulating twin in
    * hk_draw_impl() once the device needs it; the cached draw stands for the
    * old shader and must take that path. */
   if (unlikely(fast->sparse_bda_free_stages &&
                p_atomic_read(&hk_device_physical(dev)->sparse_bda_residency)))
      return false;
   if (unlikely(fast->min_lod_free_stages &&
                p_atomic_read(&hk_device_physical(dev)->min_lod_emulation)))
      return false;
   if (unlikely(fast->border_free_stages &&
                p_atomic_read(&hk_device_physical(dev)->border_emulation)))
      return false;

   if (fast->is_native_agx3) {
      if (unlikely(!cs->g17p_bind_tail.valid ||
                   cs->g17p_bind_tail.state_compact != fast->bind_tail_compact))
         return false;
   } else {
      if (unlikely(!cs->m5_ppp_emitted_valid))
         return false;
   }

   const bool need_bypass =
      dirty_mask != 0 && !desc->root_change.bypass_launched;
   const bool need_push = need_bypass && (dirty_mask & HK_ROOT_DIRTY_PUSH) != 0;
   const bool need_dynbuf =
      need_bypass && (dirty_mask & HK_ROOT_DIRTY_DYNBUF) != 0;
   const bool patch_push =
      need_push && (fast->push_inline_imm || fast->push_range_count != 0);
   const bool patch_dynbuf = need_dynbuf && fast->dynbuf_range_count != 0;
   const struct hk_g17p_prepared_bind_tail *prepared = &gfx->g17p_bind_tail;
   size_t extra_vdm_bytes = 0;
   if (patch_push || patch_dynbuf) {
      extra_vdm_bytes = AGX_VDM_STATE_UPDATE_LENGTH;
      if (unlikely(fast->needs_bind_tail_on_vdm_update)) {
         if (unlikely(!prepared->valid || !prepared->fs_record_in_tail_valid ||
                      !prepared->tail.length ||
                      prepared->tail.length > sizeof(prepared->tail.bytes) ||
                      !fast->draw_state_offset ||
                      cs->scissor.size != cs->g17p_bind_tail.scissor_size ||
                      cs->depth_bias.size != cs->g17p_bind_tail.depth_bias_size))
            return false;
         extra_vdm_bytes += prepared->tail.length + sizeof(uint32_t);
      }
   }
   const size_t total_bytes = draw_bytes + extra_vdm_bytes;
   if (unlikely(!hk_cs_space_fits(
          (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current), total_bytes,
          AGX_VDM_STREAM_LINK_LENGTH)))
      return false;

   uint8_t *out = cs->current;
   if (need_bypass) {
      struct hk_g17p_graphics_ioto_cache_entry *cached = &gfx->g17p_ioto[0];
      if (unlikely((need_push && !fast->push_bypass_ready) ||
                   (need_dynbuf && !fast->dynbuf_bypass_ready) ||
                   !hk_root_reads_ignore_dirty(fast->fs_root_reads,
                                               fast->fs_dynbuf_reads,
                                               fast->fs_push_read_dwords,
                                               desc) ||
                   (fast->vs_has_general_root &&
                    !hk_root_reads_ignore_dirty(fast->vs_root_reads,
                                                fast->vs_dynbuf_reads,
                                                fast->vs_push_read_dwords,
                                                desc)) ||
                   (!fast->push_inline_imm && cached->loader != fast->loader) ||
                   cached->loader_linked != fast->linked_vs))
         return false;

      /* Validate every dynamic buffer descriptor before emitting or advancing
       * any cursor; if only an unused dynamic slot moved while push is clean,
       * the latched Ioto program already carries every live range address. */
      uint64_t dynbuf_addrs[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
      bool dynbuf_changed = false;
      if (patch_dynbuf) {
         const unsigned dyn_lo = hk_root_descriptor_offset(dynamic_buffers);
         const unsigned dyn_hi =
            dyn_lo + sizeof(desc->root.dynamic_buffers);
         for (unsigned d = 0; d < fast->dynbuf_range_count; ++d) {
            const struct hk_agx3_dynbuf_range_sync *dr =
               &fast->dynbuf_ranges[d];
            assert(dr->descriptor_B >= dyn_lo &&
                   dr->descriptor_B + sizeof(struct hk_buffer_address) <=
                      dyn_hi);
            struct hk_buffer_address buf;
            memcpy(&buf, (const uint8_t *)&desc->root + dr->descriptor_B,
                   sizeof(buf));
            const uint64_t span_B = (uint64_t)dr->size_halfs * 2u;
            if (unlikely(!dr->size_halfs || !buf.base_addr ||
                         (buf.base_addr & 3u) != 0 ||
                         (dr->offset & 3u) != 0 ||
                         dr->offset > UINT64_MAX - span_B))
               return false;
            const uint64_t end_B = dr->offset + span_B;
            if (unlikely(ALIGN_POT((uint64_t)buf.size, UINT64_C(4)) < end_B ||
                         buf.base_addr > UINT64_MAX - end_B))
               return false;
            const uint64_t addr = buf.base_addr + dr->offset;
            dynbuf_addrs[d] = addr;
            if (addr != cached->loader_ranges[dr->range].address)
               dynbuf_changed = true;
         }
      }

      if (patch_push || dynbuf_changed) {
         struct hk_ioto_arena *arena = &cmd->ioto;
         const uint32_t ioto_len = fast->ioto_length;
         const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
         if (unlikely(!arena->map || arena->cursor > arena->capacity ||
                      arena->cursor > UINT32_MAX - mask))
            return false;
         const uint32_t ioto_off = (arena->cursor + mask) & ~mask;
         if (unlikely(ioto_off > arena->capacity ||
                      ioto_len > arena->capacity - ioto_off))
            return false;
         const uint64_t ioto_va = arena->base + ioto_off;
         if (unlikely(!ioto_va || ioto_va >= (UINT64_C(1) << 48) ||
                      (ioto_va & UINT64_C(0x3f)) != 0))
            return false;

         if (fast->push_inline_imm) {
            assert(!patch_dynbuf);
            /* Materialize 1..4 push-constant dwords directly as LDIMM
             * immediates inside the Ioto program with zero main-uploader
             * traffic or LDDEV. */
            uint8_t *ioto_cpu = arena->map + ioto_off;
            arena->cursor = ioto_off + ioto_len;
            arena->programs++;
            arena->program_bytes += ioto_len;
            if (unlikely(!fast->cached_cmd_mem))
               agx_bo_assert_range(arena->bo, ioto_off, ioto_len);

            hk_copy_small_inline(ioto_cpu, fast->ioto_bytes, ioto_len);
            for (unsigned i = 0; i < fast->push_inline_count; ++i) {
               uint32_t imm;
               memcpy(&imm, desc->root.push + fast->push_inline_byte_off[i],
                      sizeof(imm));
               hk_g17p_patch_ldimm(ioto_cpu + fast->push_inline_offset[i],
                                   false, fast->push_inline_dest[i], imm);
               cached->inline_push_values[i] = imm;
            }

            cached->loader = NULL;
            cached->inline_push_loader = fast->inline_push_loader;
            cached->loader_program = ioto_va;
         } else {
            /* Validate bump uploaders and short LDIMM bounds before advancing
             * either cursor so an arena/BO roll falls back cleanly to
             * hk_draw_impl(). */
            struct hk_uploader *up = &cmd->uploader.main;
            uint32_t up_off = 0;
            uint64_t push_va = 0;
            if (patch_push) {
               const uint32_t push_size = fast->push_size_B;
               up_off = align(up->offset, 4);
               if (unlikely(!up->map || up_off > up->capacity ||
                            push_size > up->capacity - up_off))
                  return false;
               push_va = up->base + up_off;
               for (unsigned r = 0; r < fast->push_reloc_count; ++r) {
                  const struct hk_agx3_push_ioto_reloc *rel =
                     &fast->push_relocs[r];
                  if (unlikely(rel->short_mask)) {
                     const uint64_t base = push_va + rel->delta;
                     if (((rel->short_mask & 1) && (uint32_t)base >= 128) ||
                         ((rel->short_mask & 2) && (base >> 32) >= 128))
                        return false;
                  }
               }
            }

            if (patch_dynbuf) {
               for (unsigned r = 0; r < fast->dynbuf_reloc_count; ++r) {
                  const struct hk_agx3_dynbuf_ioto_reloc *rel =
                     &fast->dynbuf_relocs[r];
                  if (unlikely(rel->short_mask)) {
                     const uint64_t base =
                        dynbuf_addrs[rel->dynbuf_idx] + rel->delta;
                     if (((rel->short_mask & 1) && (uint32_t)base >= 128) ||
                         ((rel->short_mask & 2) && (base >> 32) >= 128))
                        return false;
                  }
               }
            }

            /* Upload push-constant slice when dirty. */
            if (patch_push) {
               const uint32_t push_size = fast->push_size_B;
               uint8_t *push_cpu = up->map + up_off;
               up->offset = up_off + push_size;
               const uint8_t *push_src = desc->root.push + fast->push_min_B;
               if (push_size == 16) {
                  uint64_t p0, p1;
                  memcpy(&p0, push_src, 8);
                  memcpy(&p1, push_src + 8, 8);
                  memcpy(push_cpu, &p0, 8);
                  memcpy(push_cpu + 8, &p1, 8);
               } else {
                  hk_copy_small_inline(push_cpu, push_src, push_size);
               }
            }

            /* Patch fast->ioto_bytes in place (all fallible checks above have
             * succeeded) so subsequent single-sided push-only or dynbuf-only
             * draws inherit the latest committed address for the unchanged side,
             * then copy the synchronized Ioto program into the arena. */
            uint8_t *ioto_cpu = arena->map + ioto_off;
            arena->cursor = ioto_off + ioto_len;
            arena->programs++;
            arena->program_bytes += ioto_len;
            if (unlikely(!fast->cached_cmd_mem))
               agx_bo_assert_range(arena->bo, ioto_off, ioto_len);

            if (patch_push) {
               for (unsigned r = 0; r < fast->push_reloc_count; ++r) {
                  const struct hk_agx3_push_ioto_reloc *rel =
                     &fast->push_relocs[r];
                  const uint64_t base = push_va + rel->delta;
                  uint8_t *patch_out = fast->ioto_bytes + rel->offset;
                  const bool low_short = (rel->short_mask & 1) != 0;
                  hk_g17p_patch_ldimm(patch_out, low_short, rel->dest[0],
                                      (uint32_t)base);
                  hk_g17p_patch_ldimm(patch_out + (low_short ? 2 : 8),
                                      (rel->short_mask & 2) != 0, rel->dest[1],
                                      (uint32_t)(base >> 32));
               }
               for (unsigned i = 0; i < fast->push_range_count; ++i) {
                  cached->loader_ranges[fast->push_ranges[i].range].address =
                     push_va + fast->push_ranges[i].rel_offset;
               }
            }

            if (patch_dynbuf) {
               for (unsigned r = 0; r < fast->dynbuf_reloc_count; ++r) {
                  const struct hk_agx3_dynbuf_ioto_reloc *rel =
                     &fast->dynbuf_relocs[r];
                  const uint64_t base =
                     dynbuf_addrs[rel->dynbuf_idx] + rel->delta;
                  uint8_t *patch_out = fast->ioto_bytes + rel->offset;
                  const bool low_short = (rel->short_mask & 1) != 0;
                  hk_g17p_patch_ldimm(patch_out, low_short, rel->dest[0],
                                      (uint32_t)base);
                  hk_g17p_patch_ldimm(patch_out + (low_short ? 2 : 8),
                                      (rel->short_mask & 2) != 0, rel->dest[1],
                                      (uint32_t)(base >> 32));
               }
               for (unsigned d = 0; d < fast->dynbuf_range_count; ++d) {
                  cached->loader_ranges[fast->dynbuf_ranges[d].range].address =
                     dynbuf_addrs[d];
               }
            }

            hk_copy_small_inline(ioto_cpu, fast->ioto_bytes, ioto_len);

            /* Keep the stage Ioto cache in sync for any subsequent non-fast draw. */
            cached->inline_push_loader = NULL;
            cached->loader_program = ioto_va;
         }

         /* Emit the 28-byte VDM State Update with inline pipeline pair patch. */
         uint32_t vdm[7];
         memcpy(vdm, fast->vdm_words, sizeof(vdm));
         vdm[2] = util_cpu_to_le32(
            fast->vdm_raw_template |
            (uint32_t)(((ioto_va >> 38) & UINT64_C(0x3ff)) << 22));
         vdm[3] = util_cpu_to_le32((uint32_t)(ioto_va >> 6));
         memcpy(out, vdm, sizeof(vdm));
         out += AGX_VDM_STATE_UPDATE_LENGTH;
         memcpy(cs->agx3_vdm_vs_emitted, vdm, sizeof(vdm));
         cs->agx3_vdm_vs_emitted_len = AGX_VDM_STATE_UPDATE_LENGTH;
         cs->agx3_vdm_vs_emitted_valid = true;
         if (unlikely(fast->needs_bind_tail_on_vdm_update)) {
            memcpy(out, prepared->tail.bytes, prepared->tail.length);
            out += prepared->tail.length;
            memcpy(out, &fast->draw_state_offset,
                   sizeof(fast->draw_state_offset));
            out += sizeof(fast->draw_state_offset);
         }
      }

      hk_root_mark_bypass_launched(desc);
   }

   *out_p = out;
   return true;
}

static inline void
hk_agx3_fast_direct_draw_finish(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                uint8_t *out, uint32_t count0, uint32_t count1)
{
   cs->current = out;
   if (unlikely(cs->g17p_primitive_bound <= 4)) {
      struct agx_draw tmp = {.b = agx_3d(count0, count1, 1)};
      const uint64_t bound = hk_draw_primitive_bound(cmd, &tmp);
      cs->g17p_primitive_bound =
         bound > UINT64_MAX - cs->g17p_primitive_bound
            ? UINT64_MAX
            : cs->g17p_primitive_bound + bound;
   }
   cs->stats.calls++;
   cs->stats.cmds++;
   if (unlikely(hk_attachmentless_render(cs)))
      hk_note_attachmentless_draws(cmd, cs, 1);
   hk_upload_stat(cmd, draws, 1);
}

static __attribute__((hot)) bool
hk_agx3_try_fast_direct_draw(struct hk_cmd_buffer *cmd, uint32_t vertexCount,
                             uint32_t instanceCount, uint32_t firstVertex)
{
   if (unlikely(vertexCount == 0 || instanceCount == 0))
      return true;

   struct hk_agx3_direct_draw_fast *fast = &cmd->state.gfx.direct_draw_fast;
   uint8_t *out;
   if (!hk_agx3_fast_direct_draw_begin(cmd, false, 32, &out))
      return false;

   if (fast->is_native_agx3) {
      uint32_t w[4] = {
         fast->draw_header_word,
         vertexCount,
         instanceCount,
         firstVertex,
      };
      memcpy(out, w, sizeof(w));
      out += sizeof(w);
   } else {
      struct agx_draw draw = {
         .b = agx_3d(vertexCount, instanceCount, 1),
         .start = firstVertex,
      };
      out = (uint8_t *)agx_vdm_draw(
         (uint32_t *)out,
         agx_vdm_index_list_record_chip(hk_cmd_buffer_device(cmd)->dev.chip),
         draw, (enum agx_primitive)fast->topology, 0);
   }

   hk_agx3_fast_direct_draw_finish(cmd, fast->cs, out, vertexCount,
                                   instanceCount);
   return true;
}

static ATTRIBUTE_NOINLINE __attribute__((hot)) bool
hk_agx3_try_fast_direct_draw_indexed(struct hk_cmd_buffer *cmd,
                                     uint32_t indexCount,
                                     uint32_t instanceCount,
                                     uint32_t firstIndex, int32_t vertexOffset)
{
   if (unlikely(indexCount == 0 || instanceCount == 0))
      return true;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   if (unlikely(!fast->valid || !fast->indexed ||
                gfx->index.buffer.addr != fast->index_buffer.addr ||
                gfx->index.buffer.range != fast->index_buffer.range ||
                gfx->index.size != fast->index_size))
      return false;

   const unsigned index_size_B = agx_index_size_to_B(fast->index_size);
   const uint64_t range_B = fast->index_buffer.range;
   const uint64_t offset_B = (uint64_t)firstIndex * index_size_B;
   const uint64_t count_B = (uint64_t)indexCount * index_size_B;
   if (unlikely(offset_B >= range_B || count_B > range_B - offset_B))
      return false;

   struct hk_cs *cs = cmd->current_cs.gfx;
   if (unlikely(cs != fast->cs))
      return false;
   if (fast->is_native_agx3) {
      if (unlikely(!fast->emit_restart_record &&
                   hk_g17p_restart_state_needed(false, cs->restart_index_set,
                                                cs->restart_index,
                                                fast->restart_index)))
         return false;
   } else if (unlikely(fast->restart_enable &&
                       (!cs->restart_index_set ||
                        cs->restart_index != fast->restart_index))) {
      return false;
   }

   uint8_t *out;
   if (!hk_agx3_fast_direct_draw_begin(cmd, true, 48, &out))
      return false;

   if (fast->is_native_agx3) {
      const uint64_t ib = fast->index_buffer.addr + offset_B;
      const uint64_t rem_B = range_B - offset_B;
      const uint64_t max_dwords_B = (uint64_t)UINT32_MAX * 4;
      const uint64_t dwords =
         rem_B >= max_dwords_B ? (uint64_t)UINT32_MAX
                               : (rem_B + (ib & 3) + 3) >> 2;
      uint32_t w[9];
      unsigned n = 0;
      if (unlikely(fast->emit_restart_record)) {
         w[n++] = UINT32_C(0x40000001);
         w[n++] = fast->restart_index;
      }
      w[n++] = fast->draw_header_word | (uint32_t)((ib >> 32) & 0xff);
      w[n++] = (uint32_t)ib;
      w[n++] = indexCount;
      w[n++] = instanceCount;
      w[n++] = (uint32_t)vertexOffset;
      w[n++] = (uint32_t)((dwords > UINT32_MAX ? UINT32_MAX : dwords) - 1);
      w[n++] = (uint32_t)((ib >> 40) & 0xff);
      memcpy(out, w, n * sizeof(uint32_t));
      out += n * sizeof(uint32_t);
   } else {
      struct agx_draw draw = agx_draw_indexed(
         indexCount, instanceCount, firstIndex, vertexOffset, 0,
         fast->index_buffer.addr, fast->index_buffer.range, fast->index_size,
         fast->restart_enable);
      out = (uint8_t *)agx_vdm_draw(
         (uint32_t *)out,
         agx_vdm_index_list_record_chip(hk_cmd_buffer_device(cmd)->dev.chip),
         draw, (enum agx_primitive)fast->topology, fast->restart_index);
   }

   hk_agx3_fast_direct_draw_finish(cmd, fast->cs, out, indexCount,
                                   instanceCount);
   return true;
}

static __attribute__((hot)) void
hk_draw_impl(struct hk_cmd_buffer *cmd, uint16_t draw_id, struct agx_draw draw_,
             struct hk_robust_index_batch *batch)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* Filter trivial draws so we don't need to worry about null index buffers */
   if (!agx_is_indirect(draw_.b) &&
       (draw_.b.count[0] == 0 || draw_.b.count[1] == 0))
      return;

   /* This draw consumes the dirty state the cached direct draw relies on
    * seeing; it re-arms at the end if it is a plain direct draw. */
   hk_agx3_direct_draw_fast_drop(&cmd->state.gfx);

   /* G17P: before anything is recorded for the draw, order a transfer the
    * application did not order before graphics work if the draw may access
    * what it wrote (hk_xfer_check_draw_slow()). */
   if (agx_is_indirect(draw_.b))
      hk_xfer_check_draw(cmd, draw_.b.ptr,
                         draw_.b.ptr + (draw_.indexed ? 5 : 4) * 4);
   else
      hk_xfer_check_draw(cmd, 0, 0);

   hk_g17p_note_depth_use(cmd);

   draw_.restart = dyn->ia.primitive_restart_enable && draw_.indexed;
   draw_.index_size = cmd->state.gfx.index.size;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Null index bindings execute the requested vertices, all with index zero.
    * Normalize before native admission and conditional draw lowering, as the
    * older path does in hk_needs_index_robustness. The one-dword range bounds
    * hardware fetches to the zero page; it is not a count limit.
    */
   if (agx_chip_agx3_path(dev->dev.chip) &&
       draw_.indexed && draw_.index_buffer_range_B == 0) {
      draw_.index_buffer = AGX_ZERO_PAGE_ADDRESS;
      draw_.index_buffer_range_B = 4;
      draw_.start = 0;
   }
   const struct agx_draw api_draw = draw_;
   bool conditional_direct_indexed = false;
   const uint64_t primitive_bound =
      agx_chip_native_or_m5(dev->dev.chip)
         ? hk_draw_primitive_bound(cmd, &api_draw) : 0;

   /* There is no native conditional-render packet on AGX. Lower the command
    * to the API's indirect record and let an ordered compute kernel either
    * copy it or zero its counts from the execution-time predicate. This also
    * predicates IA/pipeline-stat accounting and every later geometry lowering
    * because they all consume the patched record. */
   if (hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                        cmd->conditional_meta)) {
      uint64_t source = draw_.b.ptr;
      const uint32_t words = draw_.indexed ? 5 : 4;
      conditional_direct_indexed =
         draw_.indexed && !agx_is_indirect(draw_.b);

      if (!agx_is_indirect(draw_.b)) {
         uint32_t record[HK_CONDITIONAL_RENDER_MAX_WORDS];
         const uint32_t built = hk_conditional_render_direct_draw_record(
            record, draw_.indexed, draw_.b.count[0], draw_.b.count[1],
            draw_.start, (int32_t)draw_.index_bias, draw_.start_instance);
         assert(built == words);
         source = hk_pool_upload(cmd, record, words * sizeof(uint32_t), 4);
      }

      const uint64_t patched = hk_apply_conditional_rendering(
         cmd, source, words, AGX_BARRIER_ALL | AGX_PREGFX);
      if (!patched)
         return;

      draw_ = draw_.indexed
                 ? agx_draw_indexed_indirect(
                      patched, draw_.index_buffer,
                      draw_.index_buffer_range_B, draw_.index_size,
                      draw_.restart)
                 : agx_draw_indirect(patched);
   }

   uint64_t stat_ia_verts = AGX_SCRATCH_PAGE_ADDRESS;
   uint64_t stat_ia_prims = AGX_SCRATCH_PAGE_ADDRESS;
   uint64_t stat_vs_inv = AGX_SCRATCH_PAGE_ADDRESS;
   uint64_t stat_c_inv = AGX_SCRATCH_PAGE_ADDRESS;
   uint64_t stat_c_prims = AGX_SCRATCH_PAGE_ADDRESS;
   bool ia_stats = false;
   if (unlikely(cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags)) {
      stat_ia_verts = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT);
      stat_ia_prims = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT);
      stat_vs_inv = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT);
      stat_c_inv = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT);
      stat_c_prims = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT);
      ia_stats = hk_stat_enabled(stat_ia_verts) ||
                 hk_stat_enabled(stat_ia_prims) ||
                 hk_stat_enabled(stat_vs_inv) ||
                 hk_stat_enabled(stat_c_inv) || hk_stat_enabled(stat_c_prims);
   }
   /* Validate the native index domain before robustness or geometry lowering
    * can introduce a pre-render compute dispatch.  Robust draws keep their
    * application range for the ordered GPU-side bounds pass, which shadows the
    * in-range indices and pads the overread with zero indices; only draws
    * that reach the native Index List unmodified prove their complete span
    * here. */
   /* Geometry and software tessellation run the vertex shader in compute,
    * which fetches indices robustly like on every other generation. */
   const bool software_index_fetch =
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] ||
      cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL];
   /* A direct draw of a topology without adjacency reaches
    * hk_g17p_emit_draw() with these very values, unless it turns out to
    * need index robustness (hk_flush_gfx_state()) and takes the robust path
    * instead. hk_g17p_emit_draw() checks the range as it encodes it, so
    * checking it here as well, and evaluating robustness for that, would do
    * both twice for every such draw. */
   if (agx_chip_native_agx3(dev->dev.chip) && draw_.indexed &&
       !software_index_fetch &&
       (agx_is_indirect(draw_.b) ||
        mesa_prim_has_adjacency(
           vk_topology_to_mesa(dyn->ia.primitive_topology)))) {
      uint64_t address;
      uint32_t size_word;
      const bool valid_index_size =
         draw_.index_size == AGX_INDEX_SIZE_U8 ||
         draw_.index_size == AGX_INDEX_SIZE_U16 ||
         draw_.index_size == AGX_INDEX_SIZE_U32;
      struct agx_draw robust_draw = draw_;
      const bool robust_index = hk_needs_index_robustness(
         cmd, &robust_draw, conditional_direct_indexed ? &api_draw : NULL);
      const bool conditional_direct_in_bounds =
         !conditional_direct_indexed || robust_index ||
         (valid_index_size &&
          agx_vdm_hal200_index_range(
             api_draw.index_buffer, api_draw.index_buffer_range_B,
             api_draw.start, api_draw.b.count[0],
             agx_index_size_to_B(api_draw.index_size), &address, &size_word));
      /* A tessellated draw's vertex shader fetches its indices in compute,
       * but they still have to be in range. */
      if (!valid_index_size ||
          (agx_is_indirect(draw_.b)
              ? (!draw_.b.ptr || !draw_.index_buffer ||
                 draw_.index_buffer_range_B == 0 ||
                 !conditional_direct_in_bounds)
              : !robust_index &&
                   !agx_vdm_hal200_index_range(
                      draw_.index_buffer, draw_.index_buffer_range_B,
                      draw_.start, draw_.b.count[0],
                      agx_index_size_to_B(draw_.index_size), &address,
                      &size_word))) {
         mesa_loge("native G17P indexed draw requires a valid "
                   "uint8/uint16/uint32 range");
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   }

   hk_foreach_view(cmd) {
      struct agx_draw draw = draw_;
      bool needs_idx_robust = false;
      bool g17p_native_bind_tail_emitted = false;
      struct hk_cs *cs =
         hk_flush_gfx_state(cmd, draw_id, &draw, &needs_idx_robust,
                            &g17p_native_bind_tail_emitted,
                            conditional_direct_indexed ? &api_draw : NULL,
                            batch);
      /* If we failed to allocate a control stream, we've already lost the
       * device. Just drop the draw so we don't crash.
       */
      if (!cs)
         return;
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      if (unlikely(!cmd->state.gfx.render.first_draw_seen))
         hk_g17p_note_first_draw(cmd, cs, draw_);

      /* Each view's draw counts: multiview replays the draw per view. */
      cs->g17p_primitive_bound =
         primitive_bound > UINT64_MAX - cs->g17p_primitive_bound
            ? UINT64_MAX
            : cs->g17p_primitive_bound + primitive_bound;

      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      bool geom = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
      bool tess = cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL];
      bool adj =
         dyn->ia.primitive_topology >=
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY &&
         dyn->ia.primitive_topology <=
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
      adj &= !geom;
      needs_idx_robust &= !adj;

      struct hk_cs *ccs = NULL;
      uint8_t *out = cs->current;
      assert(cs->current + 0x1000 < cs->end);

      if (tess && HK_PERF(dev, NOTESS))
         continue;

      cs->stats.calls++;
      hk_upload_stat(cmd, draws, 1);

      /* Without geometry or tessellation the primitives generated are the
       * assembled primitives, counted like the clipper statistic; the
       * tessellator and the geometry pipeline count their own outputs. */
      const uint64_t prims_generated = hk_prims_generated_addr(cmd, 0);
      const bool tess_batch =
         tess && hk_tess_batchable(
                    dev->dev.chip, draw, geom,
                    cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags ||
                       prims_generated);

      if (geom || tess) {
         /* A batched draw's stages join the pending ones (hk_launch_tess()). */
         cmd->tess_batch.recording = tess_batch;
         ccs =
            hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
         cmd->tess_batch.recording = false;
         if (!ccs)
            return;
      }

      if (ia_stats) {
         hk_ia_update(cmd, draw, stat_ia_verts, stat_ia_prims, stat_vs_inv,
                      stat_c_prims, stat_c_inv);
      }

      if (prims_generated && !geom && !tess) {
         hk_ia_update(cmd, draw, AGX_SCRATCH_PAGE_ADDRESS,
                      AGX_SCRATCH_PAGE_ADDRESS, AGX_SCRATCH_PAGE_ADDRESS,
                      AGX_SCRATCH_PAGE_ADDRESS, prims_generated);
      }

      if (tess) {
         cmd->state.gfx.tess.tes_direct_threads =
            hk_tes_direct_query_threads(cmd, draw);
         draw = hk_launch_tess(cmd, ccs, draw, geom ? 0 : stat_c_prims,
                               geom ? 0 : stat_c_inv,
                               geom ? 0 : prims_generated, tess_batch);
      }

      if (geom)
         draw = hk_launch_gs_prerast(cmd, ccs, draw);

      if (adj) {
         assert(!geom && "geometry shaders handle adj directly");
         enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);

         if (draw.restart) {
            draw = hk_draw_without_restart(cmd, draw, 1);
            prim = u_decomposed_prim(prim);
         }

         if (agx_is_indirect(draw.b)) {
            const size_t size = sizeof(VkDrawIndexedIndirectCommand);
            static_assert(sizeof(VkDrawIndexedIndirectCommand) >
                             sizeof(VkDrawIndirectCommand),
                          "allocation size is conservative");

            uint64_t out_draw = hk_pool_alloc(cmd, size, 4).gpu;
            struct hk_device *dev = hk_cmd_buffer_device(cmd);

            if (agx_chip_agx3_path(dev->dev.chip)) {
               /* As in the direct case above, a G17P hardware vertex shader
                * never sees the prolog's remap, so the mapping has to reach
                * the input assembler as real indices.  The output count is
                * only known once the GPU has read the indirect command, so
                * the kernel allocates the index buffer from the heap and
                * names it in the indexed indirect draw it writes. */

               libagx_write_adj_indices_indirect(
                  cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX,
                  hk_heap(cmd), draw.b.ptr, out_draw,
                  draw.indexed ? draw.index_buffer : 0,
                  draw.indexed ? agx_draw_index_range_el(draw) : 0,
                  draw.indexed ? agx_index_size_to_B(draw.index_size) : 0,
                  prim);

               draw = agx_draw_indexed_indirect(out_draw, hk_heap_base(cmd),
                                                hk_heap_size(cmd),
                                                AGX_INDEX_SIZE_U32, false);
            } else {
               struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

               libagx_draw_without_adj(
                  cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, out_draw,
                  draw.b.ptr, desc->root.draw.vertex_params, draw.index_buffer,
                  draw.indexed ? agx_draw_index_range_el(draw) : 0,
                  draw.indexed ? agx_index_size_to_B(draw.index_size) : 0,
                  prim);

               draw = agx_draw_indirect(out_draw);
            }
         } else {
            unsigned count = libagx_remap_adj_count(draw.b.count[0], prim);
            struct hk_device *dev = hk_cmd_buffer_device(cmd);

            /* Software indexing hands the remap to the VS prolog, which a G17P
             * hardware vertex shader never observes: it reads its invocation
             * index straight from SR 0xdd rather than the
             * AGX_ABI_VIN_VERTEX_ID the prolog exports, so every adjacency
             * draw fetched in[i] where it owed in[map(i)].  Materialise the
             * mapping as an index buffer instead and let the input assembler
             * apply it, which is the one path the vertex stage does see. */
            if (count > 0 &&
                agx_chip_agx3_path(dev->dev.chip)) {
               unsigned ib_B = count * sizeof(uint32_t);
               uint64_t ib = hk_pool_alloc(cmd, ib_B, 4).gpu;

               /* Take the index buffer straight off the draw rather than out
                * of poly_vertex_params, which is only uploaded when the linked
                * vertex shader asked for software indexing. */
               libagx_write_adj_indices(
                  cmd, agx_1d(count), AGX_BARRIER_ALL | AGX_PREGFX, ib,
                  draw.indexed ? agx_draw_index_buffer(draw) : 0,
                  draw.indexed ? agx_draw_index_range_el(draw) : 0, count,
                  draw.indexed ? agx_index_size_to_B(draw.index_size) : 0,
                  draw.indexed ? draw.index_bias : draw.start, prim);

               draw = agx_draw_indexed(count, draw.b.count[1], 0, 0,
                                       draw.start_instance, ib, ib_B,
                                       AGX_INDEX_SIZE_U32, false);
            } else {
               draw = (struct agx_draw){
                  .b = agx_3d(count, draw.b.count[1], 1),
               };
            }
         }
      }

      /* Geometry, tessellation and adjacency lowering can turn a nonempty API
       * draw into a direct raster draw with no complete output primitives.
       * There is no draw packet to encode in that case. The pre-raster work,
       * including any shader side effects, has already been recorded above. */
      if (!agx_is_indirect(draw.b) &&
          (draw.b.count[0] == 0 || draw.b.count[1] == 0)) {
         /* The bind tail was already published before lowering determined
          * there were no complete primitives. Its selector word must still
          * be present, even though no Index List follows it. */
         if (agx_chip_native_agx3(dev->dev.chip) &&
             g17p_native_bind_tail_emitted) {
            struct agx_ptr state = hk_pool_vdm_alloc(cmd, 8, 4);
            uint32_t offset;
            if (!state.cpu || !hk_g17p_upload_draw_indices(
                   state.cpu, 8, state.gpu, cs->scissor.size,
                   cs->depth_bias.size, MAX2(dyn->vp.viewport_count, 1),
                   &offset)) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
            memcpy(out, &offset, sizeof(offset));
            out += sizeof(offset);
            cs->current = out;
         }
         continue;
      }

      /* hk_g17p_emit_draw() validates a direct draw as it encodes it, and the
       * robust-index rewrite path validates its GPU-generated direct draw
       * independently of the native indirect packet's dword ceiling. */
      enum agx_primitive topology = cmd->state.gfx.topology;
      /* Admit with the chip whose Index List words agx_vdm_draw() writes
       * below (G18G writes G17G's), not the raw chip. */
      if (!needs_idx_robust &&
          (!agx_chip_native_agx3(dev->dev.chip) || agx_is_indirect(draw.b)) &&
          !agx_vdm_draw_supported(agx_vdm_index_list_record_chip(dev->dev.chip),
                                  draw, topology)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      if (needs_idx_robust) {
         assert(!geom && !tess && !adj);
         perf_debug(cmd, "lowering robust index buffer");

         /* The kernel writes the M5 Index List into a slot reserved after
          * this point; its restart state goes before it. */
         if (agx_chip_hal300_path(dev->dev.chip) && draw.restart)
            out = hk_m5_emit_restart_index(cmd, cs, out, draw);
         cs->current = out;

         draw = hk_draw_as_indexed_indirect(cmd, draw);
         if (!hk_robust_index_rewrite_admitted(dev, draw, topology)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }

         hk_emit_robust_index(cmd, cs, draw, topology,
                              g17p_native_bind_tail_emitted, batch);
         /* G17P: its GPU-written indexed indirect packets set the restart
          * index. M5: for an empty draw the kernel writes a Stream Link over
          * the slot, which counts as a link (hk_cmd_buffer.c). */
         if (agx_chip_agx3_path(dev->dev.chip))
            cs->restart_index_set = false;
      } else {
         if (agx_chip_native_agx3(dev->dev.chip)) {
            if (!hk_g17p_emit_draw(cmd, cs, out, draw, topology,
                                   g17p_native_bind_tail_emitted))
               return;
         } else {
            /* HAL300 direct Index Lists consume persistent restart state;
             * the indirect packet carries its own state update. Geometry
             * may have synthesized an index width unrelated to the API IB. */
            if (agx_chip_hal300_path(dev->dev.chip) && draw.indexed &&
                draw.restart && !agx_is_indirect(draw.b))
               out = hk_m5_emit_restart_index(cmd, cs, out, draw);
            cs->current = (void *)agx_vdm_draw(
               (uint32_t *)out, agx_vdm_index_list_record_chip(dev->dev.chip),
               draw, topology, hk_draw_restart_index(cmd, draw));
            /* The indirect packet's own state update replaced it. */
            if (agx_chip_hal300_path(dev->dev.chip) && draw.indexed &&
                agx_is_indirect(draw.b))
               cs->restart_index_set = false;
         }
      }

      if (unlikely(hk_attachmentless_render(cs)))
         hk_note_attachmentless_draws(cmd, cs, 1);
      hk_note_pre_raster_images(cmd, cs);
      hk_m5_note_render_resources(cmd, cs);
      if (unlikely(dev->frame_anatomy)) {
         hk_frame_anatomy_note_fs(cs, hk_bound_fs(cmd));
         hk_frame_anatomy_note_vs(cs, hk_bound_hw_vs(&cmd->state.gfx));
         hk_frame_anatomy_note_m5_fragment(cs);
      }
      cs->stats.cmds++;

      if (draw_id == 0 && !agx_is_indirect(draw.b) &&
          cmd->state.gfx.linked[MESA_SHADER_VERTEX] !=
             cmd->state.gfx.direct_draw_fast.unsupported_linked_vs)
         hk_agx3_arm_direct_draw_fast(cmd, cs, draw_id, draw, needs_idx_robust,
                                      geom, tess, adj);
   }
}

static __attribute__((hot)) void
hk_draw(struct hk_cmd_buffer *cmd, uint16_t draw_id, struct agx_draw draw)
{
   hk_draw_impl(cmd, draw_id, draw, NULL);
}

/* Record the VDM mesh launch of a draw whose object program, root and
 * object parameters are already set up. */
static void
hk_record_mesh_launch(struct hk_cmd_buffer *cmd, uint32_t draw_id)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_mesh_info *mesh_info =
      &hk_main_mesh_variant(gfx->shaders[MESA_SHADER_MESH])->info.mesh;
   gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_MESH);
   hk_g17p_note_depth_use(cmd);
   struct agx_draw dummy = {.b = agx_1d(3)};
   bool robust = false, tail = false;
   struct hk_cs *cs = hk_flush_gfx_state(cmd, draw_id, &dummy, &robust,
                                         &tail, NULL, NULL);
   if (!cs || vk_command_buffer_has_error(&cmd->vk))
      return;

   cs->g17p_primitive_bound = UINT64_MAX;
   cs->g17p_mesh_output = true;

   if (tail) {
      uint32_t draw_state_offset;
      if (!hk_g17p_draw_state_offset(cmd, cs, &draw_state_offset)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      memcpy(cs->current, &draw_state_offset, sizeof(draw_state_offset));
      cs->current += sizeof(draw_state_offset);
   }
   struct agx_vdm_mesh_dispatch_info dispatch = {
      .threads = {3, 1, 1}, .local_size = {3, 1, 1},
      .primitive = mesh_info->prim == MESA_PRIM_POINTS ? 0
                 : mesh_info->prim == MESA_PRIM_LINES  ? 1 : 6,
   };
   if (!agx_vdm_mesh_dispatch_pack(dev->dev.chip, &dispatch, cs->current)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   cs->current += AGX_VDM_MESH_DISPATCH_LENGTH;
   cs->stats.calls++;
   hk_upload_stat(cmd, draws, 1);
   hk_note_attachmentless_draws(cmd, cs, 1);
   hk_note_pre_raster_images(cmd, cs);
   hk_m5_note_render_resources(cmd, cs);
   cs->stats.cmds++;
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
   gfx->dirty = gfx->shaders_dirty = gfx->linked_dirty = 0;
   hk_root_mark_clean(&gfx->descriptors);
}

/* A known grid's entries are allocated at recording (a large allocation gets
 * its own BO); a grid only the GPU knows allocates them from the geometry
 * heap. */
#define HK_TASK_POOL_ENTRIES_B (1u << 30)

/* The software task stage's pre-graphics work for one draw: resolve the grid
 * on the GPU if needed, then run the task kernel. Uses the uploaded root. */
static void
hk_dispatch_task_kernel(struct hk_cmd_buffer *cmd, struct hk_shader *task,
                        uint64_t record, uint64_t grid, const uint32_t *cpu_grid,
                        uint32_t draw_id, uint64_t count_address,
                        bool conditional, bool gpu_setup, bool pool_entries)
{
   struct hk_cs *ccs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   if (!ccs)
      return;
   if (gpu_setup) {
      libagx_task_setup(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, record,
                        grid, count_address,
                        conditional ? cmd->state.conditional.address : 0,
                        pool_entries ? 0 : hk_heap(cmd), draw_id,
                        conditional && cmd->state.conditional.inverted);
   }
   ccs = hk_refresh_pre_gfx_cs(cmd, ccs);
   if (!ccs)
      return;
   const uint16_t *wg = task->b.info.workgroup_size;
   struct agx_grid task_grid = gpu_setup
      ? agx_grid_indirect(record + offsetof(struct libagx_task_record, dispatch))
      : agx_3d(cpu_grid[0] * wg[0], cpu_grid[1] * wg[1], cpu_grid[2] * wg[2]);
   hk_dispatch_with_local_size(cmd, ccs, task, task_grid,
                               agx_workgroup(wg[0], wg[1], wg[2]));

   /* The launch ends in a weak ordering record, which doesn't make the
    * entries visible to the mesh draws that read them; strengthen it into a
    * cache flush, as a barrier does, including its patch site. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool alias_scope = hk_cmd_alias_scope(cmd);
   if (!ccs->g18_dispatch_sealed &&
       hk_cdm_visibility_flush_needed(dev, ccs, alias_scope)) {
      hk_ensure_cs_has_space(cmd, ccs, AGX3_CDM_BARRIER_SIZE);
      hk_cdm_visibility_flush(dev, ccs, alias_scope);
   }
   if (!alias_scope)
      hk_cdm_note_alias_site(cmd, ccs);
}

/* G17P software task stage. The task shader runs as a compute kernel in the
 * pre-graphics stream and writes each workgroup's child grid and payload to
 * its entry of a task record (struct libagx_task_record); the mesh shader's
 * object then launches every task's children in task order and each mesh
 * workgroup finds its task (hk_shader.c, hk_g17p_mesh_task_record()). A grid,
 * draw count or predicate in GPU memory is resolved by libagx_task_setup. */
static void
hk_draw_mesh_sw_task(struct hk_cmd_buffer *cmd, uint64_t grid,
                     const uint32_t *cpu_grid, uint32_t draw_id,
                     uint64_t count_address)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *task_api = gfx->shaders[MESA_SHADER_TASK];
   struct hk_shader *task = &task_api->variants[0];
   const struct hk_mesh_info *mesh_info =
      &hk_main_mesh_variant(gfx->shaders[MESA_SHADER_MESH])->info.mesh;

   hk_xfer_check_draw(cmd, grid, grid + 3 * sizeof(uint32_t));
   if (count_address)
      hk_xfer_check_draw(cmd, count_address, count_address + sizeof(uint32_t));

   const bool conditional = hk_conditional_render_is_active(
      &cmd->state.conditional, cmd->in_meta, cmd->conditional_meta);
   struct libagx_task_record rec = {
      .stride_B = task->info.mesh.payload_size_B,
      .mesh_threads = mesh_info->local_size[0] * mesh_info->local_size[1] *
                      mesh_info->local_size[2],
   };
   const uint64_t tasks = cpu_grid
      ? (uint64_t)cpu_grid[0] * cpu_grid[1] * cpu_grid[2] : 0;
   const bool pool_entries =
      cpu_grid && tasks * rec.stride_B <= HK_TASK_POOL_ENTRIES_B;
   const bool gpu_setup = !pool_entries || count_address || conditional;
   if (pool_entries) {
      struct agx_ptr entries = hk_pool_alloc(cmd, tasks * rec.stride_B, 16);
      if (!entries.cpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      /* Pool memory is recycled from earlier command buffers. A task entry
       * must not carry an earlier draw's bytes into this one: start every
       * entry, its payload included, from zero, as a fresh allocation does.
       */
      memset(entries.cpu, 0, tasks * rec.stride_B);
      rec.entries = entries.gpu;
      rec.task_count = tasks;
      for (unsigned i = 0; i < 3; ++i)
         rec.dispatch[i] = cpu_grid[i];
   }
   if (!pool_entries && !hk_cmd_ensure_geometry_heap(cmd))
      return;
   const uint64_t record = hk_pool_upload(cmd, &rec, sizeof(rec), 16);
   if (!record) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   struct hk_descriptor_state *desc = &gfx->descriptors;
   desc->root.mesh_task_flag = record;
   desc->root.mesh_grid_addr = grid;
   desc->root.mesh_draw_id = draw_id;
   desc->root.mesh_launch = 0;
   hk_root_mark_dirty(desc);
   gfx->mesh.grid = grid;

   /* The children are known only on the GPU: record the launches for up to
    * HK_MESH_LAUNCHES_MAX * HK_MESH_LAUNCH_WGS mesh workgroups; the objects of
    * launches past the last row publish none. Flushing the first uploads the
    * root the task kernel reads. */
   for (uint32_t launch = 0; launch < HK_MESH_LAUNCHES_MAX; ++launch) {
      const struct {
         uint64_t record;
         uint32_t launch, pad;
      } params = {record, launch};
      gfx->mesh.object_params = hk_pool_upload(cmd, &params, sizeof(params), 8);
      if (desc->root.mesh_launch != launch) {
         desc->root.mesh_launch = launch;
         hk_root_mark_dirty(desc);
      }
      hk_record_mesh_launch(cmd, draw_id);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      if (launch == 0)
         hk_dispatch_task_kernel(cmd, task, record, grid, cpu_grid, draw_id,
                                 count_address, conditional, gpu_setup,
                                 pool_entries);
   }
}

/* A G17P mesh draw without a task stage. The predicated object publishes one
 * launch's rows of the grid (HK_MESH_LAUNCH_WGS): a grid known at recording
 * takes exactly the launches it needs, one in GPU memory the most it can. */
static void
hk_draw_mesh_g17p(struct hk_cmd_buffer *cmd, uint64_t grid,
                  const uint32_t *cpu_grid, uint32_t draw_id,
                  uint64_t count_address)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   hk_xfer_check_draw(cmd, grid, grid + 3 * sizeof(uint32_t));
   if (count_address)
      hk_xfer_check_draw(cmd, count_address, count_address + sizeof(uint32_t));
   const bool conditional = hk_conditional_render_is_active(
      &cmd->state.conditional, cmd->in_meta, cmd->conditional_meta);

   gfx->mesh.grid = grid;
   if (desc->root.mesh_grid_addr != grid || desc->root.mesh_draw_id != draw_id) {
      desc->root.mesh_grid_addr = grid;
      desc->root.mesh_draw_id = draw_id;
      hk_root_mark_dirty(desc);
   }
   /* A grid that fits one launch goes out as it is (hk_mesh_launch_whole()). */
   const bool whole = cpu_grid &&
      (uint64_t)cpu_grid[0] * cpu_grid[1] * cpu_grid[2] <= HK_MESH_LAUNCH_WGS &&
      cpu_grid[1] <= HK_MESH_LAUNCH_MAX_Y;
   if (desc->root.mesh_whole != whole) {
      desc->root.mesh_whole = whole;
      hk_root_mark_dirty(desc);
   }
   const uint32_t launches = !cpu_grid ? HK_MESH_LAUNCHES_MAX
      : whole ? 1
      : DIV_ROUND_UP((uint64_t)cpu_grid[1] * cpu_grid[2],
                     hk_mesh_launch_rows(cpu_grid[0]));
   for (uint32_t launch = 0; launch < launches; ++launch) {
      const struct {
         uint64_t grid, count, predicate;
         uint32_t draw_id, inverted, launch, pad;
      } params = {grid, count_address,
         conditional ? cmd->state.conditional.address : 0,
         draw_id, conditional && cmd->state.conditional.inverted, launch};
      gfx->mesh.object_params = hk_pool_upload(cmd, &params, sizeof(params), 8);
      if (desc->root.mesh_launch != launch) {
         desc->root.mesh_launch = launch;
         hk_root_mark_dirty(desc);
      }
      hk_record_mesh_launch(cmd, draw_id);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
   }
}

static void
hk_draw_mesh_native(struct hk_cmd_buffer *cmd, uint64_t grid,
                    const uint32_t *cpu_grid, uint32_t draw_id,
                    uint64_t count_address)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (unlikely(gfx->sparse_bda_free_stages) &&
       p_atomic_read(&hk_device_physical(dev)->sparse_bda_residency)) {
      u_foreach_bit(stage, gfx->sparse_bda_free_stages)
         hk_cmd_bind_graphics_shader(cmd, stage, gfx->shaders[stage]);
   }
   struct hk_api_shader *task_api = gfx->shaders[MESA_SHADER_TASK];
   const bool sw_task = task_api && agx_chip_gen1_mesh(dev->dev.chip);
   if (!gfx->shaders[MESA_SHADER_MESH] ||
       (task_api && !sw_task && !agx_chip_g17_m5(dev->dev.chip)) ||
       (!agx_chip_gen1_mesh(dev->dev.chip) &&
        (!agx_chip_g17_m5(dev->dev.chip) ||
         !(dev->dev.params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2)))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (sw_task) {
      hk_draw_mesh_sw_task(cmd, grid, cpu_grid, draw_id, count_address);
      return;
   }
   if (agx_chip_gen1_mesh(dev->dev.chip)) {
      hk_draw_mesh_g17p(cmd, grid, cpu_grid, draw_id, count_address);
      return;
   }
   gfx->mesh.grid = grid;
   hk_xfer_check_draw(cmd, grid, grid + 3 * sizeof(uint32_t));
   if (count_address)
      hk_xfer_check_draw(cmd, count_address, count_address + sizeof(uint32_t));
   

   const bool conditional = hk_conditional_render_is_active(
      &cmd->state.conditional, cmd->in_meta, cmd->conditional_meta);
   const struct hk_mesh_info *mesh_info =
      &hk_main_mesh_variant(gfx->shaders[MESA_SHADER_MESH])->info.mesh;
   const struct hk_shader *task = task_api ? &task_api->variants[0] : NULL;
   /* A task draw whose grid, draw count or predicate lives in GPU memory is
    * recorded with one object workgroup; libagx_m5_task_dispatch patches the
    * object thread counts before the render and publishes whether the draw
    * executes (hk_m5_task_predicate). */
   const bool task_gpu_dispatch = task_api &&
      (!cpu_grid || count_address || conditional);
   uint64_t task_flag = 0;
   if (task) {
      if (!task->only_linked) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      /* Only a task and mesh shader compiled together leave the grid record
       * out, and those are only drawn together (hk_m5_no_grid_record()). */
      assert(task->info.mesh.m5_no_grid_record ==
             mesh_info->m5_no_grid_record);
      if (task_gpu_dispatch) {
         struct agx_ptr flag = hk_pool_alloc(cmd, 4, 4);
         if (!flag.cpu) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         task_flag = flag.gpu;
         for (unsigned i = 0; i < 3; ++i)
            gfx->mesh.task_grid[i] = 1;
      } else {
         memcpy(gfx->mesh.task_grid, cpu_grid, sizeof(gfx->mesh.task_grid));
      }
   }
   gfx->mesh.grid = grid;
   /* Only a stage that reads gl_DrawID or gl_NumWorkGroups needs the root
    * republished per draw; others keep the bound root. With a task stage,
    * the API grid belongs to the task shader. */
   struct hk_descriptor_state *desc = &gfx->descriptors;
   if (task && desc->root.mesh_task_flag != task_flag) {
      desc->root.mesh_task_flag = task_flag;
      hk_root_mark_dirty(desc);
   }
   if ((mesh_info->reads_num_workgroups ||
        (task && task->info.mesh.reads_num_workgroups)) &&
       desc->root.mesh_grid_addr != grid) {
      desc->root.mesh_grid_addr = grid;
      hk_root_mark_dirty(desc);
   }
   if ((mesh_info->reads_draw_id || (task && task->info.mesh.reads_draw_id)) &&
       desc->root.mesh_draw_id != draw_id) {
      desc->root.mesh_draw_id = draw_id;
      hk_root_mark_dirty(desc);
   }
   gfx->mesh.object_params = 0;
   if (!task && (agx_chip_gen1_mesh(dev->dev.chip) || count_address || conditional)) {
      const struct {
         uint64_t grid, count, predicate;
         uint32_t draw_id, inverted;
      } params = {grid, count_address,
         conditional ? cmd->state.conditional.address : 0,
         draw_id, conditional && cmd->state.conditional.inverted};
      gfx->mesh.object_params = hk_pool_upload(cmd, &params, sizeof(params), 8);
   }
   gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_MESH);
   hk_g17p_note_depth_use(cmd);
   struct agx_draw dummy = {.b = agx_1d(3)};
   bool robust = false, tail = false;
   struct hk_cs *cs = hk_flush_gfx_state(cmd, draw_id, &dummy, &robust,
                                         &tail, NULL, NULL);
   if (!cs || vk_command_buffer_has_error(&cmd->vk))
      return;

   cs->g17p_primitive_bound = UINT64_MAX;

   if (tail) {
      uint32_t draw_state_offset;
      if (!hk_g17p_draw_state_offset(cmd, cs, &draw_state_offset)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      memcpy(cs->current, &draw_state_offset, sizeof(draw_state_offset));
      cs->current += sizeof(draw_state_offset);
   }
   /* The record is an Index List block; its Primitive field must name the
    * mesh output topology. With the triangle value, point and line meshes
    * of 22 or more primitives (more than 64 bytes at three index bytes per
    * primitive) lost primitives on hardware. */
   struct agx_vdm_mesh_dispatch_info dispatch = {
      .threads = {3, 1, 1}, .local_size = {3, 1, 1},
      .primitive = mesh_info->prim == MESA_PRIM_POINTS ? 0
                 : mesh_info->prim == MESA_PRIM_LINES  ? 1 : 6,
   };
   if (task) {
      for (unsigned i = 0; i < 3; ++i) {
         const uint64_t threads =
            (uint64_t)gfx->mesh.task_grid[i] * task->b.info.workgroup_size[i];
         if (!threads || threads > UINT32_MAX) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         dispatch.threads[i] = threads;
         dispatch.local_size[i] = task->b.info.workgroup_size[i];
      }
   }
   /* The record's object thread counts follow its header word. */
   const uint64_t dispatch_threads = hk_cs_current_addr(cs) + 4;
   if (!agx_vdm_mesh_dispatch_pack(dev->dev.chip, &dispatch, cs->current)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   cs->current += AGX_VDM_MESH_DISPATCH_LENGTH;
   if (task_gpu_dispatch) {
      libagx_m5_task_dispatch(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX,
                              dispatch_threads, task_flag, grid, count_address,
                              conditional ? cmd->state.conditional.address : 0,
                              draw_id,
                              conditional && cmd->state.conditional.inverted,
                              task->b.info.workgroup_size[0],
                              task->b.info.workgroup_size[1],
                              task->b.info.workgroup_size[2]);
   }
   if (task && !cmd->in_meta) {
      uint64_t stat = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT);
      if (hk_stat_enabled(stat)) {
         /* A native object program can execute more than once for the same
          * API workgroup. Count the effective launch once per view. */
         const uint32_t *size = task->info.mesh.local_size;
         libagx_m5_count_task_invocations(cmd, agx_1d(1),
            AGX_BARRIER_ALL | AGX_PREGFX, grid, task_flag, stat,
            size[0] * size[1] * size[2]);
      }
   }
   hk_m5_note_render_resources(cmd, cs);
   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note_fs(cs, hk_bound_fs(cmd));
      hk_frame_anatomy_note_vs(cs, hk_bound_hw_vs(gfx));
   }
   cs->stats.calls++;
   hk_upload_stat(cmd, draws, 1);
   hk_note_attachmentless_draws(cmd, cs, 1);
   hk_note_pre_raster_images(cmd, cs);
   cs->stats.cmds++;
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
   gfx->dirty = gfx->shaders_dirty = gfx->linked_dirty = 0;
   hk_root_mark_clean(&gfx->descriptors);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksEXT(VkCommandBuffer commandBuffer, uint32_t groupCountX,
                      uint32_t groupCountY, uint32_t groupCountZ)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (!groupCountX || !groupCountY || !groupCountZ)
      return;
   const uint32_t grid[4] = {groupCountX, groupCountY, groupCountZ, 0};
   const uint64_t grid_addr = hk_pool_upload(cmd, grid, sizeof(grid), 16);
   hk_foreach_view(cmd)
      hk_draw_mesh_native(cmd, grid_addr, grid, 0, 0);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksIndirectEXT(VkCommandBuffer commandBuffer, VkBuffer buffer,
                              VkDeviceSize offset, uint32_t drawCount,
                              uint32_t stride)
{
   VK_FROM_HANDLE(hk_buffer, src, buffer);
   const VkDrawIndirect2InfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
      .addressRange =
         {
            .address = hk_buffer_address_rw(src, offset),
            .stride = stride,
         },
      .drawCount = drawCount,
   };
   hk_CmdDrawMeshTasksIndirect2EXT(commandBuffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksIndirectCountEXT(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                   VkDeviceSize offset, VkBuffer countBuffer,
                                   VkDeviceSize countBufferOffset,
                                   uint32_t maxDrawCount, uint32_t stride)
{
   VK_FROM_HANDLE(hk_buffer, src, buffer);
   VK_FROM_HANDLE(hk_buffer, count, countBuffer);
   const VkDrawIndirectCount2InfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
      .addressRange =
         {
            .address = hk_buffer_address_rw(src, offset),
            .stride = stride,
         },
      .countAddressRange =
         {
            .address = hk_buffer_address_rw(count, countBufferOffset),
            .size = sizeof(uint32_t),
         },
      .maxDrawCount = maxDrawCount,
   };
   hk_CmdDrawMeshTasksIndirectCount2EXT(commandBuffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
           uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (likely(!HK_TEST_INDIRECTS &&
              hk_agx3_try_fast_direct_draw(cmd, vertexCount, instanceCount,
                                           firstVertex)))
      return;

   struct agx_draw draw;

   if (HK_TEST_INDIRECTS) {
      uint32_t data[] = {
         vertexCount,
         instanceCount,
         firstVertex,
         firstInstance,
      };

      draw = agx_draw_indirect(hk_pool_upload(cmd, data, sizeof(data), 4));
   } else {
      draw = (struct agx_draw){
         .b = agx_3d(vertexCount, instanceCount, 1),
         .start = firstVertex,
         .start_instance = firstInstance,
      };
   }

   hk_draw(cmd, 0, draw);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount, uint32_t firstInstance,
                   uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   for (unsigned i = 0; i < drawCount; ++i) {
      struct agx_draw draw = {
         .b = agx_3d(pVertexInfo->vertexCount, instanceCount, 1),
         .start = pVertexInfo->firstVertex,
         .start_instance = firstInstance,
      };

      hk_draw(cmd, i, draw);
      pVertexInfo = ((void *)pVertexInfo) + stride;
   }
}

static void
hk_draw_indexed(VkCommandBuffer commandBuffer, uint16_t draw_id,
                uint32_t indexCount, uint32_t instanceCount,
                uint32_t firstIndex, int32_t vertexOffset,
                uint32_t firstInstance)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct agx_draw draw;
   struct hk_addr_range buf = cmd->state.gfx.index.buffer;

   if (HK_TEST_INDIRECTS && draw_id == 0) {
      uint32_t data[] = {
         indexCount, instanceCount, firstIndex, vertexOffset, firstInstance,
      };
      uint64_t addr = hk_pool_upload(cmd, data, sizeof(data), 4);

      draw = agx_draw_indexed_indirect(addr, buf.addr, buf.range, 0, 0);
   } else {
      draw =
         agx_draw_indexed(indexCount, instanceCount, firstIndex, vertexOffset,
                          firstInstance, buf.addr, buf.range, 0, 0);
   }

   hk_draw(cmd, draw_id, draw);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                  uint32_t instanceCount, uint32_t firstIndex,
                  int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   const struct hk_agx3_direct_draw_fast *fast =
      &cmd->state.gfx.direct_draw_fast;

   /* Only an armed indexed emitter pays for the attempt; every other draw
    * keeps hk_draw_indexed()'s plain path. */
   if (!HK_TEST_INDIRECTS && fast->valid && fast->indexed &&
       hk_agx3_try_fast_direct_draw_indexed(cmd, indexCount, instanceCount,
                                            firstIndex, vertexOffset))
      return;

   hk_draw_indexed(commandBuffer, 0, indexCount, instanceCount, firstIndex,
                   vertexOffset, firstInstance);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount, uint32_t firstInstance,
                          uint32_t stride, const int32_t *pVertexOffset)
{
   for (unsigned i = 0; i < drawCount; ++i) {
      const int32_t vertex_offset =
         pVertexOffset != NULL ? *pVertexOffset : pIndexInfo->vertexOffset;

      hk_draw_indexed(commandBuffer, i, pIndexInfo->indexCount, instanceCount,
                      pIndexInfo->firstIndex, vertex_offset, firstInstance);

      pIndexInfo = ((void *)pIndexInfo) + stride;
   }
}

/* hk_draw_impl()'s normalisation of an API indirect draw on G17P. */
static inline void
hk_g17p_normalize_indirect_draw(const struct hk_cmd_buffer *cmd,
                                struct agx_draw *draw)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   draw->restart = dyn->ia.primitive_restart_enable && draw->indexed;
   draw->index_size = cmd->state.gfx.index.size;
   if (draw->indexed && draw->index_buffer_range_B == 0) {
      draw->index_buffer = AGX_ZERO_PAGE_ADDRESS;
      draw->index_buffer_range_B = 4;
      draw->start = 0;
   }
}

/*
 * Records of an indirect (multi-)draw on G17P or M5 whose draws would find nothing
 * to do in hk_draw_impl() / hk_flush_gfx_state() /
 * hk_flush_dynamic_state_slow() except their own publication: no dirty
 * dynamic, shader, link, root, descriptor or vertex-buffer state, and none of
 * the transformed, conditional, statistics, multiview, split or trace paths.
 * Ordinary emission also excludes robustness. In that state the general path
 * reduces to exactly the sequence
 * in hk_g17p_emit_indirect_record() -- stream space, the record's draw
 * parameters, the vertex-program publication (hk_agx3_publish_vertex_state())
 * when the vertex shader reads draw parameters, then the draw record
 * (hk_g17p_emit_draw()) -- so ordinary records are emitted directly, byte for
 * byte what the general path emits. With allow_robust, the first record has
 * already queued a repair job for this API multi-draw. The same proof admits
 * later records' state publication followed by a reserved repair slot instead
 * (hk_emit_robust_index); no other compute work or stream split intervenes.
 *
 * On M5 the general path also derives the HAL300 graphics core, which is then
 * the one the stream already latched (hk_cs.m5_ppp_emitted), so it emits
 * nothing there either.
 *
 * On AGX2, the indirect-count path checks this after its first ordinary draw.
 * Vertex and fragment state are then stable apart from per-draw uniforms.
 *
 * The check reads no per-record value except the indirect address, and
 * emitting a record changes none of what it reads, so a multi-draw checks it
 * once (draw is already normalised).  It has no side effects.
 */
static bool
hk_g17p_indirect_records_eligible(struct hk_cmd_buffer *cmd,
                                  const struct agx_draw *draw,
                                  bool allow_robust)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   assert(agx_is_indirect(draw->b));

   /* Nothing dirty: every state-derivation block of the general path is
    * then a no-op, and hk_flush_shaders() returns before doing anything. */
   if (gfx->shaders_dirty || gfx->linked_dirty || gfx->dirty ||
       hk_root_dirty(desc) || desc->push_dirty ||
       vk_dynamic_graphics_state_any_dirty(dyn) ||
       !gfx->fast_link_vs.valid || !gfx->fast_link_fs.valid ||
       hk_fs_clear_fill_stale(cmd, cmd->current_cs.gfx))
      return false;

   struct hk_api_shader *fs_obj = gfx->shaders[MESA_SHADER_FRAGMENT];
   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   if (!fs_obj || !gfx->shaders[MESA_SHADER_VERTEX] || !linked_vs ||
       !gfx->linked[MESA_SHADER_FRAGMENT] || linked_vs->sw_indexing ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] || gfx->render.view_mask ||
       mesa_prim_has_adjacency(
          vk_topology_to_mesa(dyn->ia.primitive_topology)))
      return false;

   struct hk_shader *fs = hk_bound_fs(cmd);
   if (fs &&
       ((fs->local_read_nir &&
         gfx->fast_link_fs.desc_gen != desc->generation) ||
        hk_barrier_local_read_draw_needs_split(
           gfx->render.kept_local_read_barrier, cmd->in_meta,
           fs->info.fs.has_input_attachments,
           gfx->linked[MESA_SHADER_FRAGMENT]->uses_local_read_tile)))
      return false;

   if (hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                       cmd->conditional_meta) ||
       (desc->root.draw.pipeline_stats_flags &
        (VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
         VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
         VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)) ||
       hk_prims_generated_active(cmd) || dyn->rs.depth_bias.enable ||
       (dyn->ms.rasterization_samples && !gfx->render.tilebuffer.nr_samples))
      return false;

   /* hk_draw_impl()'s index validation, and the general path's refusals. */
   if (draw->indexed) {
      struct agx_draw robust_draw = *draw;
      if ((draw->index_size != AGX_INDEX_SIZE_U8 &&
           draw->index_size != AGX_INDEX_SIZE_U16 &&
           draw->index_size != AGX_INDEX_SIZE_U32) ||
          !draw->index_buffer ||
          (!allow_robust && hk_needs_index_robustness(cmd, &robust_draw, NULL)))
         return false;
   }

   return allow_robust
             ? hk_robust_index_rewrite_admitted(dev, *draw, gfx->topology)
             : agx_vdm_draw_supported(
                  agx_vdm_index_list_record_chip(dev->dev.chip), *draw,
                  gfx->topology);
}

/* Emit one eligible record (see hk_g17p_indirect_records_eligible()). */
static void
hk_g17p_emit_indirect_record(struct hk_cmd_buffer *cmd, uint16_t draw_id,
                             struct agx_draw draw, bool republishes,
                             bool continuing,
                             struct hk_robust_index_batch *batch)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   hk_agx3_direct_draw_fast_drop(gfx);
   struct hk_cs *cs = cmd->current_cs.gfx;

   /* An eligible multi-draw may emit even its first record here, so this
    * direct path must record depth/stencil use exactly as hk_draw_impl()
    * does for ZLS elision. */
   hk_g17p_note_depth_use(cmd);

   if (batch && !hk_cmd_ensure_geometry_heap(cmd))
      return;

   /* The general path from here on, with its no-op branches removed. */
   hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* An indirect count is not known when the draw is recorded. */
   cs->g17p_primitive_bound = UINT64_MAX;

   bool tail_emitted = false;
   if (republishes) {
      struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
      struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
      struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);

      uint8_t *out = cs->current;

      if (linked_vs->b.uses_base_param) {
         gfx->draw_params =
            draw.b.ptr +
            (draw.indexed ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
                          : offsetof(VkDrawIndirectCommand, firstVertex));
      } else {
         gfx->draw_params = 0;
      }
      gfx->g17p_draw_params_host_valid = false;

      if (sw_vs->b.info.uses_draw_id) {
         hk_cmd_upload_draw_id(cmd, draw_id);
      } else {
         gfx->draw_id_ptr = 0;
         gfx->g17p_draw_id_host_valid = false;
      }

      /* Only the native bind tail consumes this (hk_agx3_publish_vertex_state),
       * as in hk_flush_dynamic_state_slow(). */
      hk_update_effective_fragment_pass_type(cmd, cs);
      const bool prepared_varyings =
         agx_chip_native_agx3(dev->dev.chip) &&
         hk_g17p_prepared_bind_tail_matches(cmd, &gfx->g17p_bind_tail);
      const uint64_t prepared_varyings_root = gfx->root;

      hk_reserve_scratch(cmd, cs, hw_vs);
      struct hk_linked_shader *linked_hw_vs =
         hk_linked_hw_vs(cmd, hw_vs, sw_vs, linked_vs);
      if (!linked_hw_vs)
         return;
      cs->m5_shader_writes_memory |=
         gfx->shaders_write_memory || gfx->xfb_enabled;
      hk_maybe_hoist_vertex_preamble(cmd, cs, hw_vs, sw_vs, linked_vs);
      /* A record after the first of a multi-draw republishes the previous
       * record's program with its own draw parameters. */
      const uint64_t pipeline_program =
         continuing && agx_chip_native_or_m5(dev->dev.chip)
            ? hk_m5_multi_draw_vertex_program(cmd, hw_vs, linked_hw_vs)
            : hk_upload_usc_words(cmd, hw_vs, linked_hw_vs);

      if (!hk_agx3_publish_vertex_state(
             cmd, cs, &out, hw_vs, pipeline_program, draw, true,
             (prepared_varyings && gfx->root == prepared_varyings_root)
                ? HK_G17P_BIND_TAIL_KNOWN_MATCH
                : HK_G17P_BIND_TAIL_UNKNOWN,
             &tail_emitted))
         return;

      cs->current = out;
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      vk_dynamic_graphics_state_clear_dirty(dyn);
      gfx->shaders_dirty = 0;
      gfx->linked_dirty = 0;
      gfx->dirty = 0;
      hk_root_mark_clean(desc);
   }

   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   cs->stats.calls++;
   hk_upload_stat(cmd, draws, 1);
   if (batch) {
      /* A HAL300 Index List carries no restart value: the kernel writes it
       * into a slot reserved after this point, so its restart state goes
       * before it. Batched records were admitted by
       * hk_robust_index_rewrite_admitted(), so the record family has an
       * empty-draw continuation here. */
      const enum agx_chip records =
         agx_vdm_index_list_record_chip(agx_chip_record_family(dev->dev.chip));
      if (agx_vdm_index_list_direct_is_hal300_inline(records) && draw.restart)
         cs->current = hk_m5_emit_restart_index(cmd, cs, cs->current, draw);
      hk_emit_robust_index(cmd, cs, draw, gfx->topology, tail_emitted, batch);
      /* G17P: its GPU-written indexed indirect packets set the restart
       * index. M5: for an empty draw the kernel writes a Stream Link over
       * the slot, which counts as a link (hk_cmd_buffer.c). */
      if (agx_chip_agx3_path(dev->dev.chip))
         cs->restart_index_set = false;
   } else if (agx_chip_native_agx3(hk_cmd_buffer_device(cmd)->dev.chip)) {
      if (!hk_g17p_emit_draw(cmd, cs, cs->current, draw, gfx->topology,
                             tail_emitted))
         return;
   } else {
      /* As hk_draw_impl() emits an indirect HAL300 draw: the packet carries
       * its own restart state. */
      cs->current = (void *)agx_vdm_draw(
         (uint32_t *)cs->current,
         agx_vdm_index_list_record_chip(hk_cmd_buffer_device(cmd)->dev.chip),
         draw, gfx->topology, hk_draw_restart_index(cmd, draw));
      if (agx_chip_hal300_path(dev->dev.chip) && draw.indexed)
         cs->restart_index_set = false;
   }
   hk_note_attachmentless_draws(cmd, cs, 1);
   hk_note_pre_raster_images(cmd, cs);
   hk_m5_note_render_resources(cmd, cs);
   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note_fs(cs, hk_bound_fs(cmd));
      hk_frame_anatomy_note_vs(cs, hk_bound_hw_vs(gfx));
      hk_frame_anatomy_note_m5_fragment(cs);
   }
   cs->stats.cmds++;
}

/* Record one indirect record: directly when the multi-draw is eligible
 * (checked once, on the first record that is), otherwise through hk_draw(). */
static inline void
hk_draw_indirect_record(struct hk_cmd_buffer *cmd, uint16_t draw_id,
                        struct agx_draw draw, int *eligible)
{
   if (*eligible != 0) {
      struct agx_draw normalized = draw;
      hk_g17p_normalize_indirect_draw(cmd, &normalized);
      /* The previous record of this multi-draw was emitted directly, with
       * nothing recorded since. */
      const bool continuing = *eligible > 0;
      if (*eligible < 0) {
         *eligible =
            hk_g17p_indirect_records_eligible(cmd, &normalized, false) ? 1 : -1;
      }
      /* A zero indirect address is refused by the general path. */
      if (*eligible > 0 && normalized.b.ptr &&
          !vk_command_buffer_has_error(&cmd->vk)) {
         hk_g17p_emit_indirect_record(cmd, draw_id, normalized,
                                      hk_gfx_republishes_render_state(cmd),
                                      continuing, NULL);
         return;
      }
   }
   hk_draw(cmd, draw_id, draw);
}

static inline uint64_t
hk_agx3_multi_draw_ioto_emit(struct hk_cmd_buffer *cmd,
                             const struct hk_agx3_multi_draw_ioto_tpl *tpl,
                             uint64_t draw_params, uint64_t draw_id_ptr)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t len = tpl->length;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
   uint8_t *dst;
   uint64_t va;

   if (likely(arena->map && arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity && len <= arena->capacity - offset)) {
         dst = arena->map + offset;
         va = arena->base + offset;
         arena->cursor = offset + len;
         arena->programs++;
         arena->program_bytes += len;
         if (unlikely(!tpl->cached_cmd_mem))
            agx_bo_assert_range(arena->bo, offset, len);
         goto copy;
      }
   }

   struct hk_ioto_reservation r;
   if (!hk_cmd_reserve_ioto_program_slow(cmd, len, "G17P graphics loader", &r))
      return 0;
   dst = r.map;
   va = hk_cmd_publish_ioto_program(cmd, &r, len);
   if (!va)
      return 0;

copy:
   memcpy(dst, tpl->bytes, len);
   for (unsigned i = 0; i < tpl->dyn_reloc_count; ++i) {
      const struct hk_agx3_multi_draw_ioto_reloc *rel = &tpl->dyn_relocs[i];
      const uint64_t base =
         (rel->is_draw_id ? draw_id_ptr : draw_params) + rel->delta;
      uint8_t *out = dst + rel->offset;
      const bool low_short = rel->short_mask & 1;
      hk_g17p_patch_ldimm(out, low_short, rel->dest[0], (uint32_t)base);
      hk_g17p_patch_ldimm(out + (low_short ? 2 : 8), rel->short_mask & 2,
                          rel->dest[1], (uint32_t)(base >> 32));
   }
   return va;
}

static inline bool
hk_agx3_vdm_chunk_compact_base(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                               uint64_t *compact_base)
{
   const size_t chunk_len = (uint8_t *)cs->end - (uint8_t *)cs->chunk.cpu;
   if (!chunk_len)
      return false;

   const uint64_t c0 = hk_g17p_vdm_compact(cmd, cs->chunk.gpu);
   const uint64_t c1 =
      c0 ? hk_g17p_vdm_compact(cmd, cs->chunk.gpu + chunk_len - 1) : 0;
   if (!c0 || c1 != c0 + chunk_len - 1 || c0 + chunk_len >= (UINT64_C(1) << 40))
      return false;

   *compact_base = c0;
   return true;
}

/* Hoisted multi-draw indirect emitter for AGX3 (native G15/HAL200 and
 * HAL300/M5), covering both ordinary and batched robust-index indirect
 * sequences once an earlier record has warmed state and proved eligibility.
 * Pre-patches static vertex-loader relocations, VDM state update template,
 * bind-tail reuse, draw-state selector, and indirect draw packet once per API
 * call; per-record work is reduced to copying the pre-baked templates and
 * patching only the dynamic addresses.
 *
 * Returns the first draw_id >= start not emitted (draw_count on full
 * completion; < draw_count if an edge case or error requires the general
 * emitter). */
static __attribute__((hot)) uint32_t
hk_agx3_emit_indirect_multi(struct hk_cmd_buffer *cmd,
                            const struct agx_draw *template_draw,
                            uint64_t buffer, uint32_t stride, uint32_t start,
                            uint32_t draw_count,
                            struct hk_robust_index_batch *batch)
{
   if (start >= draw_count || vk_command_buffer_has_error(&cmd->vk))
      return start;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (unlikely(dev->frame_anatomy))
      return start;

   struct hk_cs *cs = cmd->current_cs.gfx;
   if (!cs)
      return start;

   const enum agx_chip chip = dev->dev.chip;
   const bool native_agx3 = agx_chip_native_agx3(chip);
   const bool m5 = agx_chip_g17_m5(chip);
   if (!native_agx3 && !m5)
      return start;
   if (batch && (!native_agx3 || batch->cs != cs ||
                 draw_count - start > batch->capacity - batch->count))
      return start;

   /* Prove every indirect record address in [start, draw_count) is non-zero,
    * 4-byte aligned, and within the 48-bit VA ceiling once up front. */
   const uint64_t last_addr = buffer + (uint64_t)stride * (draw_count - 1);
   if (!buffer || (buffer & 3u) != 0 || (stride & 3u) != 0 ||
       last_addr < buffer || last_addr >= (UINT64_C(1) << 48))
      return start;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool republishes = hk_gfx_republishes_render_state(cmd);

   struct hk_shader *hw_vs = NULL;
   bool uses_base_param = false;
   bool uses_draw_id = false;
   const uint32_t param_offset =
      template_draw->indexed
         ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
         : offsetof(VkDrawIndirectCommand, firstVertex);
   struct hk_agx3_multi_draw_ioto_tpl ioto_tpl;
   ioto_tpl.dyn_reloc_count = 0;
   uint64_t fixed_pipeline_program = 0;
   struct agx_vdm_state_update vdm_tpl = {0};
   uint32_t vdm_raw_template = 0;
   const struct hk_g17p_prepared_bind_tail *prepared = &gfx->g17p_bind_tail;
   bool need_bind_tail_every_draw = false;
   uint32_t draw_state_offset = 0;
   struct agx_ptr draw_ids = {0};

   if (republishes) {
      struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
      hw_vs = hk_bound_hw_vs(gfx);
      struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);
      uses_base_param = linked_vs->b.uses_base_param;
      uses_draw_id = sw_vs->b.info.uses_draw_id;

      struct hk_linked_shader *linked_hw_vs =
         hk_linked_hw_vs(cmd, hw_vs, sw_vs, linked_vs);
      if (!linked_hw_vs)
         return start;

      const enum agx_vdm_state_update_draw_path draw_path =
         template_draw->indexed
            ? AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_INDEXED
            : AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_NONINDEXED;
      const bool rasterization_enabled = hk_native_vertex_template_enabled(
         hk_rast_discard(cmd), hw_vs->info.writes_external_memory,
         hk_g17p_xfb_vertex_side_effects(cmd, hw_vs));
      const bool hoisted_preamble = gfx->g17p_hoisted_preamble_va != 0;
      const struct hk_g17p_vdm_update_key *memo = &gfx->g17p_vdm_update_memo.key;
      vdm_raw_template =
         hk_hw_vs_vdm_state_update(hw_vs, hoisted_preamble)
            ->template_info.raw_state_load_count_18 << 3;
      if (!gfx->g17p_vdm_update_memo.valid ||
          !agx_vdm_state_vertex_pipeline_pair_supported(chip) ||
          (vdm_raw_template & ~AGX_VDM_STATE_VERTEX_PIPELINE_TEMPLATE_MASK) !=
             0 ||
          memo->hw_vs != hw_vs ||
          memo->selector != cs->agx3_raw_active_context_selector ||
          memo->draw_path != draw_path || memo->provoking != gfx->provoking ||
          memo->rasterization_enabled != rasterization_enabled ||
          memo->primitive_id != gfx->generate_primitive_id || !memo->ordinary ||
          memo->hoisted_preamble != hoisted_preamble ||
          memo->selector_valid != cs->agx3_active_context_selector_valid)
         return start;
      vdm_tpl = gfx->g17p_vdm_update_memo.encoded;

      if (native_agx3) {
         if (!hk_g17p_prepared_bind_tail_matches(cmd, prepared))
            return start;

         const unsigned scissor_bytes =
            prepared->viewport_count * AGX_SCISSOR_LENGTH;
         const unsigned depth_bias_bytes =
            prepared->viewport_count * AGX_DEPTH_BIAS_LENGTH;
         const bool same_tail =
            cs->scissor.size >= scissor_bytes &&
            cs->depth_bias.size >= depth_bias_bytes &&
            !memcmp((const uint8_t *)cs->scissor.data + cs->scissor.size -
                       scissor_bytes,
                    prepared->scissors, scissor_bytes) &&
            !memcmp((const uint8_t *)cs->depth_bias.data + cs->depth_bias.size -
                       depth_bias_bytes,
                    prepared->depth_bias, depth_bias_bytes);
         if (!same_tail ||
             !hk_g17p_draw_state_offset(cmd, cs, &draw_state_offset))
            return start;

         if (!gfx->g17p_bind_tail_memo.valid)
            return start;
         if (!batch) {
            if (cs->g17p_bind_tail.valid &&
                (cs->g17p_bind_tail.state_compact !=
                    gfx->g17p_bind_tail_memo.state_compact ||
                 cs->scissor.size != cs->g17p_bind_tail.scissor_size ||
                 cs->depth_bias.size != cs->g17p_bind_tail.depth_bias_size ||
                 cs->g17p_bind_tail.viewport_count !=
                    prepared->viewport_count ||
                 prepared->fragment_program !=
                    cs->g17p_bind_tail.fs_program ||
                 prepared->cull_word != cs->g17p_bind_tail.cull_word))
               return start;
            need_bind_tail_every_draw = false;
         } else {
            need_bind_tail_every_draw = true;
         }
         if ((need_bind_tail_every_draw || !cs->g17p_bind_tail.valid) &&
             !prepared->fs_record_in_tail_valid)
            return start;
      }

      if (!hk_agx3_multi_draw_ioto_prepare(cmd, hw_vs, linked_hw_vs,
                                           uses_base_param, uses_draw_id,
                                           &ioto_tpl))
         return start;

      if (ioto_tpl.dyn_reloc_count == 0) {
         fixed_pipeline_program = gfx->g17p_ioto[0].loader_program;
         if (!fixed_pipeline_program ||
             fixed_pipeline_program >= (UINT64_C(1) << 48) ||
             (fixed_pipeline_program & UINT64_C(0x3f)) != 0)
            return start;
      }

      if (uses_draw_id) {
         const size_t ids_B = (size_t)(draw_count - start) * sizeof(uint32_t);
         if (ids_B > HK_CMD_BO_SIZE / 2)
            return start;
         draw_ids = hk_pool_alloc(cmd, ids_B, 4);
         if (!draw_ids.cpu)
            return start;
         uint32_t *dst_ids = draw_ids.cpu;
         const uint32_t n = draw_count - start;
         for (uint32_t k = 0; k < n; ++k)
            dst_ids[k] = start + k;
      }
   }

   /* Pre-pack draw packet template (non-robust) or robust batch parameters. */
   uint8_t draw_body[AGX_VDM_INDEX_LIST_INDIRECT_INDEXED_MAX_LENGTH];
   size_t draw_body_len = 0;
   const size_t draw_addr_off = template_draw->indexed ? 16 : 4;
   size_t robust_size_B = 0;
   struct libagx_robust_index_draw *jobs = NULL;
   uint8_t *chunk_cpu = cs->chunk.cpu;
   uint64_t chunk_gpu = cs->chunk.gpu;
   uint64_t chunk_compact_base = 0;
   bool chunk_compact_linear = false;

   if (batch) {
      const bool robust_tail = republishes;
      robust_size_B = libagx_draw_robust_index_vdm_size(
         hk_libagx_record_chip(dev), robust_tail);
      assert(robust_size_B < HK_GFX_DRAW_RESERVATION);
      jobs = (struct libagx_robust_index_draw *)batch->jobs.cpu;
      chunk_compact_linear =
         hk_agx3_vdm_chunk_compact_base(cmd, cs, &chunk_compact_base);
   } else if (native_agx3) {
      const struct agx_vdm_hal200_indirect_draw_fields fields = {
         .draw_state_context_offset = 4,
         .primitive = (uint8_t)gfx->topology,
         .indexed = template_draw->indexed,
         .index_size_B = template_draw->indexed
                            ? agx_index_size_to_B(template_draw->index_size)
                            : 0,
         .restart_enable = template_draw->restart,
         .restart_index = hk_draw_restart_index(cmd, *template_draw),
         .index_buffer = template_draw->index_buffer,
         .index_buffer_range_B = template_draw->index_buffer_range_B,
         .indirect_buffer = buffer,
      };
      struct agx_vdm_hal200_indirect_draw encoded;
      if (!agx_vdm_hal200_indirect_draw_pack(chip, &fields, &encoded))
         return start;
      draw_body_len = encoded.length - AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH;
      assert(draw_body_len <= sizeof(draw_body));
      memcpy(draw_body, encoded.bytes + AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH,
             draw_body_len);
   } else {
      const uint64_t ib =
         template_draw->indexed ? agx_draw_index_buffer(*template_draw) : 0;
      uint32_t size_word = 0;
      if (template_draw->indexed &&
          !agx_draw_indirect_index_buffer_size_word(*template_draw, &size_word))
         return start;
      struct agx_vdm_index_list_indirect_words words;
      if (!agx_vdm_index_list_indirect_pack_words(
             agx_vdm_index_list_record_chip(chip), (uint8_t)gfx->topology,
             template_draw->indexed, template_draw->restart,
             (uint8_t)template_draw->index_size, ib, buffer,
             template_draw->indexed ? hk_draw_restart_index(cmd, *template_draw)
                                    : 0,
             size_word, &words))
         return start;
      draw_body_len = words.count * sizeof(uint32_t);
      assert(draw_body_len <= sizeof(draw_body));
      memcpy(draw_body, words.words, draw_body_len);
   }

#ifndef NDEBUG
   if (!batch) {
      const uint32_t expect_hi = (uint32_t)((buffer >> 32) & 0xffffu);
      const uint32_t expect_lo = (uint32_t)buffer;
      uint32_t got_hi, got_lo;
      assert(draw_addr_off + 8 <= draw_body_len);
      memcpy(&got_hi, draw_body + draw_addr_off, 4);
      memcpy(&got_lo, draw_body + draw_addr_off + 4, 4);
      assert(got_hi == expect_hi && got_lo == expect_lo);
   }
#endif

   /* Commit to the fast loop: hoist one-time state updates. */
   hk_g17p_note_depth_use(cmd);
   cs->g17p_primitive_bound = UINT64_MAX;
   if (republishes) {
      hk_reserve_scratch(cmd, cs, hw_vs);
      if (!uses_base_param) {
         gfx->draw_params = 0;
         gfx->g17p_draw_params_host_valid = false;
      }
      if (!uses_draw_id) {
         gfx->draw_id_ptr = 0;
         gfx->g17p_draw_id_host_valid = false;
      }
   }

   uint32_t emitted = 0;
   uint64_t last_pipeline_program = fixed_pipeline_program;
   uint64_t last_draw_params = gfx->draw_params;
   uint64_t last_draw_id_ptr = gfx->draw_id_ptr;

   for (uint32_t i = start; i < draw_count; ++i) {
      const uint64_t addr = buffer + (uint64_t)stride * i;

      if (unlikely(!hk_cs_space_fits(
             (uint8_t *)cs->end - (uint8_t *)cs->current,
             HK_GFX_DRAW_RESERVATION, AGX_VDM_STREAM_LINK_LENGTH))) {
         hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
         if (vk_command_buffer_has_error(&cmd->vk))
            break;
         if (batch && cs->chunk.gpu != chunk_gpu) {
            chunk_cpu = cs->chunk.cpu;
            chunk_gpu = cs->chunk.gpu;
            chunk_compact_linear =
               hk_agx3_vdm_chunk_compact_base(cmd, cs, &chunk_compact_base);
         }
      }

      uint8_t *out = cs->current;
      bool tail_emitted = false;

      if (republishes) {
         if (native_agx3 &&
             (need_bind_tail_every_draw || !cs->g17p_bind_tail.valid) &&
             !prepared->fs_record_in_tail_valid)
            break;

         const uint64_t draw_params =
            uses_base_param ? addr + param_offset : 0;
         const uint64_t draw_id_ptr =
            uses_draw_id ? draw_ids.gpu + (uint64_t)(i - start) * 4 : 0;

         uint64_t pipeline_program;
         if (ioto_tpl.dyn_reloc_count == 0) {
            pipeline_program = fixed_pipeline_program;
         } else {
            bool fits = true;
            for (unsigned r = 0; r < ioto_tpl.dyn_reloc_count; ++r) {
               const uint8_t sm = ioto_tpl.dyn_relocs[r].short_mask;
               if (unlikely(sm)) {
                  const uint64_t base =
                     (ioto_tpl.dyn_relocs[r].is_draw_id ? draw_id_ptr
                                                        : draw_params) +
                     ioto_tpl.dyn_relocs[r].delta;
                  if (((sm & 1) && (uint32_t)base >= 128) ||
                      ((sm & 2) && (base >> 32) >= 128)) {
                     fits = false;
                     break;
                  }
               }
            }
            if (unlikely(!fits))
               break;

            pipeline_program = hk_agx3_multi_draw_ioto_emit(
               cmd, &ioto_tpl, draw_params, draw_id_ptr);
            if (unlikely(!pipeline_program ||
                         pipeline_program >= (UINT64_C(1) << 48) ||
                         (pipeline_program & UINT64_C(0x3f)) != 0))
               break;
         }

         memcpy(out, vdm_tpl.bytes, vdm_tpl.length);
         const uint32_t w0 =
            vdm_raw_template |
            (uint32_t)(((pipeline_program >> 38) & UINT64_C(0x3ff)) << 22);
         const uint32_t w1 = (uint32_t)(pipeline_program >> 6);
         memcpy(out + 8, &w0, 4);
         memcpy(out + 12, &w1, 4);
         out += vdm_tpl.length;

         if (native_agx3 &&
             (need_bind_tail_every_draw || !cs->g17p_bind_tail.valid)) {
            memcpy(out, prepared->tail.bytes, prepared->tail.length);
            out += prepared->tail.length;
            tail_emitted = true;
            if (!batch) {
               cs->g17p_bind_tail.fs_program = prepared->fragment_program;
               cs->g17p_bind_tail.state_compact =
                  gfx->g17p_bind_tail_memo.state_compact;
               cs->g17p_bind_tail.cull_word = prepared->cull_word;
               cs->g17p_bind_tail.scissor_size = cs->scissor.size;
               cs->g17p_bind_tail.depth_bias_size = cs->depth_bias.size;
               cs->g17p_bind_tail.viewport_count = prepared->viewport_count;
               cs->g17p_bind_tail.valid = true;
            }
         }

         last_pipeline_program = pipeline_program;
         last_draw_params = draw_params;
         last_draw_id_ptr = draw_id_ptr;
      }

      if (batch) {
         const uint64_t target = chunk_gpu + (uint64_t)(out - chunk_cpu);
         uint64_t empty_draw_jump;
         if (likely(chunk_compact_linear)) {
            empty_draw_jump = chunk_compact_base +
                              (uint64_t)((out + robust_size_B) - chunk_cpu);
         } else {
            empty_draw_jump = hk_g17p_vdm_compact(cmd, target + robust_size_B);
            if (unlikely(!empty_draw_jump ||
                         empty_draw_jump >= (UINT64_C(1) << 40))) {
               cs->current = out;
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
               break;
            }
         }
         out += robust_size_B;
         jobs[batch->count++] = (struct libagx_robust_index_draw){
            .vdm = target,
            .command = addr,
            .empty_draw_jump = empty_draw_jump,
            .draw_state_offset = tail_emitted ? draw_state_offset : 0,
            .render_state_emitted = tail_emitted,
         };
      } else {
         if (tail_emitted) {
            memcpy(out, &draw_state_offset, 4);
            out += 4;
         }
         memcpy(out, draw_body, draw_body_len);
         const uint32_t addr_hi = (uint32_t)((addr >> 32) & 0xffffu);
         const uint32_t addr_lo = (uint32_t)addr;
         memcpy(out + draw_addr_off, &addr_hi, 4);
         memcpy(out + draw_addr_off + 4, &addr_lo, 4);
         out += draw_body_len;
      }

      cs->current = out;
      emitted++;
   }

   if (emitted) {
      if (republishes) {
         gfx->draw_params = last_draw_params;
         gfx->g17p_draw_params_host_valid = false;
         if (uses_draw_id) {
            gfx->draw_id_ptr = last_draw_id_ptr;
            gfx->g17p_draw_id_value = start + emitted - 1;
            gfx->g17p_draw_id_host_valid = true;
            hk_upload_stat(cmd, draw_id_uploads, emitted);
            hk_upload_stat(cmd, draw_id_bytes, emitted * sizeof(uint32_t));
         }
         if (ioto_tpl.dyn_reloc_count > 0) {
            hk_agx3_multi_draw_ioto_finish(cmd, &ioto_tpl,
                                           last_pipeline_program,
                                           last_draw_params, last_draw_id_ptr);
         }
         hk_cs_invalidate_vdm_vertex_state(cs);
      }

      if (batch) {
         batch->draw.b.ptr = buffer + (uint64_t)stride * (start + emitted - 1);
         cs->stats.robust_index_draws += emitted;
         if (native_agx3)
            cs->g17p_bind_tail.valid = false;
      } else if (native_agx3 || (m5 && template_draw->indexed)) {
         cs->restart_index_set = false;
      }

      cs->stats.calls += emitted;
      cs->stats.cmds += emitted;
      hk_upload_stat(cmd, draws, emitted);
      if (unlikely(hk_attachmentless_render(cs)))
         hk_note_attachmentless_draws(cmd, cs, emitted);
      hk_note_pre_raster_images(cmd, cs);
      hk_m5_note_render_resources(cmd, cs);
   }

   return start + emitted;
}

static bool
hk_agx3_vdm_stream_target(struct hk_cmd_buffer *cmd, uint64_t addr,
                          uint64_t *compact_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint64_t compact = addr;

   if (hk_g17p_vdm_low_window_enabled(&dev->dev)) {
      compact = hk_g17p_vdm_compact(cmd, addr);
      if (!compact)
         return false;
   } else if (agx_chip_hal300_path(dev->dev.chip)) {
      if (!agx_m5_vdm_compact(addr, &compact))
         return false;
   }

   if (compact >= (UINT64_C(1) << 40))
      return false;

   *compact_out = compact;
   return true;
}

/* Complete a bind tail emitted by hk_flush_gfx_state() with a zero-draw link
 * to the next word so a fallback path can record draws cleanly. */
static void
hk_agx3_close_dangling_bind_tail(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 bool tail_emitted)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!tail_emitted || !agx_chip_native_agx3(dev->dev.chip))
      return;

   hk_ensure_cs_has_space(cmd, cs, 16);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   uint32_t draw_state_offset = 0;
   uint64_t next_compact = 0;
   struct agx_vdm_stream_link_core link;
   if (!hk_g17p_draw_state_offset(cmd, cs, &draw_state_offset)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   memcpy(cs->current, &draw_state_offset, sizeof(draw_state_offset));
   cs->current += sizeof(draw_state_offset);

   const uint64_t next_va =
      hk_cs_current_addr(cs) + AGX_VDM_STREAM_LINK_CORE_LENGTH;
   if (!hk_agx3_vdm_stream_target(cmd, next_va, &next_compact) ||
       !agx_vdm_stream_link_core_pack(dev->dev.chip, next_compact, &link)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   memcpy(cs->current, link.bytes, link.length);
   cs->current += link.length;
   cs->stream_linked = true;
   cmd->state.gfx.dirty |= HK_DIRTY_VARYINGS;
}

/*
 * Build the VDM sub-stream (and per-draw Ioto vertex programs when vertex
 * state republishes per record) for multi-draw indirect and indirect-count
 * commands on the GPU in O(1) CPU time.
 *
 * The main VDM stream links into `sub_vdm`, where lane `i < count` writes one
 * byte-identical draw record and lane `count` writes the returning VDM Stream
 * Link. For indirect-count draws this eliminates both the CPU record loop and
 * `libagx_predicate_indirect`, and stops the VDM at `count` instead of parsing
 * culled slots up to `max_draw_count`.
 */
/* Bound per-call and per-command-buffer GPU indirect VDM/Ioto scratch so a
 * large maxDrawCount or many indirect calls cannot exhaust the 4 GiB LOW_VA
 * USC exec window; larger calls fall back to the CPU loop cleanly. */
#define HK_INDIRECT_VDM_MAX_DRAWS                 65536u
#define HK_INDIRECT_VDM_MAX_IOTO_BYTES            (16u * 1024u * 1024u)
#define HK_INDIRECT_VDM_COALESCE_MIN_DIRECT_DRAWS 16u

static bool
hk_agx3_indirect_coalesce_precheck(struct hk_cmd_buffer *cmd,
                                   uint32_t max_draw_count)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   if (max_draw_count < 2u ||
       max_draw_count > LIBAGX_INDIRECT_VDM_COALESCE_MAX_DRAWS)
      return false;

   if (gfx->generate_primitive_id || gfx->xfb_enabled)
      return false;

   switch (dyn->ia.primitive_topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      break;
   default:
      return false;
   }

   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);
   if (!hw_vs || hw_vs != sw_vs || sw_vs->b.info.uses_draw_id ||
       !sw_vs->info.vs.instance_index_only ||
       hw_vs->info.writes_external_memory)
      return false;

   const struct vk_vertex_input_state *vi = dyn->vi;
   if (vi) {
      u_foreach_bit(b, vi->bindings_valid) {
         if (vi->bindings[b].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE)
            return false;
      }
   }

   return true;
}

static bool
hk_agx3_draw_indirect_gpu(struct hk_cmd_buffer *cmd, uint64_t in,
                          uint64_t count_addr, uint32_t max_draw_count,
                          uint32_t stride, bool indexed, bool require_coalesce)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* The sub-stream needs the returning VDM Stream Link record; every chip
    * that has it (G15, G16G, G17P, M5, G18G) also writes the draw records the
    * builder stamps. AGX2 has only its own non-returning link. */
   if (!agx_vdm_stream_link_core_supported(dev->dev.chip) ||
       max_draw_count == 0 || max_draw_count > HK_INDIRECT_VDM_MAX_DRAWS ||
       in == 0 || (in & 3u) != 0)
      return false;

   const uint32_t cmd_size = sizeof(uint32_t) * (indexed ? 5u : 4u);
   if (max_draw_count > 1 && (stride < cmd_size || (stride % 4u) != 0))
      return false;

   const uint64_t va_limit = UINT64_C(1) << 48;
   if (in >= va_limit - cmd_size ||
       (max_draw_count > 1 &&
        (uint64_t)(max_draw_count - 1) * stride > va_limit - cmd_size - in))
      return false;

   if (!gfx->shaders[MESA_SHADER_VERTEX] ||
       !gfx->shaders[MESA_SHADER_FRAGMENT] || gfx->render.view_mask ||
       dyn->rs.depth_bias.enable || gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       mesa_prim_has_adjacency(
          vk_topology_to_mesa(dyn->ia.primitive_topology)) ||
       hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                       cmd->conditional_meta) ||
       (gfx->descriptors.root.draw.pipeline_stats_flags &
        (VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
         VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
         VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)) ||
       hk_prims_generated_active(cmd) ||
       (dyn->ms.rasterization_samples && !gfx->render.tilebuffer.nr_samples))
      return false;

   const bool coalesce_precheck =
      hk_agx3_indirect_coalesce_precheck(cmd, max_draw_count);
   if (require_coalesce && !coalesce_precheck)
      return false;

   /* Avoid emitting a bind tail via hk_flush_gfx_state() only to fall back
    * when per-draw Ioto republishing is known up front to require
    * VDM_USC_INVALIDATE on a chip/kernel that does not support it. */
   const bool admits_inval =
      (dev->dev.params.features & DRM_ASAHI_FEATURE_VDM_USC_INVALIDATE) != 0;
   if (!(agx_vdm_barrier_core_word(dev->dev.chip, admits_inval) &
         AGX_VDM_BARRIER_CORE_USC_INVAL)) {
      struct hk_shader *sw_vs_pre = hk_bound_sw_vs(gfx);
      if (sw_vs_pre &&
          (sw_vs_pre->b.info.uses_draw_id ||
           sw_vs_pre->b.info.uses_base_param ||
           (gfx->linked[MESA_SHADER_VERTEX] &&
            gfx->linked[MESA_SHADER_VERTEX]->b.uses_base_param)))
         return false;
   }

   struct agx_draw first_draw =
      indexed ? agx_draw_indexed_indirect(in, gfx->index.buffer.addr,
                                          gfx->index.buffer.range, 0, 0)
              : agx_draw_indirect(in);
   hk_g17p_normalize_indirect_draw(cmd, &first_draw);

   if (indexed) {
      struct agx_draw robust_draw = first_draw;
      if ((first_draw.index_size != AGX_INDEX_SIZE_U8 &&
           first_draw.index_size != AGX_INDEX_SIZE_U16 &&
           first_draw.index_size != AGX_INDEX_SIZE_U32) ||
          !first_draw.index_buffer ||
          hk_needs_index_robustness(cmd, &robust_draw, NULL))
         return false;
   }

   if (!count_addr) {
      hk_m5_pass_merge_end_ordered(cmd, "multi-draw indirect");
      hk_xfer_check_draw(
         cmd, in, in + (uint64_t)stride * (max_draw_count - 1) + cmd_size);
   }

   hk_g17p_note_depth_use(cmd);

   bool needs_idx_robust = false;
   bool tail_emitted = false;
   struct hk_cs *cs = hk_flush_gfx_state(
      cmd, 0, &first_draw, &needs_idx_robust, &tail_emitted, NULL, NULL);
   if (!cs || vk_command_buffer_has_error(&cmd->vk))
      return true;

   if (needs_idx_robust ||
       !hk_g17p_indirect_records_eligible(cmd, &first_draw, false)) {
      hk_agx3_close_dangling_bind_tail(cmd, cs, tail_emitted);
      return vk_command_buffer_has_error(&cmd->vk);
   }

   const bool g17p = agx_chip_native_agx3(dev->dev.chip);
   const bool republishes = hk_gfx_republishes_render_state(cmd);
   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);
   const bool uses_draw_id = republishes && sw_vs->b.info.uses_draw_id;
   const bool coalesce =
      coalesce_precheck && linked_vs && !linked_vs->sw_indexing &&
      !uses_draw_id;
   const uint32_t param_offset_B =
      indexed ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
              : offsetof(VkDrawIndirectCommand, firstVertex);

   uint8_t vdm_tmpl[160];
   uint32_t vdm_pos = 0;
   uint32_t vdm_pipeline_word_off = UINT32_MAX;
   uint32_t vdm_pipeline_raw_template = 0;
   uint32_t draw_state_offset = 0;

   struct hk_vdm_allocation *draw_ids_span = NULL;
   struct hk_vdm_allocation *coalesced_cmds_span = NULL;
   struct hk_vdm_allocation *sub_ioto_span = NULL;
   struct hk_vdm_allocation *sub_vdm_span = NULL;
   struct agx_bo *sub_ioto_bo = NULL;
   struct hk_linked_shader *linked_hw_vs = NULL;

   uint64_t sub_vdm_gpu = 0;
   uint64_t coalesced_cmds_gpu = 0;
   uint64_t ioto_out_gpu = 0;
   uint64_t draw_ids_gpu = 0;
   uint64_t ioto_template_gpu = 0;
   uint32_t ioto_copy_dwords = 0;
   uint32_t ioto_stride_B = 0;
   size_t total_ioto_B = 0;
   struct libagx_indirect_ioto_reloc relocs[LIBAGX_INDIRECT_VDM_MAX_RELOCS];
   uint32_t reloc_count = 0;

   if (require_coalesce && !coalesce)
      goto fallback;

   if (republishes) {
      /* GPU-written Ioto programs live in EXEC memory that may be recycled
       * across renders, so the render-start VDM barrier must invalidate the
       * USC instruction cache. */
      if (!(agx_vdm_barrier_core_word(dev->dev.chip, admits_inval) &
            AGX_VDM_BARRIER_CORE_USC_INVAL))
         goto fallback;

      linked_hw_vs = hk_linked_hw_vs(cmd, hw_vs, sw_vs, linked_vs);
      const enum agx_vdm_state_update_draw_path draw_path =
         first_draw.indexed ? AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_INDEXED
                            : AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_NONINDEXED;
      const bool rasterization_enabled = hk_native_vertex_template_enabled(
         hk_rast_discard(cmd), hw_vs->info.writes_external_memory,
         hk_g17p_xfb_vertex_side_effects(cmd, hw_vs));
      const struct hk_g17p_vdm_update_key *memo =
         &gfx->g17p_vdm_update_memo.key;
      if (!linked_hw_vs || !gfx->g17p_vdm_update_memo.valid ||
          memo->hw_vs != hw_vs || memo->draw_path != draw_path ||
          memo->rasterization_enabled != rasterization_enabled ||
          memo->provoking != gfx->provoking ||
          memo->primitive_id != gfx->generate_primitive_id ||
          !memo->ordinary ||
          memo->selector_valid != cs->agx3_active_context_selector_valid ||
          memo->selector != cs->agx3_raw_active_context_selector)
         goto fallback;

      const struct agx_vdm_state_update *upd =
         &gfx->g17p_vdm_update_memo.encoded;
      const struct agx_vdm_state_update_program_info *program =
         hk_hw_vs_vdm_state_update(hw_vs, memo->hoisted_preamble);
      vdm_pipeline_raw_template =
         program->template_info.raw_state_load_count_18 << 3;
      struct agx_vdm_state_vertex_pipeline_pair expected_pair;
      if (upd->length != AGX_VDM_STATE_UPDATE_LENGTH ||
          vdm_pos + upd->length > sizeof(vdm_tmpl) ||
          !agx_vdm_state_vertex_pipeline_pair_pack(
             dev->dev.chip, gfx->g17p_vdm_update_memo.pipeline_program,
             vdm_pipeline_raw_template, &expected_pair) ||
          memcmp(upd->bytes + 8, expected_pair.bytes,
                 sizeof(expected_pair.bytes)) != 0)
         goto fallback;
      memcpy(vdm_tmpl + vdm_pos, upd->bytes, upd->length);
      vdm_pipeline_word_off = 2u;
      vdm_pos += upd->length;
   }

   const uint32_t body_off = vdm_pos;
   if (g17p) {
      const struct agx_vdm_hal200_indirect_draw_fields fields = {
         .draw_state_context_offset = 4,
         .primitive = (uint8_t)gfx->topology,
         .indexed = first_draw.indexed,
         .index_size_B =
            first_draw.indexed ? agx_index_size_to_B(first_draw.index_size) : 0,
         .restart_enable = first_draw.restart,
         .restart_index = hk_draw_restart_index(cmd, first_draw),
         .index_buffer = first_draw.index_buffer,
         .index_buffer_range_B = first_draw.index_buffer_range_B,
         .indirect_buffer = first_draw.b.ptr,
      };
      struct agx_vdm_hal200_indirect_draw encoded;
      size_t emitted = 0;
      if (!agx_vdm_hal200_indirect_draw_pack(dev->dev.chip, &fields,
                                             &encoded) ||
          !agx_vdm_hal200_draw_emit(dev->dev.chip, encoded.bytes,
                                    encoded.length, false, vdm_tmpl + vdm_pos,
                                    sizeof(vdm_tmpl) - vdm_pos, &emitted))
         goto fallback;
      vdm_pos += emitted;
   } else {
      uint32_t *end = agx_vdm_draw(
         (uint32_t *)(vdm_tmpl + vdm_pos),
         agx_vdm_index_list_record_chip(dev->dev.chip), first_draw,
         gfx->topology, hk_draw_restart_index(cmd, first_draw));
      vdm_pos = (uint32_t)((uint8_t *)end - vdm_tmpl);
   }

   if ((vdm_pos % 4u) != 0 || vdm_pos > sizeof(vdm_tmpl))
      goto fallback;

   const uint32_t vdm_record_dwords = vdm_pos / 4u;
   const uint32_t vdm_indirect_word_off =
      body_off / 4u + (indexed ? 4u : 1u);
   if (vdm_indirect_word_off + 2u > vdm_record_dwords)
      goto fallback;
   uint32_t check_hi = 0, check_lo = 0;
   memcpy(&check_hi, vdm_tmpl + vdm_indirect_word_off * 4u, 4);
   memcpy(&check_lo, vdm_tmpl + (vdm_indirect_word_off + 1u) * 4u, 4);
   if (check_hi != (uint32_t)((in >> 32) & 0xffffu) ||
       check_lo != ((uint32_t)in & 0xfffffffcu))
      goto fallback;

   if (g17p && tail_emitted && !draw_state_offset &&
       !hk_g17p_draw_state_offset(cmd, cs, &draw_state_offset))
      goto fallback;

   if (!tail_emitted) {
      hk_ensure_cs_has_space(cmd, cs, 16);
      if (vk_command_buffer_has_error(&cmd->vk))
         goto fallback_err;
   } else {
      assert(cs->current + 16 <= cs->end);
   }

   const uint64_t return_va = hk_cs_current_addr(cs) +
                              (g17p && tail_emitted ? 4u : 0u) +
                              AGX_VDM_STREAM_LINK_CORE_LENGTH;
   uint64_t return_compact = 0;
   if (!hk_agx3_vdm_stream_target(cmd, return_va, &return_compact))
      goto fallback;

   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   if (coalesce) {
      const size_t coalesced_cmds_B = (size_t)max_draw_count * cmd_size;
      struct agx_ptr coalesced_cmds;
      if (hk_cmd_pool_alloc_span(pool, HK_CMD_SLAB_DATA_GPU, coalesced_cmds_B,
                                 16, &coalesced_cmds, &coalesced_cmds_span) !=
          VK_SUCCESS)
         goto fallback;
      coalesced_cmds_gpu = coalesced_cmds.gpu;
      if (!coalesced_cmds_gpu || (coalesced_cmds_gpu & 15u) != 0 ||
          coalesced_cmds_gpu >= va_limit ||
          coalesced_cmds_B > va_limit - coalesced_cmds_gpu)
         goto fallback;
   }

   if (republishes) {
      if (uses_draw_id) {
         struct agx_ptr draw_ids;
         if (hk_cmd_pool_alloc_span(pool, HK_CMD_SLAB_DATA_GPU,
                                    (size_t)max_draw_count * sizeof(uint32_t),
                                    64, &draw_ids, &draw_ids_span) !=
             VK_SUCCESS)
            goto fallback;
         draw_ids_gpu = draw_ids.gpu;
      }

      if (!hk_agx3_indirect_ioto_prepare(
             cmd, hw_vs, linked_hw_vs, coalesce ? coalesced_cmds_gpu : in,
             coalesce ? cmd_size : stride, param_offset_B, draw_ids_gpu,
             max_draw_count, &ioto_template_gpu, &ioto_copy_dwords,
             &ioto_stride_B, relocs, &reloc_count))
         goto fallback;

      total_ioto_B = (size_t)max_draw_count * ioto_stride_B;
      if (total_ioto_B == 0 ||
          total_ioto_B > HK_INDIRECT_VDM_MAX_IOTO_BYTES ||
          cmd->state.indirect_vdm_ioto_bytes >
             HK_INDIRECT_VDM_MAX_IOTO_BYTES - total_ioto_B)
         goto fallback;

      /* Sub-allocate GPU-written Ioto programs from unmapped non-writeback
       * device slabs to avoid per-draw BO churn without CPU cacheline
       * aliasing; keep >4 MiB calls in standalone unmapped EXEC BOs. */
      if (total_ioto_B <= HK_CMD_SLAB_MAX_SIZE) {
         struct agx_ptr sub_ioto;
         if (hk_cmd_pool_alloc_span(pool, HK_CMD_SLAB_IOTO_GPU, total_ioto_B,
                                    AGX_IOTO_PROGRAM_ALIGNMENT, &sub_ioto,
                                    &sub_ioto_span) != VK_SUCCESS)
            goto fallback;
         ioto_out_gpu = sub_ioto.gpu;
      } else {
         sub_ioto_bo =
            agx_bo_create(&dev->dev, total_ioto_B, AGX_IOTO_PROGRAM_ALIGNMENT,
                          AGX_BO_EXEC | AGX_BO_LOW_VA,
                          "Indirect Ioto programs");
         if (!sub_ioto_bo || !sub_ioto_bo->va)
            goto fallback;
         ioto_out_gpu = sub_ioto_bo->va->addr;
      }

      if (!ioto_out_gpu || (ioto_out_gpu & 0x3fu) != 0 ||
          ioto_out_gpu >= va_limit || total_ioto_B > va_limit - ioto_out_gpu)
         goto fallback;
   }

   const uint32_t coalesce_wgs =
      coalesce ? DIV_ROUND_UP(max_draw_count,
                              LIBAGX_INDIRECT_VDM_COALESCE_WG_SIZE)
               : 0u;
   const uint32_t chunk_draws =
      coalesce ? MIN2(max_draw_count, LIBAGX_INDIRECT_VDM_COALESCE_WG_SIZE)
               : 0u;
   const uint32_t chunk_vdm_stride_B =
      coalesce
         ? (uint32_t)ALIGN_POT((size_t)chunk_draws * vdm_pos +
                                  AGX_VDM_STREAM_LINK_CORE_LENGTH,
                               16u)
         : 0u;
   const size_t sub_vdm_bytes =
      coalesce ? ((size_t)coalesce_wgs * chunk_vdm_stride_B +
                  HK_CS_SPACE_PADDING)
               : ((size_t)max_draw_count * vdm_pos +
                  AGX_VDM_STREAM_LINK_CORE_LENGTH + HK_CS_SPACE_PADDING);
   if (sub_vdm_bytes > HK_CMD_SLAB_MAX_SIZE)
      goto fallback;

   struct agx_ptr sub_vdm;
   if (hk_cmd_pool_alloc_span(pool, HK_CMD_SLAB_VDM_GPU, sub_vdm_bytes, 256,
                              &sub_vdm, &sub_vdm_span) != VK_SUCCESS)
      goto fallback;
   sub_vdm_gpu = sub_vdm.gpu;

   uint64_t sub_vdm_compact = 0;
   const uint64_t last_chunk_off =
      coalesce && coalesce_wgs > 1u
         ? (uint64_t)(coalesce_wgs - 1u) * chunk_vdm_stride_B
         : 0u;
   if (hk_g17p_vdm_low_window_enabled(&dev->dev)) {
      if (sub_vdm_span->alias) {
         uint32_t alias_compact = 0;
         if (!agx_g17p_vdm_alias_compact(sub_vdm_span->alias, &alias_compact))
            goto fallback;
         if (last_chunk_off &&
             (!agx_g17p_vdm_alias_range_valid(sub_vdm_span->alias,
                                              sub_vdm_bytes) ||
              (uint64_t)alias_compact + last_chunk_off > UINT32_MAX))
            goto fallback;
         /* Write and fetch the sub-stream through the same GPU VA so CDM
          * writes and VDM reads stay coherent without dual-VA aliasing. */
         sub_vdm_gpu = sub_vdm_span->alias;
         sub_vdm_compact = alias_compact;
      } else {
         uint64_t end_compact = 0;
         if (!agx_g17p_vdm_payload_compact(sub_vdm_gpu, &sub_vdm_compact) ||
             sub_vdm_compact >= (UINT64_C(1) << 40))
            goto fallback;
         if (last_chunk_off &&
             (!agx_g17p_vdm_payload_compact(sub_vdm_gpu + last_chunk_off,
                                            &end_compact) ||
              end_compact != sub_vdm_compact + last_chunk_off ||
              end_compact >= (UINT64_C(1) << 40)))
            goto fallback;
      }
   } else {
      uint64_t end_compact = 0;
      if (!hk_agx3_vdm_stream_target(cmd, sub_vdm_gpu, &sub_vdm_compact))
         goto fallback;
      if (last_chunk_off &&
          (!hk_agx3_vdm_stream_target(cmd, sub_vdm_gpu + last_chunk_off,
                                      &end_compact) ||
           end_compact != sub_vdm_compact + last_chunk_off))
         goto fallback;
   }

   struct agx_vdm_stream_link_core jump_link;
   if (!agx_vdm_stream_link_core_pack(dev->dev.chip, sub_vdm_compact,
                                      &jump_link))
      goto fallback;

   const uint64_t vdm_template_gpu = hk_pool_upload(cmd, vdm_tmpl, vdm_pos, 16);
   if (!vdm_template_gpu)
      goto fallback;

   struct libagx_indirect_vdm_desc desc = {
      .sub_vdm = sub_vdm_gpu,
      .vdm_template = vdm_template_gpu,
      .in_buffer = in,
      .count_buffer = count_addr,
      .return_link_compact = return_compact,
      .ioto_out = ioto_out_gpu,
      .ioto_template = ioto_template_gpu,
      .draw_ids_out = draw_ids_gpu,
      .max_draw_count = max_draw_count,
      .in_stride_B = stride,
      .vdm_record_dwords = vdm_record_dwords,
      .vdm_indirect_word_off = vdm_indirect_word_off,
      .vdm_pipeline_word_off = vdm_pipeline_word_off,
      .vdm_pipeline_raw_template = vdm_pipeline_raw_template,
      .param_offset_B = param_offset_B,
      .ioto_copy_dwords = ioto_copy_dwords,
      .ioto_stride_B = ioto_stride_B,
      .reloc_count = reloc_count,
   };
   if (reloc_count)
      memcpy(desc.relocs, relocs, reloc_count * sizeof(relocs[0]));

   uint64_t desc_gpu = 0;
   if (coalesce) {
      struct libagx_indirect_vdm_coalesce_desc cdesc = {
         .base = desc,
         .coalesced_cmds_out = coalesced_cmds_gpu,
         .sub_vdm_compact = sub_vdm_compact,
         .chunk_vdm_stride_B = chunk_vdm_stride_B,
         .indexed = indexed ? 1u : 0u,
      };
      desc_gpu = hk_pool_upload(cmd, &cdesc, sizeof(cdesc), 8);
   } else {
      desc_gpu = hk_pool_upload(cmd, &desc, sizeof(desc), 8);
   }
   if (!desc_gpu)
      goto fallback;

   /* Commit allocations and main-stream jump. */
   if (draw_ids_span)
      list_addtail(&draw_ids_span->link, &cmd->vdm_allocations);
   if (coalesced_cmds_span)
      list_addtail(&coalesced_cmds_span->link, &cmd->vdm_allocations);
   if (sub_ioto_span)
      list_addtail(&sub_ioto_span->link, &cmd->vdm_allocations);
   if (sub_vdm_span)
      list_addtail(&sub_vdm_span->link, &cmd->vdm_allocations);
   if (sub_ioto_bo)
      util_dynarray_append(&cmd->large_bos, sub_ioto_bo);
   cmd->state.indirect_vdm_ioto_bytes += total_ioto_B;

   if (g17p && tail_emitted) {
      memcpy(cs->current, &draw_state_offset, sizeof(draw_state_offset));
      cs->current += sizeof(draw_state_offset);
   }
   memcpy(cs->current, jump_link.bytes, jump_link.length);
   cs->current += jump_link.length;
   cs->stream_linked = true;
   cs->restart_index_set = false;
   hk_cs_invalidate_vdm_vertex_state(cs);
   cs->g17p_primitive_bound = UINT64_MAX;

   if (unlikely(!cmd->state.gfx.render.first_draw_seen))
      hk_g17p_note_first_draw(cmd, cs, first_draw);

   cs->stats.calls++;
   cs->stats.cmds++;
   hk_upload_stat(cmd, draws, max_draw_count);
   hk_note_attachmentless_draws(cmd, cs, 1);
   hk_note_pre_raster_images(cmd, cs);
   hk_m5_note_render_resources(cmd, cs);
   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note_fs(cs, hk_bound_fs(cmd));
      hk_frame_anatomy_note_vs(cs, hw_vs);
      hk_frame_anatomy_note_m5_fragment(cs);
   }

   if (coalesce) {
      libagx_build_indirect_vdm_coalesce(
         cmd, agx_1d(coalesce_wgs * LIBAGX_INDIRECT_VDM_COALESCE_WG_SIZE),
         AGX_BARRIER_ALL | AGX_PREGFX, desc_gpu);
   } else {
      libagx_build_indirect_vdm(
         cmd, agx_1d((max_draw_count + 1u) * LIBAGX_INDIRECT_VDM_LANES_PER_DRAW),
         AGX_BARRIER_ALL | AGX_PREGFX, desc_gpu);
   }
   if (republishes) {
      /* The GPU-built sub-stream ends on the last draw's vertex program rather
       * than draw 0's; clear host draw-ID/loader caches so a subsequent draw
       * in the same render pass cannot reuse draw 0's state. */
      gfx->g17p_draw_id_host_valid = false;
      gfx->g17p_ioto[0].loader_program = 0;
   }
   return true;

fallback:
   if (draw_ids_span)
      hk_device_free_span(dev, draw_ids_span);
   if (coalesced_cmds_span)
      hk_device_free_span(dev, coalesced_cmds_span);
   if (sub_ioto_span)
      hk_device_free_span(dev, sub_ioto_span);
   if (sub_vdm_span)
      hk_device_free_span(dev, sub_vdm_span);
   if (sub_ioto_bo)
      agx_bo_unreference(&dev->dev, sub_ioto_bo);
   hk_agx3_close_dangling_bind_tail(cmd, cs, tail_emitted);
   return vk_command_buffer_has_error(&cmd->vk);

fallback_err:
   if (draw_ids_span)
      hk_device_free_span(dev, draw_ids_span);
   if (coalesced_cmds_span)
      hk_device_free_span(dev, coalesced_cmds_span);
   if (sub_ioto_span)
      hk_device_free_span(dev, sub_ioto_span);
   if (sub_vdm_span)
      hk_device_free_span(dev, sub_vdm_span);
   if (sub_ioto_bo)
      agx_bo_unreference(&dev->dev, sub_ioto_bo);
   return true;
}

static uint32_t
hk_agx2_emit_indirect_multi(struct hk_cmd_buffer *cmd, uint64_t base,
                            uint32_t stride, uint32_t first,
                            uint32_t draw_count, bool indexed);

static void
hk_draw_indirect_inner(VkCommandBuffer commandBuffer, uint64_t base,
                       uint32_t drawCount, uint32_t stride,
                       bool try_gpu_coalesce)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* From the Vulkan 1.3.238 spec:
    *
    *    VUID-vkCmdDrawIndirect-drawCount-00476
    *
    *    "If drawCount is greater than 1, stride must be a multiple of 4 and
    *    must be greater than or equal to sizeof(VkDrawIndirectCommand)"
    *
    * and
    *
    *    "If drawCount is less than or equal to one, stride is ignored."
    */
   if (drawCount > 1) {
      assert(stride % 4 == 0);
      assert(stride >= sizeof(VkDrawIndirectCommand));
   }

   const bool prev_hoist_req = cmd->state.gfx.g17p_hoist_preamble_requested;
   const uint64_t prev_hoist_va = cmd->state.gfx.g17p_hoisted_preamble_va;
   if (drawCount >= HK_PREAMBLE_HOIST_MIN_DRAWS)
      cmd->state.gfx.g17p_hoist_preamble_requested = true;

   if (try_gpu_coalesce &&
       drawCount >= HK_INDIRECT_VDM_COALESCE_MIN_DIRECT_DRAWS &&
       drawCount <= LIBAGX_INDIRECT_VDM_COALESCE_MAX_DRAWS &&
       hk_agx3_draw_indirect_gpu(cmd, base, 0, drawCount, stride, false,
                                 true)) {
      cmd->state.gfx.g17p_hoist_preamble_requested = prev_hoist_req;
      cmd->state.gfx.g17p_hoisted_preamble_va = prev_hoist_va;
      return;
   }

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                     AGX_CS_GENERATION_AGX2;
   int eligible =
      agx_chip_native_or_m5(dev->dev.chip) ? -1 : 0;
   unsigned fast_attempts = 0;
   for (unsigned draw_id = 0; draw_id < drawCount; ++draw_id) {
      uint64_t addr = base + (uint64_t)stride * draw_id;
      hk_draw_indirect_record(cmd, draw_id, agx_draw_indirect(addr),
                              &eligible);
      if (agx2 && draw_id == 0 && drawCount > 1 &&
          !vk_command_buffer_has_error(&cmd->vk)) {
         const uint32_t next =
            hk_agx2_emit_indirect_multi(cmd, base, stride, 1, drawCount, false);
         draw_id = next - 1;
         continue;
      }
      if (eligible > 0 && draw_id >= 1 && draw_id + 1 < drawCount &&
          fast_attempts < 2 && !vk_command_buffer_has_error(&cmd->vk)) {
         struct agx_draw tpl = agx_draw_indirect(base);
         hk_g17p_normalize_indirect_draw(cmd, &tpl);
         const uint32_t next = hk_agx3_emit_indirect_multi(
            cmd, &tpl, base, stride, draw_id + 1, drawCount, NULL);
         if (next == draw_id + 1)
            fast_attempts = 2;
         else
            fast_attempts++;
         draw_id = next - 1;
      }
   }

   cmd->state.gfx.g17p_hoist_preamble_requested = prev_hoist_req;
   cmd->state.gfx.g17p_hoisted_preamble_va = prev_hoist_va;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                   VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);

   hk_draw_indirect_inner(commandBuffer, hk_buffer_address_ro(buffer, offset),
                          drawCount, stride, true);
}

/* The first record derives/flushes state through the general path. Later
 * records join the same batch either through the hoisted indirect emitters
 * (when eligible) or through hk_draw_impl(), flushing on any graphics control
 * stream split so depth bias, multiview, conditional rendering, pipeline
 * statistics, null-FS shadow passes, and G18G all coalesce empty runs too.
 * This also covers DrawIndexedIndirectCount after its count predication. */
static bool
hk_g17p_draw_robust_multi(struct hk_cmd_buffer *cmd, uint64_t buffer,
                          uint32_t draw_count, uint32_t stride)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_agx3_path(dev->dev.chip) || draw_count <= 1)
      return false;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_addr_range buf = gfx->index.buffer;
   struct agx_draw first =
      agx_draw_indexed_indirect(buffer, buf.addr, buf.range, 0, 0);
   hk_g17p_normalize_indirect_draw(cmd, &first);

   if (gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       mesa_prim_has_adjacency(
          vk_topology_to_mesa(dyn->ia.primitive_topology)) ||
       !hk_needs_index_robustness(cmd, &first, NULL))
      return false;

   /* maxDrawIndirectCount is UINT16_MAX; cap each job-array chunk at
    * UINT16_MAX entries so multiview draws flush cleanly in bounded chunks
    * without overflowing the 1D grid or pool allocations. */
   assert(draw_count <= UINT16_MAX);
   const uint32_t views =
      gfx->render.view_mask ? util_bitcount(gfx->render.view_mask) : 1;
   const uint64_t total_jobs = (uint64_t)draw_count * views;
   const uint32_t chunk_size =
      total_jobs > UINT16_MAX ? UINT16_MAX : (uint32_t)total_jobs;
   struct hk_robust_index_batch batch = {
      .jobs = hk_pool_alloc(
         cmd, (size_t)chunk_size * sizeof(struct libagx_robust_index_draw), 8),
      .capacity = chunk_size,
      .chunk_size = chunk_size,
   };
   if (!batch.jobs.cpu)
      return true;

   hk_draw_impl(cmd, 0, first, &batch);
   if (vk_command_buffer_has_error(&cmd->vk))
      return true;

   const bool eligible =
      agx_chip_native_or_m5(dev->dev.chip) && batch.count == 1 &&
      hk_g17p_indirect_records_eligible(cmd, &first, true);

   unsigned fast_attempts = 0;
   for (uint32_t i = 1; i < draw_count; ++i) {
      struct agx_draw draw = first;
      draw.b.ptr = buffer + (uint64_t)stride * i;
      if (eligible) {
         hk_g17p_emit_indirect_record(
            cmd, i, draw, hk_gfx_republishes_render_state(cmd), i > 1, &batch);
      } else {
         hk_draw_impl(cmd, i, draw, &batch);
      }
      if (vk_command_buffer_has_error(&cmd->vk))
         return true;
      if (eligible && i + 1 < draw_count && fast_attempts < 2) {
         const uint32_t next = hk_agx3_emit_indirect_multi(
            cmd, &first, buffer, stride, i + 1, draw_count, &batch);
         if (vk_command_buffer_has_error(&cmd->vk))
            return true;
         if (next == i + 1)
            fast_attempts = 2;
         else
            fast_attempts++;
         i = next - 1;
      }
   }

   hk_flush_robust_index_batch(cmd, &batch);
   return true;
}

static void
hk_draw_indexed_indirect_inner(VkCommandBuffer commandBuffer, uint64_t buffer,
                               uint32_t drawCount, uint32_t stride,
                               bool try_gpu_coalesce)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* From the Vulkan 1.3.238 spec:
    *
    *    VUID-vkCmdDrawIndexedIndirect-drawCount-00528
    *
    *    "If drawCount is greater than 1, stride must be a multiple of 4 and
    *    must be greater than or equal to
    * sizeof(VkDrawIndexedIndirectCommand)"
    *
    * and
    *
    *    "If drawCount is less than or equal to one, stride is ignored."
    */
   if (drawCount > 1) {
      assert(stride % 4 == 0);
      assert(stride >= sizeof(VkDrawIndexedIndirectCommand));
   }

   const bool prev_hoist_req = cmd->state.gfx.g17p_hoist_preamble_requested;
   const uint64_t prev_hoist_va = cmd->state.gfx.g17p_hoisted_preamble_va;
   if (drawCount >= HK_PREAMBLE_HOIST_MIN_DRAWS)
      cmd->state.gfx.g17p_hoist_preamble_requested = true;

   if (hk_g17p_draw_robust_multi(cmd, buffer, drawCount, stride)) {
      cmd->state.gfx.g17p_hoist_preamble_requested = prev_hoist_req;
      cmd->state.gfx.g17p_hoisted_preamble_va = prev_hoist_va;
      return;
   }

   if (try_gpu_coalesce &&
       drawCount >= HK_INDIRECT_VDM_COALESCE_MIN_DIRECT_DRAWS &&
       drawCount <= LIBAGX_INDIRECT_VDM_COALESCE_MAX_DRAWS &&
       hk_agx3_draw_indirect_gpu(cmd, buffer, 0, drawCount, stride, true,
                                 true)) {
      cmd->state.gfx.g17p_hoist_preamble_requested = prev_hoist_req;
      cmd->state.gfx.g17p_hoisted_preamble_va = prev_hoist_va;
      return;
   }

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                     AGX_CS_GENERATION_AGX2;
   int eligible =
      agx_chip_native_or_m5(dev->dev.chip) ? -1 : 0;
   unsigned fast_attempts = 0;
   for (unsigned draw_id = 0; draw_id < drawCount; ++draw_id) {
      uint64_t addr = buffer + (uint64_t)stride * draw_id;
      struct hk_addr_range buf = cmd->state.gfx.index.buffer;

      hk_draw_indirect_record(
         cmd, draw_id,
         agx_draw_indexed_indirect(addr, buf.addr, buf.range, 0, 0),
         &eligible);
      if (agx2 && draw_id == 0 && drawCount > 1 &&
          !vk_command_buffer_has_error(&cmd->vk)) {
         const uint32_t next = hk_agx2_emit_indirect_multi(
            cmd, buffer, stride, 1, drawCount, true);
         draw_id = next - 1;
         continue;
      }
      if (eligible > 0 && draw_id >= 1 && draw_id + 1 < drawCount &&
          fast_attempts < 2 && !vk_command_buffer_has_error(&cmd->vk)) {
         struct hk_addr_range tpl_buf = cmd->state.gfx.index.buffer;
         struct agx_draw tpl = agx_draw_indexed_indirect(
            buffer, tpl_buf.addr, tpl_buf.range, 0, 0);
         hk_g17p_normalize_indirect_draw(cmd, &tpl);
         const uint32_t next = hk_agx3_emit_indirect_multi(
            cmd, &tpl, buffer, stride, draw_id + 1, drawCount, NULL);
         if (next == draw_id + 1)
            fast_attempts = 2;
         else
            fast_attempts++;
         draw_id = next - 1;
      }
   }

   cmd->state.gfx.g17p_hoist_preamble_requested = prev_hoist_req;
   cmd->state.gfx.g17p_hoisted_preamble_va = prev_hoist_va;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                          VkDeviceSize offset, uint32_t drawCount,
                          uint32_t stride)
{
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);

   hk_draw_indexed_indirect_inner(
      commandBuffer, hk_buffer_address_ro(buffer, offset), drawCount, stride,
      true);
}

static bool
hk_vdm_spans_grow(struct hk_cmd_buffer *cmd,
                  struct libagx_vdm_draw_span **spans,
                  struct libagx_vdm_draw_span *stack_spans,
                  uint32_t *span_cap, uint32_t num_spans)
{
   uint32_t new_cap = *span_cap * 2;
   struct libagx_vdm_draw_span *grown =
      malloc((size_t)new_cap * sizeof(*grown));
   if (!grown) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   memcpy(grown, *spans, (size_t)num_spans * sizeof(*grown));
   if (*spans != stack_spans)
      free(*spans);
   *spans = grown;
   *span_cap = new_cap;
   return true;
}

static bool
hk_vdm_spans_append_one(struct hk_cmd_buffer *cmd,
                        struct libagx_vdm_draw_span **spans,
                        struct libagx_vdm_draw_span *stack_spans,
                        uint32_t *span_cap, uint32_t *num_spans,
                        uint32_t draw_id, uint64_t draw_addr)
{
   if (libagx_vdm_span_append(*spans, num_spans, *span_cap, draw_id, draw_addr))
      return true;
   if (!hk_vdm_spans_grow(cmd, spans, stack_spans, span_cap, *num_spans))
      return false;

   ASSERTED bool appended =
      libagx_vdm_span_append(*spans, num_spans, *span_cap, draw_id, draw_addr);
   assert(appended);
   return true;
}

static bool
hk_vdm_spans_append_range(struct hk_cmd_buffer *cmd,
                          struct libagx_vdm_draw_span **spans,
                          struct libagx_vdm_draw_span *stack_spans,
                          uint32_t *span_cap, uint32_t *num_spans,
                          uint32_t first, uint32_t count, uint64_t base_addr,
                          uint32_t stride)
{
   assert(count > 0 && stride > 0);
   if (*num_spans > 0) {
      struct libagx_vdm_draw_span *last = &(*spans)[*num_spans - 1];
      if (last->first + last->count == first && last->stride == stride &&
          base_addr == last->base_addr + (uint64_t)last->count * stride) {
         last->count += count;
         return true;
      }
   }

   if (*num_spans >= *span_cap &&
       !hk_vdm_spans_grow(cmd, spans, stack_spans, span_cap, *num_spans))
      return false;

   (*spans)[(*num_spans)++] = (struct libagx_vdm_draw_span){
      .base_addr = base_addr,
      .first = first,
      .count = count,
      .stride = stride,
   };
   return true;
}

/* Emit consecutive AGX2 records in the current stream chunk. Draw 0 has
 * already published all graphics state. Only the vertex uniforms for draw
 * parameters or DrawID can move. Keep the complete VDM vertex update when
 * they do, including the vertex counts and output state.
 */
static inline uint32_t
hk_uploader_room(const struct hk_uploader *u, uint32_t alignment)
{
   if (!u->map)
      return 0;
   const uint32_t off = align(u->offset, alignment);
   return off < u->capacity ? u->capacity - off : 0;
}

static bool
hk_agx2_emit_indirect_count_chunk(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  struct agx_draw draw, uint32_t first,
                                  uint32_t count, uint32_t stride,
                                  struct hk_agx2_vertex_state *vertex)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *vs = hk_bound_hw_vs(gfx);
   struct hk_linked_shader *linked = gfx->linked[MESA_SHADER_VERTEX];
   const enum agx_chip records = agx_vdm_index_list_record_chip(dev->dev.chip);
   const uint32_t restart = hk_draw_restart_index(cmd, draw);
   uint8_t *out = cs->current;

   /* Pre-pack the AGX2 VDM indirect draw record once; only the 8-byte
    * INDEX_LIST_INDIRECT_BUFFER address changes between consecutive draws. */
   uint32_t draw_tmpl[8];
   uint32_t *draw_end =
      agx_vdm_draw(draw_tmpl, records, draw, gfx->topology, restart);
   const size_t draw_bytes = (size_t)((uint8_t *)draw_end - (uint8_t *)draw_tmpl);
   const unsigned indirect_word_idx = draw.indexed ? 2u : 1u;
   assert(!agx_vdm_index_list_direct_target_supported_inline(records));
   assert(draw_bytes >= (indirect_word_idx + 2u) * sizeof(uint32_t));

   if (!vertex) {
      for (uint32_t i = 0; i < count; ++i, draw.b.ptr += stride) {
         agx_pack(&draw_tmpl[indirect_word_idx], INDEX_LIST_INDIRECT_BUFFER,
                  cfg) {
            cfg.address_hi = draw.b.ptr >> 32;
            cfg.address_lo = draw.b.ptr & BITFIELD_MASK(32);
         }
         memcpy(out, draw_tmpl, draw_bytes);
         out += draw_bytes;
      }
   } else {
      const bool uses_base_param = linked->b.uses_base_param;
      const bool uses_draw_id = vs->b.info.uses_draw_id;
      const uint64_t base_param_off =
         draw.indexed ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
                      : offsetof(VkDrawIndirectCommand, firstVertex);

      uint8_t stack_usc[512];
      struct hk_agx2_vs_usc_template usc_tmpl;
      if (!hk_agx2_build_vs_usc_template(cmd, vs, linked, uses_base_param,
                                         uses_draw_id, stack_usc,
                                         sizeof(stack_usc), &usc_tmpl))
         return false;

      const size_t usc_stride = ALIGN_POT(usc_tmpl.size, 64);
      const bool copy_padded_usc = usc_stride <= sizeof(stack_usc) &&
                                   usc_tmpl.buf == stack_usc;
      if (copy_padded_usc && usc_stride > usc_tmpl.size)
         memset(usc_tmpl.buf + usc_tmpl.size, 0, usc_stride - usc_tmpl.size);
      const size_t rec_bytes = sizeof(*vertex) + draw_bytes;
      uint8_t rec_tmpl[sizeof(*vertex) + sizeof(draw_tmpl)];
      memcpy(rec_tmpl, vertex, sizeof(*vertex));
      memcpy(rec_tmpl + sizeof(*vertex), draw_tmpl, draw_bytes);
      uint32_t *rec_shader_word =
         (uint32_t *)(rec_tmpl + offsetof(struct hk_agx2_vertex_state, shader));
      uint32_t *rec_indirect_words =
         (uint32_t *)(rec_tmpl + sizeof(*vertex)) + indirect_word_idx;

      uint64_t last_draw_params = 0;
      uint64_t last_draw_id_ptr = 0;
      bool ok = true;

      for (uint32_t emitted = 0; emitted < count;) {
         uint32_t batch_n = count - emitted;
         const uint32_t usc_room = hk_uploader_room(&cmd->uploader.usc, 64);
         const uint32_t usc_fit = usc_room >= usc_stride
                                     ? usc_room / (uint32_t)usc_stride
                                     : HK_CMD_BO_SIZE / (uint32_t)usc_stride;
         batch_n = MIN2(batch_n, MAX2(1u, usc_fit));
         if (uses_draw_id) {
            const uint32_t id_room = hk_uploader_room(&cmd->uploader.main, 4);
            const uint32_t id_fit = id_room >= sizeof(uint32_t)
                                       ? id_room / (uint32_t)sizeof(uint32_t)
                                       : HK_CMD_BO_SIZE / (uint32_t)sizeof(uint32_t);
            batch_n = MIN2(batch_n, MAX2(1u, id_fit));
         }

         struct agx_ptr ids = {0};
         if (uses_draw_id) {
            ids = hk_pool_alloc(cmd, batch_n * sizeof(uint32_t), 4);
            if (!ids.cpu) {
               ok = false;
               break;
            }
            uint32_t *dst_ids = ids.cpu;
            const uint32_t base_id = first + emitted;
            for (uint32_t k = 0; k < batch_n; ++k)
               dst_ids[k] = base_id + k;
         }

         struct agx_ptr usc =
            hk_pool_usc_alloc(cmd, batch_n * usc_stride, 64);
         if (!usc.cpu) {
            ok = false;
            break;
         }

         const uint64_t last_program = agx_usc_addr(
            &dev->dev, usc.gpu + (uint64_t)(batch_n - 1u) * usc_stride);
         if (unlikely(last_program > UINT32_MAX)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            ok = false;
            break;
         }

         uint8_t *usc_dst = usc.cpu;
         uint64_t usc_gpu = usc.gpu;
         uint64_t id_gpu = ids.gpu;

         for (uint32_t k = 0; k < batch_n;
              ++k, draw.b.ptr += stride, usc_dst += usc_stride,
              usc_gpu += usc_stride, id_gpu += sizeof(uint32_t)) {
            if (uses_base_param) {
               last_draw_params = draw.b.ptr + base_param_off;
               struct agx_usc_builder pb = agx_usc_builder(
                  usc_tmpl.buf + usc_tmpl.draw_params_off,
                  usc_tmpl.size - usc_tmpl.draw_params_off);
               agx_usc_uniform(&pb,
                               AGX_ABI_VUNI_FIRST_VERTEX(usc_tmpl.vbo_count),
                               4, last_draw_params);
            }
            if (uses_draw_id) {
               last_draw_id_ptr = id_gpu;
               struct agx_usc_builder pb = agx_usc_builder(
                  usc_tmpl.buf + usc_tmpl.draw_id_off,
                  usc_tmpl.size - usc_tmpl.draw_id_off);
               agx_usc_uniform(&pb, AGX_ABI_VUNI_DRAW_ID(usc_tmpl.vbo_count),
                               1, last_draw_id_ptr);
            }

            if (likely(copy_padded_usc)) {
               for (size_t off = 0; off < usc_stride; off += 64)
                  memcpy(usc_dst + off, usc_tmpl.buf + off, 64);
            } else {
               memcpy(usc_dst, usc_tmpl.buf, usc_tmpl.size);
            }

            agx_pack(rec_shader_word, VDM_STATE_VERTEX_SHADER_WORD_1, cfg)
               cfg.pipeline = agx_usc_addr(&dev->dev, usc_gpu);
            agx_pack(rec_indirect_words, INDEX_LIST_INDIRECT_BUFFER, cfg) {
               cfg.address_hi = draw.b.ptr >> 32;
               cfg.address_lo = draw.b.ptr & BITFIELD_MASK(32);
            }
            if (likely(rec_bytes == 40))
               memcpy(out, rec_tmpl, 40);
            else if (likely(rec_bytes == 48))
               memcpy(out, rec_tmpl, 48);
            else
               memcpy(out, rec_tmpl, rec_bytes);
            out += rec_bytes;
         }

         emitted += batch_n;
      }

      if (usc_tmpl.buf != stack_usc)
         free(usc_tmpl.buf);

      if (!ok)
         return false;

      memcpy(vertex, rec_tmpl, sizeof(*vertex));
      memcpy(cs->agx2_vdm_vs_emitted, vertex, sizeof(*vertex));
      cs->agx2_vdm_vs_emitted_valid = true;

      gfx->draw_params = last_draw_params;
      gfx->g17p_draw_params_host_valid = false;
      if (uses_draw_id) {
         gfx->draw_id_ptr = last_draw_id_ptr;
         gfx->g17p_draw_id_value = first + count - 1u;
         gfx->g17p_draw_id_host_valid = true;
         hk_upload_stat(cmd, draw_id_uploads, count);
         hk_upload_stat(cmd, draw_id_bytes, count * sizeof(uint32_t));
      } else {
         gfx->draw_id_ptr = 0;
         gfx->g17p_draw_id_host_valid = false;
      }
   }

#ifndef NDEBUG
   {
      struct agx_draw last_draw = draw;
      last_draw.b.ptr -= stride;
      uint32_t ref[8];
      uint32_t *ref_end =
         agx_vdm_draw(ref, records, last_draw, gfx->topology, restart);
      assert((size_t)((uint8_t *)ref_end - (uint8_t *)ref) == draw_bytes);
      assert(memcmp(out - draw_bytes, ref, draw_bytes) == 0);
   }
#endif

   cs->current = out;
   cs->stats.calls += count;
   cs->stats.cmds += count;
   hk_upload_stat(cmd, draws, count);
   return true;
}

static uint32_t
hk_agx2_emit_indirect_multi(struct hk_cmd_buffer *cmd, uint64_t base,
                            uint32_t stride, uint32_t first,
                            uint32_t draw_count, bool indexed)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct hk_cs *cs = cmd->current_cs.gfx;

   if (first >= draw_count || !cs || dev->frame_anatomy ||
       hk_attachmentless_render(cs) || dyn->rs.rasterizer_discard_enable ||
       gfx->shaders[MESA_SHADER_MESH] || gfx->shaders[MESA_SHADER_TASK])
      return first;

   const uint64_t last_addr = base + (uint64_t)stride * (draw_count - 1u);
   if ((base & 3u) || (stride & 3u) || last_addr < base ||
       last_addr >= (UINT64_C(1) << 48))
      return first;

   struct hk_addr_range ib = gfx->index.buffer;
   struct agx_draw draw =
      indexed ? agx_draw_indexed_indirect(base + (uint64_t)first * stride,
                                          ib.addr, ib.range, gfx->index.size,
                                          dyn->ia.primitive_restart_enable)
              : agx_draw_indirect(base + (uint64_t)first * stride);
   hk_g17p_normalize_indirect_draw(cmd, &draw);

   if (!hk_g17p_indirect_records_eligible(cmd, &draw, false))
      return first;

   const enum agx_chip records = agx_vdm_index_list_record_chip(dev->dev.chip);
   uint32_t record_size = agx_vdm_draw_size(records, draw);
   struct hk_agx2_vertex_state state, *vertex = NULL;
   if (hk_gfx_republishes_render_state(cmd)) {
      state = hk_agx2_pack_vertex_state(cmd, hk_bound_hw_vs(gfx));
      vertex = &state;
      record_size += sizeof(state);
   }

   while (first < draw_count) {
      hk_ensure_cs_has_space(cmd, cs, record_size);
      if (vk_command_buffer_has_error(&cmd->vk))
         break;

      const size_t available = cs->end - cs->current -
         AGX_VDM_STREAM_LINK_LENGTH - HK_CS_SPACE_PADDING;
      const uint32_t count =
         MIN2(draw_count - first, (uint32_t)(available / record_size));
      assert(count > 0);

      draw.b.ptr = base + (uint64_t)first * stride;
      if (!hk_agx2_emit_indirect_count_chunk(cmd, cs, draw, first, count,
                                            stride, vertex))
         break;
      first += count;
   }

   return first;
}

/*
 * Fast path for vkCmdDrawIndirectCount / vkCmdDrawIndexedIndirectCount:
 *
 * Record the maxDrawCount indirect draws directly against the application's
 * indirect buffer (avoiding the O(maxDrawCount) copy/zero pass), track each
 * draw's starting VDM GPU address as compact constant-stride spans, and
 * dispatch a 1-thread pre-graphics compute kernel that overwrites the first
 * 8 bytes of draw `*countBuffer` with a non-returning VDM_STREAM_LINK jumping
 * past the entire multi-draw.
 *
 * When draws 1..maxDrawCount-1 do not republish per-draw vertex state on
 * native AGX3 / HAL300 targets, emit them chunk-by-chunk from a prepacked
 * indirect-record template (updating only the two indirect-buffer address
 * words per draw) so CPU recording stays linear in memory bandwidth rather
 * than per-draw state overhead.
 *
 * Returns true if this path handled the command (including on command-buffer
 * error), or false to fall back to the generic libagx_predicate_indirect path.
 */
static bool
hk_draw_indirect_count_vdm_truncate(struct hk_cmd_buffer *cmd, uint64_t in,
                                    uint64_t in_size_B, uint64_t count_addr,
                                    uint32_t maxDrawCount, uint32_t stride,
                                    bool indexed)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const size_t out_stride = sizeof(uint32_t) * (indexed ? 5 : 4);

   /* Reusable command buffers patch the VDM stream in place across serial
    * submissions (saving/restoring the previously patched 8 bytes). Concurrent
    * submissions of the same command buffer would race on that state. */
   if (maxDrawCount <= 1 || !agx_chip_vdm_stream_link_supported(dev->dev.chip) ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) ||
       stride < out_stride || !in)
      return false;

   /* Require every recorded indirect-command address to lie within the bound
    * buffer (in_size_B bytes from in) so no VDM record references
    * out-of-range GPU addresses. */
   if ((uint64_t)stride * (maxDrawCount - 1) + out_stride > in_size_B)
      return false;

   /* Exclude draws that dispatch per-draw pre-graphics compute work, split the
    * graphics control stream, use multiview, or emit transform feedback. */
   if (gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       mesa_prim_has_adjacency(
          vk_topology_to_mesa(dyn->ia.primitive_topology)) ||
       hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                       cmd->conditional_meta) ||
       (gfx->descriptors.root.draw.pipeline_stats_flags &
        (VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
         VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
         VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)) ||
       hk_prims_generated_active(cmd) || gfx->xfb_enabled ||
       gfx->render.view_mask ||
       (dyn->ms.rasterization_samples && !gfx->render.tilebuffer.nr_samples))
      return false;

   /* Draws with depthBiasEnable can split the graphics control stream on a
    * dbias_is_int transition inside hk_flush_gfx_state(); keep them on the
    * O(maxDrawCount) predicate pass. */
   if (dyn->rs.depth_bias.enable) {
      perf_debug(cmd, "DrawIndirectCount: depthBiasEnable falls back to "
                      "O(maxDrawCount) predicate pass");
      return false;
   }

   if (indexed) {
      struct hk_addr_range ib = gfx->index.buffer;
      struct agx_draw probe =
         agx_draw_indexed_indirect(in, ib.addr, ib.range, 0, 0);
      probe.restart = dyn->ia.primitive_restart_enable;
      probe.index_size = gfx->index.size;
      if (agx_chip_native_or_m5(dev->dev.chip) &&
          probe.index_buffer_range_B == 0) {
         probe.index_buffer = AGX_ZERO_PAGE_ADDRESS;
         probe.index_buffer_range_B = 4;
         probe.start = 0;
      }
      if ((probe.index_size != AGX_INDEX_SIZE_U8 &&
           probe.index_size != AGX_INDEX_SIZE_U16 &&
           probe.index_size != AGX_INDEX_SIZE_U32) ||
          !probe.index_buffer || hk_needs_index_robustness(cmd, &probe, NULL))
         return false;
   }

   /* Rule out mid-draw graphics stream splits in hk_flush_gfx_state(), leaving
    * margin for draw 0's own scissor/depth-bias records before subsequent draws
    * reuse the same tail. */
   struct hk_cs *existing = cmd->current_cs.gfx;
   if (existing) {
      const unsigned ppp_margin =
         2 * (AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS + 1);
      if (existing->m5_continued_pass ||
          (agx_chip_native_agx3(dev->dev.chip) &&
           (existing->scissor.size / AGX_SCISSOR_LENGTH + ppp_margin >
               UINT16_MAX ||
            existing->depth_bias.size / AGX_DEPTH_BIAS_LENGTH + ppp_margin >
               UINT16_MAX)))
         return false;
   }

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
   if (!cs)
      return true;

   struct libagx_vdm_draw_span stack_spans[64];
   struct libagx_vdm_draw_span *spans = stack_spans;
   uint32_t span_cap = ARRAY_SIZE(stack_spans);
   uint32_t num_spans = 0;

   int eligible = agx_chip_native_or_m5(dev->dev.chip) ? -1 : 0;
   struct hk_addr_range ib = gfx->index.buffer;

   /* Draw 0 flushes any pending graphics state through the standard path. */
   {
      hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
      if (vk_command_buffer_has_error(&cmd->vk))
         goto out;

      const uint64_t draw_addr = hk_cs_current_addr(cs);
      const uint64_t chunk_before = cs->chunk.gpu;
      const uint8_t *cur_before = cs->current;

      struct agx_draw draw0 =
         indexed ? agx_draw_indexed_indirect(in, ib.addr, ib.range, 0, 0)
                 : agx_draw_indirect(in);
      hk_draw_indirect_record(cmd, 0, draw0, &eligible);
      if (vk_command_buffer_has_error(&cmd->vk))
         goto out;

      if (unlikely(!libagx_vdm_draw_site_valid(cs, cmd->current_cs.gfx,
                                               chunk_before, cs->chunk.gpu,
                                               cur_before, cs->current))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto out;
      }

      if (!hk_vdm_spans_append_one(cmd, &spans, stack_spans, &span_cap,
                                   &num_spans, 0, draw_addr))
         goto out;
   }

   /* Fast chunked template emission for draws 1..maxDrawCount-1 when every
    * subsequent record is an identical native AGX3 / HAL300 indirect Index
    * List differing only in its 48-bit indirect-command pointer. */
   bool emitted_fast = false;
   const uint64_t last_in = in + (uint64_t)stride * (maxDrawCount - 1);
   if (agx_chip_native_or_m5(dev->dev.chip) &&
       !hk_gfx_republishes_render_state(cmd) && (in & 3u) == 0 &&
       last_in >= in && last_in < (UINT64_C(1) << 48)) {
      struct agx_draw next_draw =
         indexed ? agx_draw_indexed_indirect(in + stride, ib.addr, ib.range, 0, 0)
                 : agx_draw_indirect(in + stride);
      hk_g17p_normalize_indirect_draw(cmd, &next_draw);

      uint32_t size_word = 0;
      bool ib_ok = !indexed;
      if (indexed &&
          agx_draw_indirect_index_buffer_size_word(next_draw, &size_word)) {
         const unsigned ib_align = agx_index_size_to_B(next_draw.index_size);
         const uint64_t limit = UINT64_C(1) << 48;
         ib_ok = next_draw.index_buffer &&
                 (next_draw.index_buffer & (ib_align - 1)) == 0 &&
                 next_draw.index_buffer < limit &&
                 next_draw.index_buffer_range_B > 0 &&
                 next_draw.index_buffer_range_B <= limit - next_draw.index_buffer;
      }

      const enum agx_chip record_chip =
         agx_vdm_index_list_record_chip(dev->dev.chip);
      struct agx_vdm_index_list_indirect_words tmpl;
      if (ib_ok && hk_g17p_indirect_records_eligible(cmd, &next_draw, false) &&
          agx_vdm_index_list_indirect_pack_words(
             record_chip, (uint8_t)gfx->topology, indexed, next_draw.restart,
             (uint8_t)next_draw.index_size,
             indexed ? next_draw.index_buffer : 0, next_draw.b.ptr,
             indexed ? hk_draw_restart_index(cmd, next_draw) : 0, size_word,
             &tmpl)) {
         const unsigned rec_words = tmpl.count;
         const uint32_t rec_bytes = rec_words * sizeof(uint32_t);
         const unsigned addr_hi_idx = indexed ? 4u : 1u;
         const unsigned addr_lo_idx = indexed ? 5u : 2u;
         const uint32_t remaining = maxDrawCount - 1;
         assert(rec_bytes >= AGX_VDM_STREAM_LINK_LENGTH);

         /* Hoist per-draw bookkeeping once for draws 1..maxDrawCount-1,
          * matching hk_g17p_emit_indirect_record(..., republishes=false). */
         hk_g17p_note_depth_use(cmd);
         cs->g17p_primitive_bound = UINT64_MAX;
         cs->stats.calls += remaining;
         hk_upload_stat(cmd, draws, remaining);
         if (agx_chip_native_agx3(dev->dev.chip) ||
             (agx_chip_g17_m5(dev->dev.chip) && indexed))
            cs->restart_index_set = false;
         hk_note_attachmentless_draws(cmd, cs, remaining);
         hk_note_pre_raster_images(cmd, cs);
         hk_m5_note_render_resources(cmd, cs);
         if (unlikely(dev->frame_anatomy)) {
            hk_frame_anatomy_note_fs(cs, hk_bound_fs(cmd));
            hk_frame_anatomy_note_vs(cs, hk_bound_hw_vs(gfx));
            hk_frame_anatomy_note_m5_fragment(cs);
         }
         cs->stats.cmds += remaining;

         const size_t reserve = AGX_VDM_STREAM_LINK_LENGTH + HK_CS_SPACE_PADDING;
         uint32_t draw_id = 1;
         uint64_t addr = in + stride;
         while (draw_id < maxDrawCount) {
            hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
            if (vk_command_buffer_has_error(&cmd->vk))
               goto out;

            const size_t rem = (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current);
            assert(rem > reserve);
            assert(((uintptr_t)cs->current & 3u) == 0);
            const uint32_t batch_n =
               MIN2(maxDrawCount - draw_id, (uint32_t)((rem - reserve) / rec_bytes));
            assert(batch_n >= 1);

            const uint64_t chunk_addr = hk_cs_current_addr(cs);
            if (!hk_vdm_spans_append_range(cmd, &spans, stack_spans, &span_cap,
                                           &num_spans, draw_id, batch_n,
                                           chunk_addr, rec_bytes))
               goto out;

            uint32_t *dst = (uint32_t *)cs->current;
            ASSERTED const uint32_t *batch_dst0 = dst;
            ASSERTED const uint64_t batch_addr0 = addr;
            for (uint32_t k = 0; k < batch_n; ++k, addr += stride, dst += rec_words) {
               memcpy(dst, tmpl.words, rec_bytes);
               dst[addr_hi_idx] = (uint32_t)((addr >> 32) & 0xffffu);
               dst[addr_lo_idx] = (uint32_t)addr;
            }
            cs->current = dst;

#ifndef NDEBUG
            {
               const uint64_t check_addrs[2] = {
                  batch_addr0,
                  batch_addr0 + (uint64_t)stride * (batch_n - 1),
               };
               const uint32_t *check_ptrs[2] = {
                  batch_dst0,
                  batch_dst0 + (size_t)(batch_n - 1) * rec_words,
               };
               for (unsigned c = 0; c < 2; ++c) {
                  struct agx_vdm_index_list_indirect_words ref;
                  bool ok = agx_vdm_index_list_indirect_pack_words(
                     record_chip, (uint8_t)gfx->topology, indexed,
                     next_draw.restart, (uint8_t)next_draw.index_size,
                     indexed ? next_draw.index_buffer : 0, check_addrs[c],
                     indexed ? hk_draw_restart_index(cmd, next_draw) : 0,
                     size_word, &ref);
                  assert(ok && ref.count == rec_words &&
                         memcmp(check_ptrs[c], ref.words, rec_bytes) == 0);
               }
            }
#endif
            draw_id += batch_n;
         }
         emitted_fast = true;
      }
   }

   if (agx_chip_command_stream_generation(dev->dev.chip) ==
          AGX_CS_GENERATION_AGX2 &&
       !dev->frame_anatomy && !hk_attachmentless_render(cs)) {
      struct agx_draw draw =
         indexed ? agx_draw_indexed_indirect(in + stride, ib.addr, ib.range,
                                             gfx->index.size,
                                             dyn->ia.primitive_restart_enable)
                 : agx_draw_indirect(in + stride);
      hk_g17p_normalize_indirect_draw(cmd, &draw);

      if (hk_g17p_indirect_records_eligible(cmd, &draw, false)) {
         const enum agx_chip records =
            agx_vdm_index_list_record_chip(dev->dev.chip);
         uint32_t record_size = agx_vdm_draw_size(records, draw);
         struct hk_agx2_vertex_state state, *vertex = NULL;
         if (hk_gfx_republishes_render_state(cmd)) {
            state = hk_agx2_pack_vertex_state(cmd, hk_bound_hw_vs(gfx));
            vertex = &state;
            record_size += sizeof(state);
         }

         assert(record_size >= AGX_VDM_STREAM_LINK_LENGTH);
         for (uint32_t first = 1; first < maxDrawCount;) {
            hk_ensure_cs_has_space(cmd, cs, record_size);
            if (vk_command_buffer_has_error(&cmd->vk))
               goto out;

            const size_t available = cs->end - cs->current -
               AGX_VDM_STREAM_LINK_LENGTH - HK_CS_SPACE_PADDING;
            const uint32_t count =
               MIN2(maxDrawCount - first, available / record_size);
            const uint64_t base = hk_cs_current_addr(cs);
            assert(count > 0);
            if (!hk_vdm_spans_append_range(cmd, &spans, stack_spans, &span_cap,
                                           &num_spans, first, count, base,
                                           record_size))
               goto out;

            draw.b.ptr = in + (uint64_t)first * stride;
            if (!hk_agx2_emit_indirect_count_chunk(cmd, cs, draw, first, count,
                                                  stride, vertex))
               goto out;
            assert(hk_cs_current_addr(cs) - base ==
                   (uint64_t)count * record_size);
            first += count;
         }
         emitted_fast = true;
      }
   }

   if (!emitted_fast) {
      for (uint32_t draw_id = 1; draw_id < maxDrawCount; ++draw_id) {
         hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
         if (vk_command_buffer_has_error(&cmd->vk))
            goto out;

         const uint64_t draw_addr = hk_cs_current_addr(cs);
         const uint64_t chunk_before = cs->chunk.gpu;
         const uint8_t *cur_before = cs->current;

         uint64_t addr = in + (uint64_t)stride * draw_id;
         struct agx_draw draw =
            indexed ? agx_draw_indexed_indirect(addr, ib.addr, ib.range, 0, 0)
                    : agx_draw_indirect(addr);

         hk_draw_indirect_record(cmd, draw_id, draw, &eligible);
         if (vk_command_buffer_has_error(&cmd->vk))
            goto out;

         if (unlikely(!libagx_vdm_draw_site_valid(cs, cmd->current_cs.gfx,
                                                  chunk_before, cs->chunk.gpu,
                                                  cur_before, cs->current))) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            goto out;
         }

         if (!hk_vdm_spans_append_one(cmd, &spans, stack_spans, &span_cap,
                                      &num_spans, draw_id, draw_addr))
            goto out;
      }
   }

   /* Ensure end_vdm_addr sits at a clean top-level VDM boundary with room for
    * subsequent commands or VDM_STREAM_TERMINATE (never chunk tail padding). */
   hk_ensure_cs_has_space(cmd, cs, HK_GFX_DRAW_RESERVATION);
   if (vk_command_buffer_has_error(&cmd->vk))
      goto out;

   const uint64_t end_vdm_addr = hk_cs_current_addr(cs);

   uint32_t link_words[2] = {0, 0};
   static_assert(sizeof(link_words) == AGX_VDM_STREAM_LINK_LENGTH,
                 "VDM stream link must be 8 bytes");
   void *link_end =
      hk_cmd_buffer_emit_cs_jump(cmd, link_words, end_vdm_addr, true);
   if ((uint8_t *)link_end != (uint8_t *)link_words + sizeof(link_words) ||
       vk_command_buffer_has_error(&cmd->vk))
      goto out;

   struct agx_ptr state =
      hk_pool_alloc(cmd, sizeof(struct libagx_vdm_truncate_state), 8);
   if (!state.cpu)
      goto out;
   memset(state.cpu, 0, sizeof(struct libagx_vdm_truncate_state));

   uint64_t spans_gpu =
      hk_pool_upload(cmd, spans, (size_t)num_spans * sizeof(*spans), 8);
   if (!spans_gpu)
      goto out;

   libagx_patch_vdm_indirect_count(cmd, agx_1d(1),
                                   AGX_BARRIER_ALL | AGX_PREGFX, state.gpu,
                                   spans_gpu, count_addr, num_spans,
                                   maxDrawCount, link_words[0], link_words[1]);

   /* When *countBuffer == 0, VDM jumps straight over draw 0 and any graphics
    * state draw 0 flushed. Invalidate all cached VDM state so any subsequent
    * draw in this render pass re-emits complete state at end_vdm_addr. */
   hk_cmd_buffer_dirty_all(cmd);
   cs->restart_index_set = false;
   cs->g17p_bind_tail.valid = false;
   cs->m5_ppp_emitted_valid = false;
   hk_cs_invalidate_vdm_vertex_state(cs);

out:
   if (spans != stack_spans)
      free(spans);
   return true;
}

/*
 * To implement drawIndirectCount generically, we dispatch a compute kernel to
 * patch the indirect buffer and then we dispatch the predicated maxDrawCount
 * indirect draws.
 */
static void
hk_draw_indirect_count(VkCommandBuffer commandBuffer, uint64_t in,
                       uint64_t in_size_B, uint64_t count_addr,
                       uint32_t maxDrawCount, uint32_t stride, bool indexed)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   perf_debug(cmd, "Draw indirect count");
   hk_m5_pass_merge_end_ordered(cmd, "indirect count draw");

   assert((stride % 4) == 0 && "aligned");

   /* The Vulkan commands are defined as no-ops for a zero maximum. Avoid a
    * zero-sized pool allocation and a zero-grid internal dispatch. */
   if (maxDrawCount == 0)
      return;

   size_t out_stride = sizeof(uint32_t) * (indexed ? 5 : 4);

   /* The pre-graphics compute builder, the VDM truncation patcher and the
    * predicate all read both buffers before the draw is recorded. */
   hk_xfer_check_draw(cmd, in, in + (uint64_t)stride * (maxDrawCount - 1) +
                                  out_stride);
   hk_xfer_check_draw(cmd, count_addr, count_addr + sizeof(uint32_t));

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool saved_hoist = gfx->g17p_hoist_preamble_requested;
   const uint64_t saved_preamble = gfx->g17p_hoisted_preamble_va;
   if (agx_chip_native_agx3(hk_cmd_buffer_device(cmd)->dev.chip) &&
       maxDrawCount >= HK_PREAMBLE_HOIST_MIN_DRAWS)
      gfx->g17p_hoist_preamble_requested = true;

   const bool built_on_gpu =
      hk_agx3_draw_indirect_gpu(cmd, in, count_addr, maxDrawCount, stride,
                               indexed, false);
   gfx->g17p_hoist_preamble_requested = saved_hoist;
   gfx->g17p_hoisted_preamble_va = saved_preamble;
   if (built_on_gpu)
      return;

   /* Draws the GPU builder does not take, and every chip it does not cover,
    * stop the VDM at the runtime count instead of predicating all
    * maxDrawCount records. */
   if (hk_draw_indirect_count_vdm_truncate(cmd, in, in_size_B, count_addr,
                                           maxDrawCount, stride, indexed))
      return;

   uint64_t patched = hk_pool_alloc(cmd, out_stride * maxDrawCount, 4).gpu;

   libagx_predicate_indirect(cmd, agx_1d(maxDrawCount),
                             AGX_BARRIER_ALL | AGX_PREGFX, patched, in,
                             count_addr, stride / 4, indexed);

   if (indexed) {
      hk_draw_indexed_indirect_inner(commandBuffer, patched, maxDrawCount,
                                     out_stride, false);
   } else {
      hk_draw_indirect_inner(commandBuffer, patched, maxDrawCount, out_stride,
                             false);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirectCount(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                        VkDeviceSize offset, VkBuffer countBuffer,
                        VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
                        uint32_t stride)
{
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(hk_buffer, count_buffer, countBuffer);

   hk_draw_indirect_count(
      commandBuffer, hk_buffer_address_ro(buffer, offset),
      offset < buffer->vk.size ? buffer->vk.size - offset : 0,
      hk_buffer_address_ro(count_buffer, countBufferOffset), maxDrawCount,
      stride, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                               VkDeviceSize offset, VkBuffer countBuffer,
                               VkDeviceSize countBufferOffset,
                               uint32_t maxDrawCount, uint32_t stride)
{
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(hk_buffer, count_buffer, countBuffer);

   hk_draw_indirect_count(
      commandBuffer, hk_buffer_address_ro(buffer, offset),
      offset < buffer->vk.size ? buffer->vk.size - offset : 0,
      hk_buffer_address_ro(count_buffer, countBufferOffset), maxDrawCount,
      stride, true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer,
                               uint32_t instanceCount, uint32_t firstInstance,
                               VkBuffer counterBuffer,
                               VkDeviceSize counterBufferOffset,
                               uint32_t counterOffset, uint32_t vertexStride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, counter, counterBuffer);

   perf_debug(cmd, "Draw indirect byte count");
   hk_m5_pass_merge_end_ordered(cmd, "indirect byte count draw");

   const uint64_t draw =
      hk_pool_alloc(cmd, sizeof(VkDrawIndirectCommand), 4).gpu;
   const uint64_t count =
      hk_buffer_address_ro(counter, counterBufferOffset);

   libagx_draw_indirect_byte_count(
      cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, draw, count,
      counterOffset, vertexStride, instanceCount, firstInstance);

   hk_draw_indirect_inner(commandBuffer, draw, 1,
                          sizeof(VkDrawIndirectCommand), false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer,
                                      uint32_t firstBinding,
                                      uint32_t bindingCount,
                                      const VkBuffer *pBuffers,
                                      const VkDeviceSize *pOffsets,
                                      const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   hk_cmd_mark_gfx_used(cmd);
   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(hk_buffer, buffer, pBuffers[i]);
      uint32_t idx = firstBinding + i;
      uint64_t size = pSizes ? pSizes[i] : VK_WHOLE_SIZE;

      gfx->xfb[idx] = hk_buffer_addr_range(buffer, pOffsets[i], size, false);
   }
}

/* counter_addrs[i] is the counter of binding firstCounterBuffer + i, 0 for
 * none. */
static void
hk_begin_end_xfb(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                 uint32_t counterBufferCount, const uint64_t *counter_addrs,
                 bool begin)

{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   hk_cmd_mark_gfx_used(cmd);
   /* The counter copies write application buffers ahead of the render. */
   hk_m5_pass_merge_end_ordered(cmd, "transform feedback");
   gfx->xfb_enabled = begin;

   /* If we haven't reserved XFB offsets yet for the command buffer, do so. */
   if (!gfx->xfb_offsets) {
      gfx->xfb_offsets = hk_pool_alloc(cmd, 4 * sizeof(uint32_t), 4).gpu;
   }

   struct libagx_xfb_counter_copy params = {};
   unsigned copies = 0;

   /* For CmdBeginTransformFeedbackEXT, we need to initialize everything */
   if (begin) {
      for (copies = 0; copies < 4; ++copies) {
         params.dest[copies] = gfx->xfb_offsets + copies * sizeof(uint32_t);
      }
   }

   for (unsigned i = 0; i < counterBufferCount; ++i) {
      if (!counter_addrs[i])
         continue;

      uint64_t cb_addr = counter_addrs[i];
      uint32_t cmd_idx = firstCounterBuffer + i;

      if (begin) {
         params.src[cmd_idx] = cb_addr;
      } else {
         params.dest[copies] = cb_addr;
         params.src[copies] = gfx->xfb_offsets + cmd_idx * sizeof(uint32_t);
         ++copies;
      }
   }

   if (begin)
      copies = 4;

   if (copies > 0) {
      perf_debug(cmd, "XFB counter copy");

      libagx_copy_xfb_counters(cmd, agx_1d(copies),
                               AGX_BARRIER_ALL | AGX_PREGFX,
                               hk_pool_upload(cmd, &params, sizeof(params), 8));
   }
}

static void
hk_xfb_counter_buffer_addrs(uint32_t firstCounterBuffer,
                            uint32_t counterBufferCount,
                            const VkBuffer *pCounterBuffers,
                            const VkDeviceSize *pCounterBufferOffsets,
                            uint64_t *addrs)
{
   assert(firstCounterBuffer + counterBufferCount <= MAX_XFB_BUFFERS);

   /* pCounterBuffers may be NULL with a non-zero count: no counter buffers. */
   for (uint32_t i = 0; i < counterBufferCount; ++i) {
      VK_FROM_HANDLE(hk_buffer, buffer,
                     pCounterBuffers ? pCounterBuffers[i] : VK_NULL_HANDLE);
      addrs[i] =
         buffer
            ? hk_buffer_address_rw(
                 buffer, pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0)
            : 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                                uint32_t firstCounterBuffer,
                                uint32_t counterBufferCount,
                                const VkBuffer *pCounterBuffers,
                                const VkDeviceSize *pCounterBufferOffsets)
{
   uint64_t addrs[MAX_XFB_BUFFERS];
   hk_xfb_counter_buffer_addrs(firstCounterBuffer, counterBufferCount,
                               pCounterBuffers, pCounterBufferOffsets, addrs);
   hk_begin_end_xfb(commandBuffer, firstCounterBuffer, counterBufferCount,
                    addrs, true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                              uint32_t firstCounterBuffer,
                              uint32_t counterBufferCount,
                              const VkBuffer *pCounterBuffers,
                              const VkDeviceSize *pCounterBufferOffsets)
{
   uint64_t addrs[MAX_XFB_BUFFERS];
   hk_xfb_counter_buffer_addrs(firstCounterBuffer, counterBufferCount,
                               pCounterBuffers, pCounterBufferOffsets, addrs);
   hk_begin_end_xfb(commandBuffer, firstCounterBuffer, counterBufferCount,
                    addrs, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginConditionalRenderingEXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   /* Predicated draws patch their records in pre-graphics compute. */
   hk_m5_pass_merge_end_ordered(cmd, "conditional rendering");
   hk_flush_deferred_clears(cmd);
   VK_FROM_HANDLE(hk_buffer, buffer, pConditionalRenderingBegin->buffer);
   struct hk_conditional_render_state *conditional =
      &cmd->state.conditional;

   assert(!conditional->active);
   conditional->address =
      hk_buffer_address_ro(buffer, pConditionalRenderingBegin->offset);
   conditional->active = true;
   conditional->inverted =
      pConditionalRenderingBegin->flags &
      VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;

   if (!conditional->address)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   struct hk_conditional_render_state *conditional =
      &cmd->state.conditional;

   assert(conditional->active);
   const bool inherited = conditional->inherited;
   *conditional = (struct hk_conditional_render_state){
      .inherited = inherited,
   };
}

/*
 * VK_KHR_device_address_commands. Each command takes the address the buffer
 * command takes for the same memory (hk_address_command_addr(): a read of a
 * sparse resident buffer still goes through its read-only shadow) and
 * records the same way.
 */

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindIndexBuffer3KHR(VkCommandBuffer commandBuffer,
                          const VkBindIndexBuffer3InfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   vk_cmd_set_index_buffer_type(&cmd->vk, pInfo->indexType);

   hk_cmd_mark_gfx_used(cmd);
   cmd->state.gfx.index = (struct hk_index_buffer_state){
      .buffer = hk_address_command_range(dev, &pInfo->addressRange,
                                         pInfo->addressFlags, true),
      .size =
         agx_translate_index_size(vk_index_type_to_bytes(pInfo->indexType)),
   };
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindVertexBuffers3KHR(VkCommandBuffer commandBuffer,
                            uint32_t firstBinding, uint32_t bindingCount,
                            const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   for (uint32_t i = 0; i < bindingCount; i++) {
      const VkBindVertexBuffer3InfoKHR *info = &pBindingInfos[i];
      const VkDeviceAddressRangeKHR range = {
         .address = info->addressRange.address,
         .size = info->addressRange.size,
      };

      if (info->setStride) {
         const VkDeviceSize stride = info->addressRange.stride;
         vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding + i, 1,
                                           &stride);
      }

      hk_cmd_bind_vertex_buffer(
         cmd, firstBinding + i,
         hk_address_command_range(dev, &range, info->addressFlags, true));
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirect2KHR(VkCommandBuffer commandBuffer,
                       const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   hk_draw_indirect_inner(
      commandBuffer,
      hk_address_command_addr(dev, pInfo->addressRange.address,
                              pInfo->addressFlags, true),
      pInfo->drawCount, pInfo->addressRange.stride, true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexedIndirect2KHR(VkCommandBuffer commandBuffer,
                              const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   hk_draw_indexed_indirect_inner(
      commandBuffer,
      hk_address_command_addr(dev, pInfo->addressRange.address,
                              pInfo->addressFlags, true),
      pInfo->drawCount, pInfo->addressRange.stride, true);
}

static void
hk_draw_indirect_count2(VkCommandBuffer commandBuffer,
                        const VkDrawIndirectCount2InfoKHR *pInfo, bool indexed)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   hk_draw_indirect_count(
      commandBuffer,
      hk_address_command_addr(dev, pInfo->addressRange.address,
                              pInfo->addressFlags, true),
      pInfo->addressRange.size,
      hk_address_command_addr(dev, pInfo->countAddressRange.address,
                              pInfo->countAddressFlags, true),
      pInfo->maxDrawCount, pInfo->addressRange.stride, indexed);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirectCount2KHR(VkCommandBuffer commandBuffer,
                            const VkDrawIndirectCount2InfoKHR *pInfo)
{
   hk_draw_indirect_count2(commandBuffer, pInfo, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexedIndirectCount2KHR(VkCommandBuffer commandBuffer,
                                   const VkDrawIndirectCount2InfoKHR *pInfo)
{
   hk_draw_indirect_count2(commandBuffer, pInfo, true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksIndirect2EXT(VkCommandBuffer commandBuffer,
                                const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   const uint64_t base = pInfo->addressRange.address;
   const uint64_t stride = pInfo->addressRange.stride;

   hk_foreach_view(cmd) {
      for (unsigned i = 0; i < pInfo->drawCount; ++i)
         hk_draw_mesh_native(cmd, base + i * stride, NULL, i, 0);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksIndirectCount2EXT(VkCommandBuffer commandBuffer,
                                     const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   const uint64_t base = pInfo->addressRange.address;
   const uint64_t stride = pInfo->addressRange.stride;
   const uint64_t count_address = pInfo->countAddressRange.address;

   hk_foreach_view(cmd) {
      for (unsigned i = 0; i < pInfo->maxDrawCount; ++i)
         hk_draw_mesh_native(cmd, base + i * stride, NULL, i, count_address);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirectByteCount2EXT(
   VkCommandBuffer commandBuffer, uint32_t instanceCount,
   uint32_t firstInstance,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfo,
   uint32_t counterOffset, uint32_t vertexStride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   perf_debug(cmd, "Draw indirect byte count");
   hk_m5_pass_merge_end_ordered(cmd, "indirect byte count draw");

   const uint64_t draw =
      hk_pool_alloc(cmd, sizeof(VkDrawIndirectCommand), 4).gpu;
   const uint64_t count =
      hk_address_command_addr(dev, pCounterInfo->addressRange.address,
                              pCounterInfo->addressFlags, true);

   libagx_draw_indirect_byte_count(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX,
                                   draw, count, counterOffset, vertexStride,
                                   instanceCount, firstInstance);

   hk_draw_indirect_inner(commandBuffer, draw, 1, sizeof(VkDrawIndirectCommand),
                          false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindTransformFeedbackBuffers2EXT(
   VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   hk_cmd_mark_gfx_used(cmd);
   for (uint32_t i = 0; i < bindingCount; i++) {
      gfx->xfb[firstBinding + i] =
         hk_address_command_range(dev, &pBindingInfos[i].addressRange,
                                  pBindingInfos[i].addressFlags, false);
   }
}

static void
hk_xfb_counter_range_addrs(uint32_t firstCounterRange,
                           uint32_t counterRangeCount,
                           const VkBindTransformFeedbackBuffer2InfoEXT *infos,
                           uint64_t *addrs)
{
   assert(firstCounterRange + counterRangeCount <= MAX_XFB_BUFFERS);

   /* pCounterInfos may be NULL with a non-zero count: no counters. A zero
    * address is no counter for that binding. */
   for (uint32_t i = 0; i < counterRangeCount; ++i)
      addrs[i] = infos ? infos[i].addressRange.address : 0;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginTransformFeedback2EXT(
   VkCommandBuffer commandBuffer, uint32_t firstCounterRange,
   uint32_t counterRangeCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   uint64_t addrs[MAX_XFB_BUFFERS];
   hk_xfb_counter_range_addrs(firstCounterRange, counterRangeCount,
                              pCounterInfos, addrs);
   hk_begin_end_xfb(commandBuffer, firstCounterRange, counterRangeCount, addrs,
                    true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndTransformFeedback2EXT(
   VkCommandBuffer commandBuffer, uint32_t firstCounterRange,
   uint32_t counterRangeCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   uint64_t addrs[MAX_XFB_BUFFERS];
   hk_xfb_counter_range_addrs(firstCounterRange, counterRangeCount,
                              pCounterInfos, addrs);
   hk_begin_end_xfb(commandBuffer, firstCounterRange, counterRangeCount, addrs,
                    false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   /* Predicated draws patch their records in pre-graphics compute. */
   hk_m5_pass_merge_end_ordered(cmd, "conditional rendering");
   hk_flush_deferred_clears(cmd);
   struct hk_conditional_render_state *conditional = &cmd->state.conditional;

   assert(!conditional->active);
   conditional->address = hk_address_command_addr(
      dev, pConditionalRenderingBegin->addressRange.address,
      pConditionalRenderingBegin->addressFlags, true);
   conditional->active = true;
   conditional->inverted = pConditionalRenderingBegin->flags &
                           VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;

   if (!conditional->address)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
}
