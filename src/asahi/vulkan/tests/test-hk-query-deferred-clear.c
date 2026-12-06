/* SPDX-License-Identifier: MIT */

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_queue.h"

#undef NDEBUG
#include <assert.h>

/* Record the clear's launch on a CPU-backed stream. The driver still drops
 * the retained render, recycles it, selects the fill program and ends the
 * compute stream before acquiring the query stream.
 */
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier, enum libagx_program idx,
                                void *data, size_t data_size);

static struct hk_cs *last_fill_cs;

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   assert(idx == LIBAGX_FILL_UINT4);
   assert(!cmd->state.query_reset_recording);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   assert(cs);
   assert(!(cs->sync.kind & HK_SYNC_STAMP));
   cs->stats.cmds++;
   last_fill_cs = cs;
}

static struct hk_cs *
record_render(struct hk_cmd_buffer *cmd)
{
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *cs = hk_cs_create(cmd, false);
   assert(cs);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   cs->cr.process_empty_tiles = true;
   cs->current = hk_cmd_buffer_emit_vdm_terminate(cmd, cs->current);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

static void
test_query_after_clear(bool preceding_render, bool reset)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 3 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct hk_cs *render = preceding_render ? record_render(&cmd) : NULL;
   struct hk_cs *retained = record_render(&cmd);

   /* Two single-sample color attachments share the clear-only render. Each
    * becomes a compute fill, so the final CDM and VDM indices differ even
    * when there is a preceding render.
    */
   struct hk_image images[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct hk_image *img = &images[i];
      img->vk.image_type = VK_IMAGE_TYPE_2D;
      img->vk.extent = (VkExtent3D){4, 4, 1};
      img->vk.array_layers = img->vk.mip_levels = 1;
      img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img->plane_count = 1;
      img->planes[0].layout = (struct ail_layout){
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .tiling = AIL_TILING_TWIDDLED,
         .sample_count_sa = 1,
         .layer_stride_B = 64,
         .level_offsets_B = {0, 64},
      };
      cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
         (struct hk_deferred_clear){.image = img,
                                    .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
                                    .from_gfx = true,
                                    .vdm_cs = retained};
   }

   if (reset) {
      cmd.sync.kind_override = HK_SYNC_QRESET;
      cmd.state.query_reset_recording = true;
   }
   struct hk_cs *query =
      reset ? hk_query_reset_cs(&cmd) : hk_query_command_cs(&cmd);
   assert(query && !vk_command_buffer_has_error(&cmd.vk));
   assert(cmd.state.deferred_clear_count == 0);
   if (reset) {
      assert(cmd.state.query_reset_recording);
      assert(query->sync.kind == HK_SYNC_QRESET);
   }
   query->stats.cmds++;
   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   struct hk_cmd_buffer *cmds[] = {&cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   assert(queue.sync.submitted[HK_SYNC_VDM] == (unsigned)preceding_render);
   assert(queue.sync.submitted[HK_SYNC_CDM] == ARRAY_SIZE(images) + 1);
   assert(query->sync.resolved.barrier[HK_SYNC_VDM] ==
          (render ? render->sync.resolved.index : DRM_ASAHI_BARRIER_NONE));
   assert(query->sync.dep[HK_SYNC_VDM].cut == render);
   assert(query->sync.resolved.barrier[HK_SYNC_CDM] == ARRAY_SIZE(images));

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_pending_timestamp_before_query_reset(bool stamp_copy)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 5 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct agx_timestamp_req req = {
      .addr = 0x1000,
      .handle = 1,
      .offset_B = 0,
   };
   if (stamp_copy) {
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req);
      struct agx_timestamp_req req2 = {
         .addr = 0x1008,
         .handle = 1,
         .offset_B = 8,
      };
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req2);
      assert(cmd.sync.lead_ts.handle == req.handle);
      assert(cmd.sync.stamp_copy_count == 1);
   } else {
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, req);
   }

   struct hk_image img = {0};
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.extent = (VkExtent3D){4, 4, 1};
   img.vk.array_layers = img.vk.mip_levels = 1;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.plane_count = 1;
   img.planes[0].layout = (struct ail_layout){
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .layer_stride_B = 64,
      .level_offsets_B = {0, 64},
   };
   cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
      (struct hk_deferred_clear){.image = &img,
                                 .aspects = VK_IMAGE_ASPECT_COLOR_BIT};

   last_fill_cs = NULL;
   cmd.sync.kind_override = HK_SYNC_QRESET;
   cmd.state.query_reset_recording = true;
   struct hk_cs *query = hk_query_reset_cs(&cmd);
   assert(query && !vk_command_buffer_has_error(&cmd.vk));
   assert(cmd.state.deferred_clear_count == 0);
   assert(cmd.state.query_reset_recording);
   assert(query->sync.kind == HK_SYNC_QRESET);
   assert(last_fill_cs && (last_fill_cs->sync.kind & HK_SYNC_XFER) &&
          !(last_fill_cs->sync.kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)));
   query->stats.cmds++;
   cmd.sync.kind_override = 0;
   cmd.state.query_reset_recording = false;

   hk_sync_barrier(&cmd, HK_SYNC_XFER, HK_SYNC_GFX);
   struct hk_cs *render = record_render(&cmd);

   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   struct hk_cmd_buffer *cmds[] = {&cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   assert(render->sync.resolved.barrier[HK_SYNC_CDM] ==
          last_fill_cs->sync.resolved.index);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
   util_dynarray_fini(&cmd.sync_pass_records);
}

int
main(void)
{
   test_query_after_clear(false, false);
   test_query_after_clear(true, false);
   test_query_after_clear(false, true);
   test_pending_timestamp_before_query_reset(false);
   test_pending_timestamp_before_query_reset(true);
   return 0;
}
