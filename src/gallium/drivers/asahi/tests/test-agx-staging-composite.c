/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Regression test for G13-G17 4K compressed staging-blit uploads and
 * compositing (mesa#1300).
 *
 * Chrome's Wayland GLES compositor uploads large compressed 2D surfaces via
 * PIPE_MAP_WRITE staging transfers and composites them into a 4K target every
 * frame. Ensure that:
 *  1. Staged writes to compressed 4K RGBA8 surfaces do not eagerly flush and
 *     submit the batch inside agx_transfer_unmap() (the regression fixed by
 *     4db5fff5abc).
 *  2. Multiple staged uploads + compositing blits into a 4K target defer
 *     submission until the explicit frame flush, keeping kernel submissions
 *     bounded (no extra staging-blit submits per transfer).
 *  3. Partial sub-rectangle staged writes likewise avoid eager batch flushes.
 */
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "drm-uapi/asahi_drm.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/box.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define WIDTH_4K  3840
#define HEIGHT_4K 2160
#define FRAMES    4

static unsigned submit_calls;
static unsigned submit_renders;
static unsigned submit_computes;

static int
count_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
             struct agx_submit_virt *virt)
{
   submit_calls++;
   const uint8_t *data = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   size_t cursor = 0;
   while (cursor < submit->cmdbuf_size) {
      CHECK(submit->cmdbuf_size - cursor >= sizeof(struct drm_asahi_cmd_header));
      const struct drm_asahi_cmd_header *h = (const void *)(data + cursor);
      CHECK(h->size <= submit->cmdbuf_size - cursor - sizeof(*h));
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER)
         submit_renders++;
      else if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE)
         submit_computes++;
      cursor += sizeof(*h) + h->size;
   }
   return 0;
}

static struct pipe_resource *
create_4k_rgba8(struct pipe_screen *screen)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = WIDTH_4K,
      .height0 = HEIGHT_4K,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      .usage = PIPE_USAGE_DEFAULT,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res != NULL);
   return res;
}

static void
composite_4k(struct pipe_context *pctx, struct pipe_resource *src,
             struct pipe_resource *dst)
{
   struct pipe_blit_info blit = {
      .dst = {
         .resource = dst,
         .level = 0,
         .format = dst->format,
         .box = { .x = 0, .y = 0, .z = 0, .width = WIDTH_4K, .height = HEIGHT_4K, .depth = 1 },
      },
      .src = {
         .resource = src,
         .level = 0,
         .format = src->format,
         .box = { .x = 0, .y = 0, .z = 0, .width = WIDTH_4K, .height = HEIGHT_4K, .depth = 1 },
      },
      .mask = PIPE_MASK_RGBA,
      .filter = PIPE_TEX_FILTER_LINEAR,
   };
   pctx->blit(pctx, &blit);
}

static void
flush_frame(struct pipe_screen *screen, struct pipe_context *pctx)
{
   struct pipe_fence_handle *fence = NULL;
   pctx->flush(pctx, &fence, 0);
   CHECK(fence != NULL);
   CHECK(screen->fence_finish(screen, pctx, fence, OS_TIMEOUT_INFINITE));
   screen->fence_reference(screen, &fence, NULL);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};

   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);

   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = count_submit;

   /* Direct Gallium context so submit counts reflect exact batch flushes. */
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource *src = create_4k_rgba8(screen);
   struct pipe_resource *dst = create_4k_rgba8(screen);

   /* On G13-G17, 4K RGBA8 render targets use logical compression and therefore
    * upload through a linear staging resource + GPU staging blit. */
   CHECK(ail_is_level_logically_compressed(&agx_resource(src)->layout, 0));
   CHECK(ail_is_level_logically_compressed(&agx_resource(dst)->layout, 0));

   /* 1. Multi-frame 4K full-surface staged upload + composite loop. */
   struct pipe_box full_box;
   u_box_2d(0, 0, WIDTH_4K, HEIGHT_4K, &full_box);

   for (unsigned frame = 0; frame < FRAMES; frame++) {
      const unsigned submits_start = submit_calls;
      struct pipe_transfer *xfer = NULL;
      uint8_t *map = pctx->texture_map(
         pctx, src, 0,
         PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
         &full_box, &xfer);
      CHECK(map != NULL && xfer != NULL);
      /* Write representative bytes without reading back staging memory. */
      memset(map, (uint8_t)(0x10 + frame), xfer->stride);
      memset(map + (size_t)(HEIGHT_4K - 1) * xfer->stride,
             (uint8_t)(0x80 + frame), xfer->stride);
      pctx->texture_unmap(pctx, xfer);

      /* Regression check (4db5fff5abc): agx_transfer_unmap must NOT eagerly
       * flush readers or submit the active upload batch for a GPU write
       * staging blit. */
      CHECK(submit_calls == submits_start);
      struct agx_batch *writer =
         agx_writer_get(ctx, agx_resource(src)->bo->handle);
      CHECK(writer != NULL && agx_batch_is_active(writer));

      composite_4k(pctx, src, dst);
      flush_frame(screen, pctx);

      /* Ensure the frame actually submitted GPU work. */
      CHECK(submit_calls > submits_start);
      /* Without eager staging flushes, a single upload + composite frame must
       * not exceed 2 kernel submissions (and coalesces to 1 when multi-pass
       * ordered submit grouping is active). */
      CHECK(submit_calls - submits_start <= 2);
   }

   /* 2. Partial-region staged upload (e.g. dirty-rect canvas damage) into the
    *    4K compressed surface must also avoid eager flushing inside
    *    agx_transfer_unmap(), even when two dirty rects upload back-to-back. */
   struct pipe_box tile_a, tile_b;
   u_box_2d(0, 0, 512, 512, &tile_a);
   u_box_2d(512, 512, 512, 512, &tile_b);

   const unsigned submits_partial = submit_calls;
   struct pipe_transfer *xfer_a = NULL;
   uint8_t *map_a = pctx->texture_map(pctx, src, 0, PIPE_MAP_WRITE, &tile_a, &xfer_a);
   CHECK(map_a != NULL && xfer_a != NULL);
   memset(map_a, 0x55, xfer_a->stride);
   pctx->texture_unmap(pctx, xfer_a);
   CHECK(submit_calls == submits_partial);
   struct agx_batch *writer_a = agx_writer_get(ctx, agx_resource(src)->bo->handle);
   CHECK(writer_a != NULL && agx_batch_is_active(writer_a));

   struct pipe_transfer *xfer_b = NULL;
   uint8_t *map_b = pctx->texture_map(pctx, src, 0, PIPE_MAP_WRITE, &tile_b, &xfer_b);
   CHECK(map_b != NULL && xfer_b != NULL);
   memset(map_b, 0xaa, xfer_b->stride);
   pctx->texture_unmap(pctx, xfer_b);
   CHECK(submit_calls == submits_partial);
   struct agx_batch *writer_b = agx_writer_get(ctx, agx_resource(src)->bo->handle);
   CHECK(writer_b != NULL && agx_batch_is_active(writer_b));

   composite_4k(pctx, src, dst);
   flush_frame(screen, pctx);
   CHECK(submit_calls > submits_partial);
   CHECK(submit_renders + submit_computes > 0);

   pipe_resource_reference(&dst, NULL);
   pipe_resource_reference(&src, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
