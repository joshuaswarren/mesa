/* SPDX-License-Identifier: MIT */
/* A context creates its kernel queue at its first submission, not before,
 * and a refused creation retires the batch and reports a reset. */
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include "util/driconf.h"
#include "util/xmlconfig.h"
#include "agx_state.h"
#include "agx_public.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%u: %s\n", __LINE__, #x); abort(); } } while (0)

static int (*real_ioctl)(struct agx_device *, unsigned, void *);
static unsigned creates, destroys;
static int create_error;

static int
counting_ioctl(struct agx_device *dev, unsigned request, void *arg)
{
   if (_IOC_NR(request) == _IOC_NR(DRM_IOCTL_ASAHI_QUEUE_CREATE)) {
      creates++;
      if (create_error) {
         errno = create_error;
         return -1;
      }
   } else if (request == DRM_IOCTL_ASAHI_QUEUE_DESTROY) {
      destroys++;
   }
   return real_ioctl(dev, request, arg);
}

static void
fill(struct pipe_context *ctx, struct pipe_resource *buf)
{
   const uint32_t value = 0x12345678;
   ctx->clear_buffer(ctx, buf, 0, buf->width0, &value, sizeof(value));
   ctx->flush(ctx, NULL, 0);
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
   CHECK(screen);
   struct agx_device *dev = agx_device(screen);
   real_ioctl = dev->ops.simple_ioctl;
   dev->ops.simple_ioctl = counting_ioctl;

   struct pipe_resource templ = {
      .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 4096, .height0 = 1, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_SHADER_BUFFER,
   };
   struct pipe_resource *buf = screen->resource_create(screen, &templ);
   CHECK(buf);

   /* A context that never submits holds no kernel queue. */
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   CHECK(ctx && creates == 0);
   ctx->flush(ctx, NULL, 0);
   CHECK(creates == 0);
   ctx->destroy(ctx);
   CHECK(creates == 0 && destroys == 0);

   /* The first submission creates it, later ones reuse it. */
   ctx = screen->context_create(screen, NULL, PIPE_CONTEXT_LOW_PRIORITY);
   CHECK(ctx && creates == 0);
   fill(ctx, buf);
   CHECK(creates == 1);
   /* The queue it created is also its sibling 0, which submissions name. */
   CHECK(agx_context(ctx)->queue_id != UINT32_MAX &&
         agx_context(ctx)->sib.id[0] == agx_context(ctx)->queue_id);
   fill(ctx, buf);
   CHECK(creates == 1);
   CHECK(ctx->get_device_reset_status(ctx) == PIPE_NO_RESET);
   ctx->destroy(ctx);
   CHECK(destroys == 1);

   /* No queue left: the batch is lost, the context reports a reset, and it
    * does not retry or destroy a queue it never had. */
   create_error = EBUSY;
   ctx = screen->context_create(screen, NULL, 0);
   CHECK(ctx);
   fill(ctx, buf);
   CHECK(creates == 2);
   CHECK(ctx->get_device_reset_status(ctx) == PIPE_GUILTY_CONTEXT_RESET);
   fill(ctx, buf);
   CHECK(creates == 2);
   ctx->destroy(ctx);
   CHECK(destroys == 1);

   pipe_resource_reference(&buf, NULL);
   screen->destroy(screen);
   close(fd);
   puts("PASS lazy kernel queue: none unused, one at first submit, refusal resets");
   return 0;
}
