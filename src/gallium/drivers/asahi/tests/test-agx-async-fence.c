/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* On a queue created with DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT the submit
 * ioctl returns before the work retires, so a batch that fails afterwards
 * only signals its output fence with the error. Retirement must read that
 * status from the exported sync_file and report the context as reset.
 *
 * The real Gallium batch submit and retirement run against the no-op shim;
 * only the kernel submit, the syncobj export and SYNC_IOC_FILE_INFO on the
 * exported file are replaced. No command executes on a GPU.
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>

#include "util/driconf.h"
#include "util/xmlconfig.h"
#include "agx_fence.h"
#include "agx_state.h"

/* after agx_state.h, as in the other gallium tests */
#include "agx_public.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

enum export_mode { EXPORT_OK, EXPORT_FAILS, EXPORT_NO_FD, EXPORT_FAILS_WITH_FD };

static enum export_mode export_mode;
static bool polls_pending;
static int info_status, info_errno;
static unsigned exports, infos, resets, wait_calls, sync_merges;
static unsigned wait_eintr_remaining;
static bool wait_errno_etime;
static enum pipe_reset_status last_reset;
static int sync_file = -1;

/* Whatever was exported has been closed again. */
static void
check_closed(void)
{
   if (sync_file >= 0) {
      CHECK(fcntl(sync_file, F_GETFD) == -1 && errno == EBADF);
      sync_file = -1;
   }
}

/* The shim stubs DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD; hand out a private file
 * whose SYNC_IOC_FILE_INFO the ioctl() below answers. */
int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   exports++;
   CHECK(handle);
   if (export_mode == EXPORT_FAILS)
      return -EINVAL;
   if (export_mode == EXPORT_FAILS_WITH_FD) {
      check_closed();
      sync_file = open("/dev/null", O_RDONLY | O_CLOEXEC);
      CHECK(sync_file >= 0);
      *sync_file_fd = sync_file;
      return -EIO;
   }
   if (export_mode == EXPORT_NO_FD) {
      *sync_file_fd = -1;
      return 0;
   }
   check_closed();
   sync_file = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(sync_file >= 0);
   *sync_file_fd = sync_file;
   return 0;
}

int
ioctl(int fd, unsigned long request, ...)
{
   va_list args;
   va_start(args, request);
   void *arg = va_arg(args, void *);
   va_end(args);

   if (fd >= 0 && fd == sync_file && request == SYNC_IOC_FILE_INFO) {
      infos++;
      if (info_errno) {
         errno = info_errno;
         return -1;
      }
      struct sync_file_info *info = arg;
      info->status = info_status;
      return 0;
   }

   if (fd >= 0 && fd == sync_file && request == SYNC_IOC_MERGE) {
      sync_merges++;
      struct sync_merge_data *merge = arg;
      int merged = open("/dev/null", O_RDONLY | O_CLOEXEC);
      CHECK(merged >= 0);
      merge->fence = merged;
      return 0;
   }

   /* Everything else belongs to the drm-shim preload. */
   static int (*next)(int, unsigned long, ...);
   if (!next)
      next = dlsym(RTLD_NEXT, "ioctl");
   CHECK(next);
   return next(fd, request, arg);
}

/* With polls_pending, a zero-timeout poll sees every batch still running,
 * so batches retire only through the blocking wait in agx_sync_all().
 * Otherwise the shim reports them done and agx_batch_submit() retires them
 * through agx_cleanup_batches(). */
int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first_signaled)
{
   wait_calls++;
   if (wait_eintr_remaining > 0) {
      wait_eintr_remaining--;
      errno = EINTR;
      return -EINTR;
   }
   if (wait_errno_etime) {
      errno = ETIME;
      return -1;
   }
   if (polls_pending && !timeout)
      return -ETIME;
   static int (*next)(int, uint32_t *, unsigned, int64_t, unsigned, uint32_t *);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjWait");
   CHECK(next);
   return next(fd, handles, count, timeout, flags, first_signaled);
}

static int
submit_ok(struct agx_device *dev, struct drm_asahi_submit *submit,
          struct agx_submit_virt *virt)
{
   return 0;
}

static void
on_reset(void *data, enum pipe_reset_status status)
{
   resets++;
   last_reset = status;
}

/* Submit compute batches, then retire them as a wait for results would. */
static void
run(struct pipe_context *pctx, unsigned count)
{
   struct agx_context *ctx = agx_context(pctx);
   for (unsigned i = 0; i < count; i++) {
      struct agx_batch *batch = agx_get_batch(ctx);
      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);
      CHECK(agx_batch_is_submitted(batch) == polls_pending);
      check_closed();
   }
   agx_sync_all(ctx, "async fence test");
   check_closed();
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
}

struct scenario {
   const char *name;
   bool async, callback, polls_pending;
   enum export_mode export_mode;
   int status, info_errno;
   unsigned batches;
   /* expected */
   unsigned exports, infos, resets;
   bool fault;
};

static const struct scenario scenarios[] = {
   /* Synchronous queues report failures from the submit ioctl itself. */
   {"sync queue", false, true, true, EXPORT_OK, -EIO, 0, 1, 0, 0, 0, false},
   {"signalled", true, true, true, EXPORT_OK, 1, 0, 2, 2, 2, 0, false},
   {"still active", true, true, true, EXPORT_OK, 0, 0, 1, 1, 1, 0, false},
   {"export fails", true, true, true, EXPORT_FAILS, -EIO, 0, 1, 1, 0, 0, false},
   {"export without fd", true, true, true, EXPORT_NO_FD, -EIO, 0, 1, 1, 0, 0,
    false},
   {"info fails", true, true, true, EXPORT_OK, -EIO, EINVAL, 1, 1, 1, 0, false},
   /* Both batches retire after the first failed: only it calls the reset
    * callback. */
   {"failed, blocking wait", true, true, true, EXPORT_OK, -EIO, 0, 2, 2, 2, 1,
    true},
   /* Retired by the poll in agx_batch_submit(). */
   {"failed, poll", true, true, false, EXPORT_OK, -EIO, 0, 1, 1, 1, 1, true},
   {"failed, no callback", true, false, true, EXPORT_OK, -ENODEV, 0, 1, 1, 1, 0,
    true},
};

/* An async batch that fails after submit returns must be retired on the next
 * Gallium flush or fence snapshot so the fault is reported promptly and no
 * stale success fence is exported. */
static void
check_flush_retirement(struct pipe_screen *screen)
{
   for (unsigned mode = 0; mode < 4; mode++) {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      ctx->async_submit = true;
      struct pipe_device_reset_callback cb = {.reset = on_reset};
      pctx->set_device_reset_callback(pctx, &cb);

      /* Keep the batch pending during submit, as on real async hardware. */
      polls_pending = true;
      export_mode = EXPORT_OK;
      info_status = (mode == 3) ? 1 : -EIO;
      info_errno = 0;
      exports = infos = resets = 0;
      last_reset = PIPE_NO_RESET;

      struct agx_batch *batch = agx_get_batch(ctx);
      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);
      CHECK(agx_batch_is_submitted(batch));

      /* The GPU has now completed the batch. */
      polls_pending = false;

      if (mode == 0) {
         /* Plain flush without fence retires the failed batch. */
         pctx->flush(pctx, NULL, 0);
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
         CHECK(p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) ==
               PIPE_GUILTY_CONTEXT_RESET);
      } else if (mode == 1) {
         /* Fence flush retires the failed batch and refuses fence export. */
         struct pipe_fence_handle *fence = NULL;
         pctx->flush(pctx, &fence, 0);
         CHECK(!fence);
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
         CHECK(p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) ==
               PIPE_GUILTY_CONTEXT_RESET);
      } else if (mode == 2) {
         /* Direct fence creation also retires the failed batch first. */
         struct pipe_fence_handle *fence = agx_fence_create(ctx);
         CHECK(!fence);
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
         CHECK(p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) ==
               PIPE_GUILTY_CONTEXT_RESET);
      } else {
         /* A completed healthy async batch still exports a signalled fence. */
         struct pipe_fence_handle *fence = NULL;
         pctx->flush(pctx, &fence, 0);
         CHECK(fence && p_atomic_read(&fence->signaled));
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 0 && !p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);
         screen->fence_reference(screen, &fence, NULL);
      }

      check_closed();
      export_mode = EXPORT_FAILS;
      pctx->destroy(pctx);
   }
}

static void
check_fence_null_args(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *agx_scr = agx_screen(screen);

   uint32_t handle = 123;
   CHECK(agx_acquire_submit_syncobj(NULL, &handle) < 0);
   CHECK(agx_acquire_submit_syncobj(agx_scr, NULL) < 0);
   agx_recycle_submit_syncobj(NULL, 1);

   struct pipe_fence_handle *f = NULL;
   agx_fence_reference(NULL, &f, NULL);
   CHECK(f == NULL);
   struct pipe_fence_handle *owner = agx_fence_create(ctx);
   CHECK(owner);
   agx_fence_reference(NULL, &f, owner);
   CHECK(f == NULL);
   CHECK(owner->reference.count == 1);
   agx_fence_reference(screen, &owner, NULL);
   CHECK(owner == NULL);
   agx_fence_reference(screen, NULL, NULL);
   CHECK(!agx_fence_finish(NULL, pctx, NULL, 0));
   CHECK(!agx_fence_finish(screen, pctx, NULL, 0));
   CHECK(agx_fence_get_fd(NULL, NULL) == -1);
   CHECK(agx_fence_get_fd(screen, NULL) == -1);
   CHECK(agx_fence_from_fd(NULL, -1, PIPE_FD_TYPE_NATIVE_SYNC) == NULL);
   CHECK(agx_fence_create(NULL) == NULL);
   agx_fence_populate(ctx, NULL);

   f = (struct pipe_fence_handle *)(uintptr_t)0x1;
   agx_create_fence_fd(NULL, &f, -1, PIPE_FD_TYPE_NATIVE_SYNC);
   CHECK(f == NULL);
   agx_create_fence_fd(pctx, NULL, -1, PIPE_FD_TYPE_NATIVE_SYNC);

   agx_fence_server_sync(NULL, NULL, 0);
   agx_fence_server_sync(pctx, NULL, 0);

   pctx->destroy(pctx);
}

static void
check_fence_recycle_zero(struct pipe_screen *screen)
{
   struct agx_screen *agx_scr = agx_screen(screen);
   const unsigned before_returned = agx_scr->submit_syncobjs.returned;
   const unsigned before_ready = agx_scr->submit_syncobjs.ready;

   agx_recycle_submit_syncobj(agx_scr, 0);
   CHECK(agx_scr->submit_syncobjs.returned == before_returned);
   CHECK(agx_scr->submit_syncobjs.ready == before_ready);

   /* Dropping a fence marked owns_private_handle with syncobj == 0 must not
    * poison the submit_syncobjs pool with handle 0 either. */
   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   CHECK(f);
   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);
   f->owns_private_handle = true;
   f->syncobj = 0;
   agx_fence_reference(screen, &f, NULL);
   CHECK(f == NULL);
   CHECK(agx_scr->submit_syncobjs.returned == before_returned);

   uint32_t h = 0;
   CHECK(agx_acquire_submit_syncobj(agx_scr, &h) == 0);
   CHECK(h != 0);
   agx_recycle_submit_syncobj(agx_scr, h);
}

static void
check_fence_finish_eintr(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_errno_etime = false;
   wait_eintr_remaining = 0;

   struct pipe_fence_handle *f = agx_fence_create(ctx);
   CHECK(f && f->syncobj != 0);
   p_atomic_set(&f->signaled, false);

   wait_calls = 0;
   wait_eintr_remaining = 2;
   CHECK(agx_fence_finish(screen, pctx, f, OS_TIMEOUT_INFINITE));
   CHECK(wait_calls == 3);
   CHECK(p_atomic_read(&f->signaled));

   agx_fence_reference(screen, &f, NULL);
   pctx->destroy(pctx);
}

static void
check_fence_wait_errno_etime(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_eintr_remaining = 0;
   sync_merges = 0;

   /* Pending deferred server-wait fence while drmSyncobjWait returns -1 with
    * errno == ETIME (standard libdrm/ioctl error convention) must take the
    * sync_merge path rather than failing export. */
   ctx->in_sync_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(ctx->in_sync_fd >= 0);

   wait_errno_etime = true;
   struct pipe_fence_handle *f = agx_fence_create(ctx);
   CHECK(f != NULL);
   CHECK(f->syncobj != 0);
   CHECK(sync_merges == 1);
   check_closed();

   /* agx_fence_finish() must also treat -1 / errno=ETIME as a quiet timeout. */
   p_atomic_set(&f->signaled, false);
   CHECK(!agx_fence_finish(screen, pctx, f, 0));
   CHECK(!p_atomic_read(&f->signaled));

   wait_errno_etime = false;
   agx_fence_reference(screen, &f, NULL);
   close(ctx->in_sync_fd);
   ctx->in_sync_fd = -1;
   pctx->destroy(pctx);
}

static void
check_fence_from_fd_invalid(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   CHECK(agx_fence_from_fd(ctx, -1, PIPE_FD_TYPE_NATIVE_SYNC) == NULL);
   CHECK(agx_fence_from_fd(ctx, -1, PIPE_FD_TYPE_SYNCOBJ) == NULL);

   int dummy = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(dummy >= 0);
   CHECK(agx_fence_from_fd(ctx, dummy, (enum pipe_fd_type)99) == NULL);
   close(dummy);

   pctx->destroy(pctx);
}

static void
check_fence_server_sync_value(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = on_reset};
   pctx->set_device_reset_callback(pctx, &cb);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_errno_etime = false;
   wait_eintr_remaining = 0;
   resets = 0;
   last_reset = PIPE_NO_RESET;

   struct pipe_fence_handle *f = agx_fence_create(ctx);
   CHECK(f != NULL);

   agx_fence_server_sync(pctx, f, 1);
   CHECK(p_atomic_read(&ctx->any_faults));
   CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);

   agx_fence_reference(screen, &f, NULL);
   pctx->destroy(pctx);
}

static void
check_fence_server_sync_export_reset(struct pipe_screen *screen)
{
   for (unsigned mode = 0; mode < 2; mode++) {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      struct pipe_device_reset_callback cb = {.reset = on_reset};
      pctx->set_device_reset_callback(pctx, &cb);

      export_mode = EXPORT_OK;
      polls_pending = false;
      wait_errno_etime = false;
      wait_eintr_remaining = 0;

      struct pipe_fence_handle *f = agx_fence_create(ctx);
      CHECK(f != NULL);

      resets = 0;
      last_reset = PIPE_NO_RESET;
      export_mode = mode == 0 ? EXPORT_FAILS : EXPORT_FAILS_WITH_FD;
      agx_fence_server_sync(pctx, f, 0);

      CHECK(p_atomic_read(&ctx->any_faults));
      CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
      check_closed();

      agx_fence_reference(screen, &f, NULL);
      export_mode = EXPORT_FAILS;
      pctx->destroy(pctx);
   }
}

static void
check_fence_populate_null_ctx(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   struct pipe_fence_handle *f = agx_fence_create_unflushed(pctx, NULL);
   CHECK(f != NULL);
   CHECK(!util_queue_fence_is_signalled(&f->ready));

   agx_fence_populate(NULL, f);
   CHECK(util_queue_fence_is_signalled(&f->ready));
   CHECK(f->faulted);
   CHECK(agx_fence_finish(screen, pctx, f, 0));
   CHECK(agx_fence_get_fd(screen, f) == -1);

   agx_fence_reference(screen, &f, NULL);
   pctx->destroy(pctx);
}

int
main(int argc, char **argv)
{
   const char *submode = argc > 1 ? argv[1] : NULL;
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = submit_ok;

   if (submode) {
      if (!strcmp(submode, "fence-null-args"))
         check_fence_null_args(screen);
      else if (!strcmp(submode, "fence-recycle-zero"))
         check_fence_recycle_zero(screen);
      else if (!strcmp(submode, "fence-finish-eintr"))
         check_fence_finish_eintr(screen);
      else if (!strcmp(submode, "fence-wait-errno-etime"))
         check_fence_wait_errno_etime(screen);
      else if (!strcmp(submode, "fence-from-fd-invalid"))
         check_fence_from_fd_invalid(screen);
      else if (!strcmp(submode, "fence-server-sync-value"))
         check_fence_server_sync_value(screen);
      else if (!strcmp(submode, "fence-server-sync-export-reset"))
         check_fence_server_sync_export_reset(screen);
      else if (!strcmp(submode, "fence-populate-null-ctx"))
         check_fence_populate_null_ctx(screen);
      else {
         fprintf(stderr, "unknown submode: %s\n", submode);
         screen->destroy(screen);
         driDestroyOptionInfo(&info);
         close(fd);
         return 2;
      }
      screen->destroy(screen);
      driDestroyOptionInfo(&info);
      close(fd);
      fprintf(stderr, "async fence (%s): ok\n", submode);
      return 0;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(scenarios); i++) {
      const struct scenario *s = &scenarios[i];
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      /* The context creates its queue at the first submission, which gets
       * async submission when the kernel offers it. */
      if (s->async)
         dev->params.features |= DRM_ASAHI_FEATURE_ASYNC_SUBMIT;
      else
         dev->params.features &= ~DRM_ASAHI_FEATURE_ASYNC_SUBMIT;
      if (s->callback) {
         struct pipe_device_reset_callback cb = {.reset = on_reset};
         pctx->set_device_reset_callback(pctx, &cb);
      }

      polls_pending = s->polls_pending;
      export_mode = s->export_mode;
      info_status = s->status;
      info_errno = s->info_errno;
      exports = infos = resets = 0;
      last_reset = PIPE_NO_RESET;
      run(pctx, s->batches);
      CHECK(ctx->async_submit == s->async);

      fprintf(stderr, "%s: exports %u infos %u resets %u fault %d\n", s->name,
              exports, infos, resets, ctx->any_faults);
      CHECK(exports == s->exports);
      CHECK(infos == s->infos);
      CHECK(resets == s->resets);
      CHECK(ctx->any_faults == s->fault);
      if (s->resets)
         CHECK(last_reset == PIPE_GUILTY_CONTEXT_RESET);
      CHECK(pctx->get_device_reset_status(pctx) ==
            (s->fault ? PIPE_GUILTY_CONTEXT_RESET : PIPE_NO_RESET));

      /* Context teardown retires nothing more through the export. */
      export_mode = EXPORT_FAILS;
      polls_pending = false;
      pctx->destroy(pctx);
   }

   check_flush_retirement(screen);
   check_fence_null_args(screen);
   check_fence_recycle_zero(screen);
   check_fence_finish_eintr(screen);
   check_fence_wait_errno_etime(screen);
   check_fence_from_fd_invalid(screen);
   check_fence_server_sync_value(screen);
   check_fence_server_sync_export_reset(screen);
   check_fence_populate_null_ctx(screen);

   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   fprintf(stderr, "async fence: ok\n");
   return 0;
}
