/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
         abort();                                                            \
      }                                                                      \
   } while (0)

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <xf86drm.h>

#include "drm-uapi/nouveau_drm.h"
#include "nvif/cl0080.h"
#include "nvif/ioctl.h"
#include "util/anon_file.h"
#include "nouveau_context.h"
#include "nouveau_fence.h"
#include "nouveau_screen.h"
#include "nouveau_winsys.h"
#include "nvc0/nvc0_context.h"

/*
 * Interpose libdrm entrypoints used by src/gallium/winsys/nouveau/drm/nouveau.c
 * to simulate a healthy nouveau PCI device followed by surprise hot-unplug
 * (-ENODEV) or transient allocation failure (-ENOMEM).
 */
static int g_mock_err = 0;
static int g_mock_pushbuf_err = 0;
static int g_mock_cpu_prep_err = 0;
static uint32_t g_next_handle = 1;
static uint64_t g_next_map_offset = 0;
static int g_drm_fd = -1;

drmVersionPtr
drmGetVersion(int fd)
{
   if (fd != g_drm_fd)
      return NULL;
   drmVersionPtr v = calloc(1, sizeof(*v));
   CHECK(v);
   v->version_major = 1;
   v->version_minor = 3;
   v->version_patchlevel = 1;
   return v;
}

void
drmFreeVersion(drmVersionPtr v)
{
   free(v);
}

int
drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device)
{
   (void)flags;
   if (fd != g_drm_fd)
      return -EBADF;
   drmDevicePtr dev = calloc(1, sizeof(*dev) + sizeof(drmPciBusInfo) + sizeof(drmPciDeviceInfo));
   CHECK(dev);
   dev->bustype = DRM_BUS_PCI;
   dev->businfo.pci = (drmPciBusInfo *)(dev + 1);
   dev->deviceinfo.pci = (drmPciDeviceInfo *)(dev->businfo.pci + 1);
   dev->businfo.pci->domain = 1;
   dev->businfo.pci->bus = 3;
   dev->deviceinfo.pci->vendor_id = 0x10de;
   dev->deviceinfo.pci->device_id = 0x1b80;
   *device = dev;
   return 0;
}

void
drmFreeDevice(drmDevicePtr *device)
{
   if (device && *device) {
      free(*device);
      *device = NULL;
   }
}

int
drmCommandWriteRead(int fd, unsigned long drmCommandIndex,
                    void *data, unsigned long size)
{
   if (fd != g_drm_fd)
      return -EBADF;

   if (g_mock_err)
      return g_mock_err;

   switch (drmCommandIndex) {
   case DRM_NOUVEAU_NVIF: {
      struct {
         struct nvif_ioctl_v0 ioctl;
         struct nvif_ioctl_mthd_v0 mthd;
         struct nv_device_info_v0 info;
      } *args = data;
      if (size >= sizeof(*args) && args->ioctl.type == NVIF_IOCTL_V0_MTHD) {
         args->info.chipset = 0x134; /* GP104 */
         args->info.platform = NV_DEVICE_INFO_V0_PCIE;
      }
      return 0;
   }
   case DRM_NOUVEAU_GETPARAM: {
      struct drm_nouveau_getparam *r = data;
      if (r->param == NOUVEAU_GETPARAM_FB_SIZE)
         r->value = 8ULL << 30;
      else if (r->param == NOUVEAU_GETPARAM_AGP_SIZE)
         r->value = 4ULL << 30;
      return 0;
   }
   case DRM_NOUVEAU_GEM_NEW: {
      struct drm_nouveau_gem_new *req = data;
      req->info.handle = g_next_handle++;
      req->info.offset = g_next_map_offset;
      req->info.map_handle = g_next_map_offset;
      g_next_map_offset += (req->info.size + 0xfffULL) & ~0xfffULL;
      return 0;
   }
   case DRM_NOUVEAU_GEM_PUSHBUF: {
      struct drm_nouveau_gem_pushbuf *req = data;
      if (g_mock_pushbuf_err)
         return g_mock_pushbuf_err;
      req->vram_available = 8ULL << 30;
      req->gart_available = 4ULL << 30;
      return 0;
   }
   default:
      return 0;
   }
}

int
drmCommandWrite(int fd, unsigned long drmCommandIndex,
                void *data, unsigned long size)
{
   (void)data;
   (void)size;
   if (fd != g_drm_fd)
      return -EBADF;

   if (g_mock_err)
      return g_mock_err;

   if (drmCommandIndex == DRM_NOUVEAU_GEM_CPU_PREP && g_mock_cpu_prep_err)
      return g_mock_cpu_prep_err;

   return 0;
}

int
drmCloseBufferHandle(int fd, uint32_t handle)
{
   (void)fd;
   (void)handle;
   return 0;
}

/* Minimal fake fence emit/update callbacks matching nvc0/nv50 behavior. */
static uint32_t g_emitted_seq = 0;
static uint32_t g_acked_seq = 0;

static void
mock_fence_emit(struct pipe_context *pipe, uint32_t *sequence,
                struct nouveau_bo *wait)
{
   struct nouveau_context *nv = nouveau_context(pipe);
   (void)wait;
   *sequence = ++nv->screen->fence.sequence;
   g_emitted_seq = *sequence;
}

static uint32_t
mock_fence_update(struct pipe_screen *pscreen)
{
   (void)pscreen;
   return g_acked_seq;
}

static bool
mock_kick_notify(struct nouveau_context *context)
{
   if (!_nouveau_fence_next(context))
      return false;
   _nouveau_fence_update(context->screen, true);
   return true;
}

struct reset_state {
   int calls;
   enum pipe_reset_status status;
   struct nouveau_screen *screen;
};

static void
on_device_reset(void *data, enum pipe_reset_status status)
{
   struct reset_state *rs = data;
   /* Must never be invoked with screen->fence.lock held (would deadlock). */
   alarm(2);
   simple_mtx_lock(&rs->screen->fence.lock);
   simple_mtx_unlock(&rs->screen->fence.lock);
   alarm(0);

   rs->calls++;
   rs->status = status;
}

struct test_fixture {
   struct nouveau_drm *drm;
   struct nouveau_device *dev;
   struct nouveau_fifo fifo;
   struct nouveau_object chan;
   struct nouveau_screen screen;
   struct nouveau_context ctx;
   struct reset_state reset;
};

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   g_mock_err = 0;
   g_mock_pushbuf_err = 0;
   g_mock_cpu_prep_err = 0;
   g_next_handle = 1;
   g_next_map_offset = 0;
   g_emitted_seq = 0;
   g_acked_seq = 0;

   g_drm_fd = os_create_anonymous_file(4 * 1024 * 1024, "nouveau-unplug-test");
   CHECK(g_drm_fd >= 0);

   CHECK(nouveau_drm_new(g_drm_fd, &f->drm) == 0);
   CHECK(nouveau_device_new(&f->drm->client, &f->dev) == 0);

   f->fifo.pushbuf = NOUVEAU_GEM_DOMAIN_GART;
   f->chan.parent = &f->dev->object;
   f->chan.oclass = NOUVEAU_FIFO_CHANNEL_CLASS;
   f->chan.handle = 1;
   f->chan.data = &f->fifo;

   f->screen.drm = f->drm;
   f->screen.device = f->dev;
   f->screen.channel = &f->chan;
   nouveau_fence_list_init(&f->screen.fence);
   f->screen.fence.emit = mock_fence_emit;
   f->screen.fence.update = mock_fence_update;

   CHECK(nouveau_context_init(&f->ctx, &f->screen) == 0);
   f->screen.client = f->ctx.client;
   f->ctx.kick_notify = mock_kick_notify;
   CHECK(nouveau_fence_new(&f->ctx, &f->ctx.fence));
   CHECK(PUSH_SPACE_EX(f->ctx.pushbuf, 64, 0, 0));

   f->reset.screen = &f->screen;
   struct pipe_device_reset_callback cb = {
      .reset = on_device_reset,
      .data = &f->reset,
   };
   f->ctx.pipe.set_device_reset_callback(&f->ctx.pipe, &cb);
   CHECK(f->ctx.pipe.get_device_reset_status(&f->ctx.pipe) == PIPE_NO_RESET);
}

static void
fixture_fini(struct test_fixture *f)
{
   f->ctx.pipe.set_device_reset_callback(&f->ctx.pipe, NULL);
   nouveau_fence_cleanup(&f->ctx);
   nouveau_pushbuf_destroy(&f->ctx.pushbuf);
   nouveau_client_del(&f->ctx.client);
   nouveau_fence_list_destroy(&f->screen.fence);
   nouveau_device_del(&f->dev);
   nouveau_drm_del(&f->drm);
   close(g_drm_fd);
   g_drm_fd = -1;
}

/*
 * Test 1: Reproduce the exact st_finish -> nvc0_flush -> nouveau_fence_wait
 * crash after hot-unplug (-ENODEV), plus repeated _nouveau_fence_next with
 * nv->fence == NULL (including transient -ENOMEM).
 */
static void
test_unplug_flush_and_wait(void)
{
   struct test_fixture f;
   fixture_init(&f);

   /* Hold a fence ref like nvc0_flush() does for st_finish(). */
   struct nouveau_fence *fence = NULL;
   nouveau_fence_ref(f.ctx.fence, &fence, &f.screen);

   /* Put a dword in the pushbuf so pushbuf_submit exercises kick_notify. */
   PUSH_DATA(f.ctx.pushbuf, 0xdeadbeef);

   /* Hot-unplug GPU: all ioctls now return -ENODEV. */
   g_mock_err = -ENODEV;

   /* Flush triggers _nouveau_fence_next -> nouveau_bo_new(-ENODEV) -> nv->fence = NULL. */
   PUSH_KICK(f.ctx.pushbuf);

   CHECK(f.dev->device_lost);
   CHECK(f.reset.calls == 1);
   CHECK(f.reset.status == PIPE_UNKNOWN_CONTEXT_RESET);
   CHECK(f.ctx.pipe.get_device_reset_status(&f.ctx.pipe) == PIPE_UNKNOWN_CONTEXT_RESET);

   /* Subsequent fence wait (st_finish -> nouveau_screen_fence_finish) must not crash. */
   CHECK(!nouveau_fence_wait(fence, NULL));

   /* Repeated _nouveau_fence_next with nv->fence == NULL must not dereference NULL. */
   simple_mtx_lock(&f.screen.fence.lock);
   CHECK(f.ctx.fence == NULL);
   CHECK(!_nouveau_fence_next(&f.ctx));
   simple_mtx_unlock(&f.screen.fence.lock);

   nouveau_fence_ref(NULL, &fence, &f.screen);
   fixture_fini(&f);

   /* Also verify transient -ENOMEM leaving nv->fence == NULL does not crash. */
   fixture_init(&f);
   nouveau_fence_ref(f.ctx.fence, &fence, &f.screen);
   g_mock_err = -ENOMEM;
   simple_mtx_lock(&f.screen.fence.lock);
   CHECK(!_nouveau_fence_next(&f.ctx));
   CHECK(f.ctx.fence == NULL);
   CHECK(!f.dev->device_lost);
   CHECK(!_nouveau_fence_next(&f.ctx));
   simple_mtx_unlock(&f.screen.fence.lock);
   nouveau_fence_ref(NULL, &fence, &f.screen);
   fixture_fini(&f);
}

/*
 * Test 2: Context teardown (nvc0_destroy -> nouveau_fence_cleanup) when the
 * GPU was unplugged before any prior ioctl observed -ENODEV (e.g., secondary
 * GPU EGLContext teardown in Mutter on hot-unplug).
 */
static void
test_unplug_during_cleanup(void)
{
   struct test_fixture f;
   fixture_init(&f);

   g_mock_err = -ENODEV;
   CHECK(!f.dev->device_lost);

   /* Previously crashed in nouveau_fence_cleanup -> _nouveau_fence_wait ->
    * nouveau_fence_kick -> _nouveau_fence_next(nv->fence == NULL).
    */
   nouveau_fence_cleanup(&f.ctx);
   CHECK(f.ctx.fence == NULL);
   CHECK(f.dev->device_lost);

   fixture_fini(&f);
}

/*
 * Test 3: pushbuf_flush preserves pushbuf_submit error when krec->nr_buffer > 0,
 * and nouveau_pushbuf_space rewinds push->cur on nouveau_bo_map failure so
 * callers cannot overflow push->end.
 */
static void
test_pushbuf_error_and_space_rewind(void)
{
   struct test_fixture f;
   fixture_init(&f);

   struct nouveau_bo *bo = NULL;
   CHECK(nouveau_bo_new(f.dev, NOUVEAU_BO_GART | NOUVEAU_BO_MAP, 0, 4096, NULL, &bo) == 0);
   CHECK(PUSH_REF1(f.ctx.pushbuf, bo, NOUVEAU_BO_GART | NOUVEAU_BO_RD) == 0);
   PUSH_DATA(f.ctx.pushbuf, 0x12345678);

   g_mock_err = -ENODEV;

   simple_mtx_lock(&f.screen.fence.lock);
   int ret = nouveau_pushbuf_kick(f.ctx.pushbuf);
   simple_mtx_unlock(&f.screen.fence.lock);
   CHECK(ret == -ENODEV);
   CHECK(f.dev->device_lost);
   CHECK(f.dev->vram_limit > 0);
   CHECK(f.dev->gart_limit > 0);

   /* Force pushbuf buffer switch by advancing cur to end - 4 (also advance bgn
    * via nouveau_pushbuf_data to verify rewind resets back to buffer start).
    */
   f.ctx.pushbuf->cur = f.ctx.pushbuf->end - 4;
   nouveau_pushbuf_data(f.ctx.pushbuf, NULL, 0, 0);
   CHECK(!PUSH_SPACE_EX(f.ctx.pushbuf, 32, 0, 0));
   /* Rewound into the mapped buffer so unchecked PUSH_DATA cannot overflow. */
   CHECK(PUSH_AVAIL(f.ctx.pushbuf) >= 32);
   PUSH_DATA(f.ctx.pushbuf, 0xabcdef01);
   nouveau_pushbuf_data(f.ctx.pushbuf, NULL, 0, 0);
   CHECK(f.reset.calls == 1);

   nouveau_bo_ref(NULL, &bo);
   fixture_fini(&f);
}

/*
 * Test 4: nouveau_fence_next_if_current handles NULL fence and unplugged device.
 */
static void
test_fence_next_if_current(void)
{
   struct test_fixture f;
   fixture_init(&f);

   CHECK(!nouveau_fence_next_if_current(&f.ctx, NULL));

   struct nouveau_fence *fence = NULL;
   nouveau_fence_ref(f.ctx.fence, &fence, &f.screen);
   g_mock_err = -ENODEV;

   CHECK(!nouveau_fence_next_if_current(&f.ctx, fence));
   CHECK(f.dev->device_lost);
   CHECK(f.reset.calls == 1);
   CHECK(f.ctx.pipe.get_device_reset_status(&f.ctx.pipe) == PIPE_UNKNOWN_CONTEXT_RESET);

   nouveau_fence_ref(NULL, &fence, &f.screen);
   fixture_fini(&f);
}

/*
 * Test 5: An already-signaled fence must still report completion for both
 * zero-timeout poll (nouveau_fence_signalled) and positive-timeout wait
 * (nouveau_fence_wait) after a later device-loss event.
 */
static void
test_signaled_fence_after_device_loss(void)
{
   struct test_fixture f;
   fixture_init(&f);

   struct nouveau_fence *done_fence = NULL;
   nouveau_fence_ref(f.ctx.fence, &done_fence, &f.screen);
   PUSH_DATA(f.ctx.pushbuf, 0x11223344);
   PUSH_KICK(f.ctx.pushbuf);

   /* Complete done_fence before unplug and observe signaled state. */
   g_acked_seq = g_emitted_seq;
   CHECK(nouveau_fence_signalled(done_fence));
   CHECK(nouveau_fence_wait(done_fence, NULL));

   /* Emit a second fence that completes in hardware before unplug, without
    * being polled beforehand.
    */
   struct nouveau_fence *unpolled_done = NULL;
   nouveau_fence_ref(f.ctx.fence, &unpolled_done, &f.screen);
   CHECK(PUSH_SPACE_EX(f.ctx.pushbuf, 4, 0, 0));
   PUSH_DATA(f.ctx.pushbuf, 0x22334455);
   PUSH_KICK(f.ctx.pushbuf);
   g_acked_seq = g_emitted_seq;

   /* Now trigger device loss on an unrelated allocation. */
   g_mock_err = -ENODEV;
   struct nouveau_bo *bo = NULL;
   CHECK(nouveau_bo_new(f.dev, NOUVEAU_BO_GART, 0, 4096, NULL, &bo) == -ENODEV);
   CHECK(f.dev->device_lost);

   /* Both poll and wait must return true on already-completed fences. */
   CHECK(nouveau_fence_signalled(done_fence));
   CHECK(nouveau_fence_wait(done_fence, NULL));
   CHECK(nouveau_fence_wait(unpolled_done, NULL));
   CHECK(nouveau_fence_signalled(unpolled_done));

   nouveau_fence_ref(NULL, &unpolled_done, &f.screen);
   nouveau_fence_ref(NULL, &done_fence, &f.screen);
   fixture_fini(&f);
}

/*
 * Test 6: On a live device where pushbuf_flush succeeded asynchronously and
 * mapping the next BO fails (-EINTR), do not rewind the previously submitted
 * BO unless nouveau_bo_wait confirms it is idle.
 */
static void
test_live_device_map_failure_does_not_rewind_busy_bo(void)
{
   struct test_fixture f;
   fixture_init(&f);

   PUSH_DATA(f.ctx.pushbuf, 0x55667788);
   uint32_t *busy_cur = f.ctx.pushbuf->end - 4;
   f.ctx.pushbuf->cur = busy_cur;

   /* Simulate successful async submit followed by CPU_PREP failure (-EINTR) on
    * both the next BO and the idle wait on the just-submitted BO.
    */
   g_mock_cpu_prep_err = -EINTR;
   CHECK(!PUSH_SPACE_EX(f.ctx.pushbuf, 32, 0, 0));
   CHECK(!f.dev->device_lost);
   /* Must not rewind nvpb->bo while it could still be in flight on the GPU. */
   CHECK(f.ctx.pushbuf->cur == busy_cur);

   /* Once CPU_PREP succeeds again, normal space reservation recovers cleanly. */
   g_mock_cpu_prep_err = 0;
   CHECK(PUSH_SPACE_EX(f.ctx.pushbuf, 32, 0, 0));
   CHECK(PUSH_AVAIL(f.ctx.pushbuf) >= 32);

   g_acked_seq = g_emitted_seq;
   fixture_fini(&f);
}

/*
 * Test 7: On a live device where an earlier batch in nvpb->bo was already
 * accepted asynchronously and a later batch in the same BO fails submit
 * (-ENOMEM) alongside a CPU_PREP failure (-EINTR), do not rewind nvpb->bo
 * without confirmed idle.
 */
static void
test_live_device_failed_submit_does_not_rewind_busy_bo(void)
{
   struct test_fixture f;
   fixture_init(&f);

   /* First batch in nvpb->bo succeeds asynchronously, leaving an earlier byte
    * range of nvpb->bo in flight on the GPU.
    */
   PUSH_DATA(f.ctx.pushbuf, 0x11112222);
   PUSH_KICK(f.ctx.pushbuf);

   /* Second batch later in the same BO: request more space than remains so
    * nouveau_pushbuf_space() flushes and attempts to switch to the next BO.
    */
   CHECK(PUSH_SPACE_EX(f.ctx.pushbuf, 4, 0, 0));
   PUSH_DATA(f.ctx.pushbuf, 0x33334444);
   uint32_t *busy_cur = f.ctx.pushbuf->cur;
   uint32_t need = PUSH_AVAIL(f.ctx.pushbuf) + 1;

   /* Latest submit fails with transient -ENOMEM (device still live) and
    * CPU_PREP fails with -EINTR on both the next BO and nvpb->bo.
    */
   g_mock_pushbuf_err = -ENOMEM;
   g_mock_cpu_prep_err = -EINTR;
   CHECK(!PUSH_SPACE_EX(f.ctx.pushbuf, need, 0, 0));
   CHECK(!f.dev->device_lost);
   /* Must NOT rewind nvpb->bo to byte 0 while the first batch may be in flight. */
   CHECK(f.ctx.pushbuf->cur == busy_cur);

   /* Once transient errors clear, space reservation recovers cleanly. */
   g_mock_pushbuf_err = 0;
   g_mock_cpu_prep_err = 0;
   CHECK(PUSH_SPACE_EX(f.ctx.pushbuf, 32, 0, 0));
   CHECK(PUSH_AVAIL(f.ctx.pushbuf) >= 32);

   g_acked_seq = g_emitted_seq;
   fixture_fini(&f);
}

struct nvc0_test_fixture {
   struct nouveau_drm *drm;
   struct nouveau_device *dev;
   struct nouveau_fifo fifo;
   struct nouveau_object chan;
   struct nouveau_object compute_obj;
   struct nvc0_screen screen;
   struct nvc0_context ctx;
   struct nvc0_program cp;
   struct nouveau_bo *uniform_bo;
   struct nouveau_bo *text_bo;
   struct nouveau_bo *scratch_bo;
};

static void
nvc0_fixture_init(struct nvc0_test_fixture *f, uint32_t compute_oclass)
{
   memset(f, 0, sizeof(*f));
   g_mock_err = 0;
   g_mock_pushbuf_err = 0;
   g_mock_cpu_prep_err = 0;
   g_next_handle = 1;
   g_next_map_offset = 0;
   g_emitted_seq = 0;
   g_acked_seq = 0;

   g_drm_fd = os_create_anonymous_file(8 * 1024 * 1024, "nouveau-nvc0-test");
   CHECK(g_drm_fd >= 0);

   CHECK(nouveau_drm_new(g_drm_fd, &f->drm) == 0);
   CHECK(nouveau_device_new(&f->drm->client, &f->dev) == 0);

   f->fifo.pushbuf = NOUVEAU_GEM_DOMAIN_GART;
   f->chan.parent = &f->dev->object;
   f->chan.oclass = NOUVEAU_FIFO_CHANNEL_CLASS;
   f->chan.handle = 1;
   f->chan.data = &f->fifo;

   f->compute_obj.oclass = compute_oclass;

   f->screen.base.drm = f->drm;
   f->screen.base.device = f->dev;
   f->screen.base.channel = &f->chan;
   nouveau_fence_list_init(&f->screen.base.fence);
   f->screen.base.fence.emit = mock_fence_emit;
   f->screen.base.fence.update = mock_fence_update;
   simple_mtx_init(&f->screen.state_lock, mtx_plain);
   f->screen.compute = &f->compute_obj;
   f->screen.cur_ctx = &f->ctx;

   CHECK(nouveau_context_init(&f->ctx.base, &f->screen.base) == 0);
   f->screen.base.client = f->ctx.base.client;
   f->ctx.base.kick_notify = mock_kick_notify;
   CHECK(nouveau_fence_new(&f->ctx.base, &f->ctx.base.fence));
   CHECK(PUSH_SPACE_EX(f->ctx.base.pushbuf, 64, 0, 0));

   f->ctx.screen = &f->screen;
   f->ctx.compprog = &f->cp;
   list_inithead(&f->ctx.tex_head);
   list_inithead(&f->ctx.img_head);
   CHECK(nouveau_bufctx_new(f->ctx.base.client, NVC0_BIND_CP_COUNT, &f->ctx.bufctx_cp) == 0);

   CHECK(nouveau_bo_new(f->dev, NOUVEAU_BO_GART | NOUVEAU_BO_MAP, 0, 1 << 20, NULL, &f->uniform_bo) == 0);
   CHECK(nouveau_bo_new(f->dev, NOUVEAU_BO_VRAM, 0, 4096, NULL, &f->text_bo) == 0);
   CHECK(nouveau_bo_new(f->dev, NOUVEAU_BO_GART | NOUVEAU_BO_MAP, 0, 4096, NULL, &f->scratch_bo) == 0);
   CHECK(BO_MAP(&f->screen.base, f->scratch_bo, NOUVEAU_BO_WR, f->ctx.base.client) == 0);

   f->screen.uniform_bo = f->uniform_bo;
   f->screen.text = f->text_bo;
   f->ctx.base.scratch.current = f->scratch_bo;
   f->ctx.base.scratch.map = f->scratch_bo->map;
   f->ctx.base.scratch.offset = 0;
   f->ctx.base.scratch.end = 4096;
}

static void
nvc0_fixture_fini(struct nvc0_test_fixture *f)
{
   g_mock_err = 0;
   g_mock_pushbuf_err = 0;
   g_mock_cpu_prep_err = 0;
   g_acked_seq = g_emitted_seq;

   nouveau_fence_cleanup(&f->ctx.base);
   nouveau_pushbuf_destroy(&f->ctx.base.pushbuf);
   nouveau_bufctx_del(&f->ctx.bufctx_cp);
   nouveau_bo_ref(NULL, &f->scratch_bo);
   nouveau_bo_ref(NULL, &f->text_bo);
   nouveau_bo_ref(NULL, &f->uniform_bo);
   nouveau_client_del(&f->ctx.base.client);
   simple_mtx_destroy(&f->screen.state_lock);
   nouveau_fence_list_destroy(&f->screen.base.fence);
   nouveau_device_del(&f->dev);
   nouveau_drm_del(&f->drm);
   close(g_drm_fd);
   g_drm_fd = -1;
}

/*
 * Test 8: nvc0_launch_grid stops recording commands immediately when a
 * pushbuffer reservation fails (both at entry and at PUSH_SPACE_EX before the
 * kernel launch), without overflowing push->end or updating invocation counts.
 */
static void
test_nvc0_launch_grid_stops_on_push_space_failure(void)
{
   struct nvc0_test_fixture f;
   struct pipe_grid_info info = {
      .work_dim = 1,
      .block = { 4, 1, 1 },
      .grid = { 2, 1, 1 },
   };

   /* Subcase A: enough room for the 30 setup dwords before PUSH_SPACE_EX, but
    * PUSH_SPACE_EX(push, 32, 2, 1) fails on a busy BO.
    */
   nvc0_fixture_init(&f, NVC0_COMPUTE_CLASS);
   f.ctx.base.pushbuf->cur = f.ctx.base.pushbuf->end - 40;
   PUSH_KICK(f.ctx.base.pushbuf);
   uint32_t *start_cur = f.ctx.base.pushbuf->cur;
   g_mock_pushbuf_err = -ENOMEM;
   g_mock_cpu_prep_err = -EINTR;

   nvc0_launch_grid(&f.ctx.base.pipe, &info);
   CHECK(f.ctx.base.pushbuf->cur <= f.ctx.base.pushbuf->end);
   CHECK(f.ctx.base.pushbuf->cur == start_cur + 30);
   CHECK(f.ctx.compute_invocations == 0);
   nvc0_fixture_fini(&f);

   /* Subcase B: reservation fails before any setup commands are recorded. */
   nvc0_fixture_init(&f, NVC0_COMPUTE_CLASS);
   f.ctx.base.pushbuf->cur = f.ctx.base.pushbuf->end - 16;
   PUSH_KICK(f.ctx.base.pushbuf);
   start_cur = f.ctx.base.pushbuf->cur;
   g_mock_pushbuf_err = -ENOMEM;
   g_mock_cpu_prep_err = -EINTR;

   nvc0_launch_grid(&f.ctx.base.pipe, &info);
   CHECK(f.ctx.base.pushbuf->cur == start_cur);
   CHECK(f.ctx.compute_invocations == 0);
   nvc0_fixture_fini(&f);
}

/*
 * Test 9: nve4_launch_grid stops recording commands when pushbuffer
 * reservation fails during input upload (indirect) or launch emission (direct).
 */
static void
test_nve4_launch_grid_stops_on_push_space_failure(void)
{
   struct nvc0_test_fixture f;
   struct pipe_grid_info info = {
      .work_dim = 1,
      .block = { 4, 1, 1 },
      .grid = { 2, 1, 1 },
   };

   /* Subcase A: direct launch fails at PUSH_SPACE_EX(push, 32, 1, 0). */
   nvc0_fixture_init(&f, GP100_COMPUTE_CLASS);
   f.ctx.base.pushbuf->cur = f.ctx.base.pushbuf->end - 26;
   PUSH_KICK(f.ctx.base.pushbuf);
   uint32_t *start_cur = f.ctx.base.pushbuf->cur;
   g_mock_pushbuf_err = -ENOMEM;
   g_mock_cpu_prep_err = -EINTR;

   nve4_launch_grid(&f.ctx.base.pipe, &info);
   CHECK(f.ctx.base.pushbuf->cur <= f.ctx.base.pushbuf->end);
   CHECK(f.ctx.base.pushbuf->cur == start_cur + 18);
   CHECK(f.ctx.compute_invocations == 0);
   nvc0_fixture_fini(&f);

   /* Subcase B: indirect launch fails at PUSH_SPACE_EX in nve4_compute_upload_input. */
   nvc0_fixture_init(&f, GP100_COMPUTE_CLASS);
   struct nv04_resource indirect_res = {
      .bo = f.scratch_bo,
      .domain = NOUVEAU_BO_GART,
   };
   info.indirect = &indirect_res.base;

   f.ctx.base.pushbuf->cur = f.ctx.base.pushbuf->end - 16;
   PUSH_KICK(f.ctx.base.pushbuf);
   start_cur = f.ctx.base.pushbuf->cur;
   g_mock_pushbuf_err = -ENOMEM;
   g_mock_cpu_prep_err = -EINTR;

   nve4_launch_grid(&f.ctx.base.pipe, &info);
   CHECK(f.ctx.base.pushbuf->cur == start_cur);
   CHECK(f.ctx.compute_invocations == 0);
   nvc0_fixture_fini(&f);
}

int
main(void)
{
   test_unplug_flush_and_wait();
   test_unplug_during_cleanup();
   test_pushbuf_error_and_space_rewind();
   test_fence_next_if_current();
   test_signaled_fence_after_device_loss();
   test_live_device_map_failure_does_not_rewind_busy_bo();
   test_live_device_failed_submit_does_not_rewind_busy_bo();
   test_nvc0_launch_grid_stops_on_push_space_failure();
   test_nve4_launch_grid_stops_on_push_space_failure();
   printf("PASS: test_nouveau_unplug (9/9)\n");
   return 0;
}
