/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Production geometry-heap ring slot allocator, queue-topology gating, and
 * command-buffer lifetime regression tests (no DRM device required).
 */
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "poly/geometry.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

#define IQ DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES
#define MEDIUM (DRM_ASAHI_PRIORITY_MEDIUM + 1)
#define HIGH   (DRM_ASAHI_PRIORITY_HIGH + 1)
#define HOST_AS_QUEUE_INDEX 0xffffu
#define ONE_SECOND_NS INT64_C(1000000000)

struct fake_heap_bo {
   struct agx_bo bo;
   struct agx_va va;
   _Alignas(16) uint8_t map_storage[512];
};

static struct fake_heap_bo fake_bos[128];
static uint32_t fake_bo_next;
static uint32_t fake_bo_create_calls;
static uint32_t fake_bo_unref_calls;
static int fail_create_on_call; /* 1-based call index to fail, or -1 for all */
static bool fake_bo_oversize;   /* BOs twice the request, as the BO cache may */
static int64_t now_ns;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format, ...);
int64_t __wrap_os_time_get_nano(void);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   uint32_t call = p_atomic_inc_return(&fake_bo_create_calls);
   if (fail_create_on_call < 0 || (int)call == fail_create_on_call)
      return NULL;

   uint32_t idx = p_atomic_fetch_add(&fake_bo_next, 1);
   CHECK(idx < ARRAY_SIZE(fake_bos));

   struct fake_heap_bo *slot = &fake_bos[idx];
   memset(slot, 0, sizeof(*slot));
   slot->va.addr = UINT64_C(0x100000000) + ((uint64_t)idx + 1u) * size;
   slot->va.size_B = size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = fake_bo_oversize ? 2 * size : size;
   slot->bo.flags = flags;
   if (size <= sizeof(slot->map_storage)) {
      slot->bo.flags |= AGX_BO_HOST_PTR;
      slot->bo._map = slot->map_storage;
   }
   p_atomic_set(&slot->bo.refcnt, 1);
   return &slot->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   p_atomic_inc(&fake_bo_unref_calls);
   p_atomic_dec(&bo->refcnt);
}

VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   return error;
}

static void
reset_fake_bos(void)
{
   fake_bo_next = 0;
   fake_bo_create_calls = 0;
   fake_bo_unref_calls = 0;
   fail_create_on_call = 0;
   now_ns = ONE_SECOND_NS;
}

int64_t
__wrap_os_time_get_nano(void)
{
   return now_ns;
}

struct test_fixture {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct agx_bo rodata_heap_bo;
   struct poly_heap rodata_map[HK_HEAP_SLOTS];
   struct hk_queue queues[24];
   unsigned queue_count;
};

static VkResult
dummy_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   return VK_SUCCESS;
}

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, bool single_queue_reuse)
{
   memset(f, 0, sizeof(*f));
   reset_fake_bos();

   f->instance.vk.alloc = *vk_default_allocator();
   f->pdev.vk.instance = &f->instance.vk;
   f->pdev.queue_family_count = 3;
   f->pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = HK_ADVERTISED_QUEUES,
   };
   f->pdev.queue_families[1] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      .queue_count = HK_ADVERTISED_QUEUES,
   };
   f->pdev.queue_families[2] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_TRANSFER_BIT,
      .queue_count = HK_ADVERTISED_QUEUES,
   };
   f->pdev.queue_limits = (struct drm_asahi_queue_limits){
      .max_queues = 58,
      .max_in_flight_per_queue = 2,
   };

   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   f->dev.dev.params.features = IQ;
   list_inithead(&f->dev.vk.queues);
   simple_mtx_init(&f->dev.heap_lock, mtx_plain);

   f->rodata_heap_bo.dev = &f->dev.dev;
   f->rodata_heap_bo.flags = AGX_BO_HOST_PTR | AGX_BO_WRITEBACK;
   f->rodata_heap_bo._map = f->rodata_map;
   f->dev.rodata.heap_bo = &f->rodata_heap_bo;
   f->dev.heap_slot_reuse_enabled = single_queue_reuse;

   f->pool.vk.base.device = &f->dev.vk;
}

static void
fixture_add_queue(struct test_fixture *f, uint32_t family, uint32_t index,
                  uint8_t ring, VkDeviceQueueCreateFlags flags)
{
   CHECK(f->queue_count < ARRAY_SIZE(f->queues));
   struct hk_queue *q = &f->queues[f->queue_count++];
   memset(q, 0, sizeof(*q));

   const VkDeviceQueueCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .flags = flags,
      .queueFamilyIndex = family,
      .queueCount = index + 1,
   };
   CHECK(vk_queue_init(&q->vk, &f->dev.vk, &info, index) == VK_SUCCESS);
   q->drm.virt_ring_idx = ring;
   q->vk.driver_submit = dummy_submit;
   hk_queue_share(&f->dev, q);
}

static void
fixture_clear_queues(struct test_fixture *f)
{
   while (!list_is_empty(&f->dev.vk.queues)) {
      struct vk_queue *q =
         list_last_entry(&f->dev.vk.queues, struct vk_queue, link);
      vk_queue_finish(q);
   }
   f->queue_count = 0;
}

static void
fixture_fini(struct test_fixture *f)
{
   fixture_clear_queues(f);
   simple_mtx_destroy(&f->dev.heap_lock);
}

static void
cmd_init(struct test_fixture *f, struct hk_cmd_buffer *cmd)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.device = &f->dev.vk;
   cmd->vk.pool = &f->pool.vk;
   cmd->vk.record_result = VK_SUCCESS;
}

/* Matches hk_flush_render_pass() end-of-pass clear while keeping held mask. */
static void
cmd_end_pass(struct hk_cmd_buffer *cmd)
{
   cmd->uses_heap = false;
   cmd->heap_slot_assigned = false;
   cmd->heap_slot = 0;
}

/* Matches hk_reset_cmd_buffer() -> hk_free_resettable_cmd_buffer(). */
static void
cmd_reset(struct hk_cmd_buffer *cmd)
{
   hk_cmd_release_heap_slots(cmd);
   cmd->uses_heap = false;
   cmd->heap_slot_assigned = false;
   cmd->heap_slot = 0;
   cmd->vk.record_result = VK_SUCCESS;
}

static void
check_no_leases(const struct hk_device *dev)
{
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      CHECK(dev->heap_leases[s] == 0);
}

static void
test_queue_topology_gating(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct test_fixture f;
      fixture_init(&f, chips[c], false);

      /* No queues created: conservative false. */
      CHECK(!hk_device_has_single_heap_queue(&f.dev));

      /* Compute-only and transfer-only queues cannot run graphics draws. */
      fixture_add_queue(&f, 1, 0, MEDIUM, 0);
      fixture_add_queue(&f, 2, 0, MEDIUM, 0);
      CHECK(!hk_device_has_single_heap_queue(&f.dev));

      /* Adding one graphics queue yields exactly one heap-capable queue,
       * even alongside independent compute/transfer queues and an internal
       * out-of-range helper queue. */
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      CHECK(hk_device_has_single_heap_queue(&f.dev));
      fixture_add_queue(&f, 0, HOST_AS_QUEUE_INDEX, MEDIUM, 0);
      CHECK(hk_device_has_single_heap_queue(&f.dev));

      /* A second independent graphics queue disables reuse so the device
       * retains the original multi-queue ring selection policy. */
      fixture_add_queue(&f, 0, 1, MEDIUM, 0);
      CHECK(!hk_device_has_single_heap_queue(&f.dev));
      fixture_clear_queues(&f);

      /* Two graphics queues serialized onto one backing queue (budget == 1,
       * same class/flags) still have a single heap-capable backing queue. */
      f.dev.dev.params.features = 0;
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      fixture_add_queue(&f, 0, 1, MEDIUM, 0);
      CHECK(vk_queue_is_emulated(&f.queues[1].vk));
      CHECK(hk_device_has_single_heap_queue(&f.dev));
      fixture_clear_queues(&f);

      /* Two graphics queues in distinct priority classes without AGX_DBG_1QUEUE
       * keep separate backing queues even when budget == 1 -> must be false. */
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      fixture_add_queue(&f, 0, 1, HIGH, 0);
      CHECK(!vk_queue_is_emulated(&f.queues[1].vk));
      CHECK(!hk_device_has_single_heap_queue(&f.dev));
      fixture_clear_queues(&f);

      /* Under AGX_DBG_1QUEUE, distinct priority classes share one backing
       * queue -> serialized topology. */
      f.dev.dev.debug = AGX_DBG_1QUEUE;
      fixture_add_queue(&f, 0, 0, MEDIUM, 0);
      fixture_add_queue(&f, 0, 1, HIGH, 0);
      CHECK(vk_queue_is_emulated(&f.queues[1].vk));
      CHECK(hk_device_has_single_heap_queue(&f.dev));

      fixture_fini(&f);
   }
}

static void
test_sequential_reuse(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   /* Pre-warm slot 0 as pipeline/shader creation does. */
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);
   CHECK(fake_bo_create_calls == 1);
   CHECK(f.dev.heap_slots[0] != NULL);
   CHECK(f.rodata_map[0].base == f.dev.heap_slots[0]->va->addr);
   CHECK(f.rodata_map[0].size == HK_GEOMETRY_HEAP_SIZE_B);

   struct hk_cmd_buffer cmd;
   cmd_init(&f, &cmd);

   for (unsigned i = 0; i < 16; ++i) {
      CHECK(hk_cmd_ensure_geometry_heap(&cmd));
      CHECK(cmd.heap_slot_assigned);
      CHECK(cmd.heap_slot == 0);
      CHECK(cmd.heap_leased == BITFIELD_BIT(0));
      CHECK(f.dev.heap_leases[0] == 1);

      /* Second draw in the same pass is an idempotent no-op. */
      CHECK(hk_cmd_ensure_geometry_heap(&cmd));
      CHECK(cmd.heap_slot == 0);
      CHECK(f.dev.heap_leases[0] == 1);

      cmd_reset(&cmd);
      CHECK(cmd.heap_leased == 0);
      check_no_leases(&f.dev);
   }

   /* Slots 1..7 were never lazily allocated. */
   CHECK(fake_bo_create_calls == 1);
   for (unsigned s = 1; s < HK_HEAP_SLOTS; ++s)
      CHECK(f.dev.heap_slots[s] == NULL);

   fixture_fini(&f);
}

static void
test_concurrent_live_and_release(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);

   struct hk_cmd_buffer cbs[HK_HEAP_SLOTS];
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      cmd_init(&f, &cbs[i]);
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]));
      CHECK(cbs[i].heap_slot == i);
      CHECK(cbs[i].heap_leased == BITFIELD_BIT(i));
      CHECK(f.dev.heap_leases[i] == 1);
      CHECK(f.rodata_map[i].base == f.dev.heap_slots[i]->va->addr);
      CHECK(f.rodata_map[i].size == HK_GEOMETRY_HEAP_SIZE_B);
   }
   CHECK(fake_bo_create_calls == HK_HEAP_SLOTS);

   /* Resetting only slot 3's owner lets the next CB reuse slot 3. */
   cmd_reset(&cbs[3]);
   CHECK(f.dev.heap_leases[3] == 0);

   struct hk_cmd_buffer extra;
   cmd_init(&f, &extra);
   CHECK(hk_cmd_ensure_geometry_heap(&extra));
   CHECK(extra.heap_slot == 3);
   CHECK(extra.heap_leased == BITFIELD_BIT(3));
   CHECK(f.dev.heap_leases[3] == 1);
   CHECK(fake_bo_create_calls == HK_HEAP_SLOTS);

   cmd_reset(&extra);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
      cmd_reset(&cbs[i]);
   check_no_leases(&f.dev);

   fixture_fini(&f);
}

/* Reproduces both review counterexamples:
 * - Fill F0..F7 (never submit), reset F_idx, record A then B.
 * - Multi-queue device: retains original round-robin (A=0, B=1 for both).
 * - Single-queue device: A reuses idle F_idx, B advances past F_idx so A != B
 *   (A=0,B=1 for reset F0; A=1,B=2 for reset F1; A=7,B=0 for reset F7).
 */
static void
test_saturated_counterexample(unsigned reset_idx, bool multi_queue)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, false);
   fixture_add_queue(&f, 0, 0, MEDIUM, 0);
   if (multi_queue)
      fixture_add_queue(&f, 0, 1, MEDIUM, 0);
   f.dev.heap_slot_reuse_enabled = hk_device_has_single_heap_queue(&f.dev);
   CHECK(f.dev.heap_slot_reuse_enabled == !multi_queue);

   struct hk_cmd_buffer fillers[HK_HEAP_SLOTS];
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      cmd_init(&f, &fillers[i]);
      CHECK(hk_cmd_ensure_geometry_heap(&fillers[i]));
      CHECK(fillers[i].heap_slot == i);
   }

   cmd_reset(&fillers[reset_idx]);

   struct hk_cmd_buffer a, b;
   cmd_init(&f, &a);
   cmd_init(&f, &b);
   CHECK(hk_cmd_ensure_geometry_heap(&a));
   CHECK(hk_cmd_ensure_geometry_heap(&b));

   CHECK(a.heap_slot != b.heap_slot);
   if (multi_queue) {
      /* Exact original round-robin behavior preserved on multi-queue devices. */
      CHECK(a.heap_slot == 0);
      CHECK(b.heap_slot == 1);
      CHECK(a.heap_leased == 0 && b.heap_leased == 0);
      check_no_leases(&f.dev);
   } else {
      CHECK(a.heap_slot == reset_idx);
      CHECK(b.heap_slot == (reset_idx + 1) % HK_HEAP_SLOTS);
      CHECK(f.dev.heap_leases[a.heap_slot] == 1);
      CHECK(f.dev.heap_leases[b.heap_slot] == 2);
   }

   cmd_reset(&a);
   cmd_reset(&b);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
      cmd_reset(&fillers[i]);
   check_no_leases(&f.dev);

   if (multi_queue) {
      now_ns += ONE_SECOND_NS + 1;
      cmd_reset(&a);
      CHECK(p_atomic_read(&f.dev.heap_idle_extra) == 0);
      CHECK(fake_bo_unref_calls == 0);
      for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s) {
         CHECK(f.dev.heap_slots[s] != NULL);
         CHECK(f.dev.heap_idle_ns[s] == 0);
      }
   }

   fixture_fini(&f);
}

enum test_trim_loss_mode {
   TEST_TRIM_HEALTHY,
   TEST_TRIM_VK_LOST,
   TEST_TRIM_VM_ERROR_MIRROR,
};

static void
test_idle_trim(enum test_trim_loss_mode mode)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   struct hk_cmd_buffer a, b, live;
   cmd_init(&f, &a);
   cmd_init(&f, &b);
   cmd_init(&f, &live);
   CHECK(hk_cmd_ensure_geometry_heap(&a) && a.heap_slot == 0);
   CHECK(hk_cmd_ensure_geometry_heap(&b) && b.heap_slot == 1);
   CHECK(hk_cmd_ensure_geometry_heap(&live) && live.heap_slot == 2);
   struct agx_bo *slot0 = f.dev.heap_slots[0];
   struct agx_bo *slot1 = f.dev.heap_slots[1];
   struct agx_bo *slot2 = f.dev.heap_slots[2];

   cmd_reset(&a);
   cmd_reset(&b);
   CHECK(p_atomic_read(&f.dev.heap_idle_extra) == 1);

   now_ns += ONE_SECOND_NS;
   cmd_reset(&a);
   CHECK(f.dev.heap_slots[1] == slot1);
   CHECK(fake_bo_unref_calls == 0);

   int32_t vm_error = 1;
   bool keep = mode != TEST_TRIM_HEALTHY;
   if (mode == TEST_TRIM_VK_LOST) {
      f.dev.vk._lost.reported = true;
      p_atomic_set(&f.dev.vk._lost.lost, 1);
      CHECK(vk_device_is_lost(&f.dev.vk));
   } else if (mode == TEST_TRIM_VM_ERROR_MIRROR) {
      f.dev.vm_status_mirror.word = &vm_error;
      CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
      CHECK(hk_device_lost_or_vm_error(&f.dev));
   }

   ++now_ns;
   cmd_reset(&a);
   CHECK(f.dev.heap_slots[0] == slot0);
   CHECK(f.dev.heap_slots[2] == slot2);
   CHECK(f.dev.heap_slots[1] == (keep ? slot1 : NULL));
   CHECK(p_atomic_read(&f.dev.heap_idle_extra) == (keep ? 1u : 0u));
   CHECK(fake_bo_unref_calls == (keep ? 0u : 1u));

   if (!keep) {
      CHECK(f.dev.heap_idle_ns[1] == 0);
      CHECK(hk_cmd_ensure_geometry_heap(&a) && a.heap_slot == 0);
      CHECK(hk_cmd_ensure_geometry_heap(&b) && b.heap_slot == 1);
      CHECK(f.dev.heap_slots[1] != slot1);
      CHECK(f.rodata_map[1].base == f.dev.heap_slots[1]->va->addr);
      CHECK(f.rodata_map[1].size == HK_GEOMETRY_HEAP_SIZE_B);
      cmd_reset(&a);
      cmd_reset(&b);
   }

   cmd_reset(&live);
   check_no_leases(&f.dev);
   fixture_fini(&f);
}

static void
test_multipass_wraparound_and_double_reset(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   struct hk_cmd_buffer cmd;
   cmd_init(&f, &cmd);

   /* 18 heap-using passes in a single command buffer. */
   for (unsigned p = 0; p < 18; ++p) {
      CHECK(hk_cmd_ensure_geometry_heap(&cmd));
      CHECK(cmd.heap_slot == p % HK_HEAP_SLOTS);
      cmd_end_pass(&cmd);
   }

   CHECK(cmd.heap_leased == 0xffu);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      CHECK(f.dev.heap_leases[s] == 1);

   cmd_reset(&cmd);
   CHECK(cmd.heap_leased == 0);
   check_no_leases(&f.dev);

   /* Double reset / destroy is a safe no-op. */
   cmd_reset(&cmd);
   check_no_leases(&f.dev);

   fixture_fini(&f);
}

static void
test_oom_and_map_failure_cleanup(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   /* With no allocated slots, an allocation failure sets the recording error. */
   struct hk_cmd_buffer c0;
   cmd_init(&f, &c0);
   fail_create_on_call = 1;
   CHECK(!hk_cmd_ensure_geometry_heap(&c0));
   CHECK(c0.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(!c0.heap_slot_assigned);
   CHECK(c0.heap_leased == 0);
   check_no_leases(&f.dev);

   /* A failed slot-1 allocation falls back to allocated slot 0. */
   fail_create_on_call = 0;
   cmd_reset(&c0);
   CHECK(hk_cmd_ensure_geometry_heap(&c0));
   CHECK(c0.heap_slot == 0);
   CHECK(f.dev.heap_leases[0] == 1);

   struct hk_cmd_buffer c1;
   cmd_init(&f, &c1);
   fail_create_on_call = -1;
   CHECK(hk_cmd_ensure_geometry_heap(&c1));
   CHECK(c1.heap_slot == 0);
   CHECK(c1.heap_leased == BITFIELD_BIT(0));
   CHECK(f.dev.heap_leases[1] == 0);
   CHECK(f.dev.heap_leases[0] == 2);

   /* A second pass in c0 already holds a lease on the fallback slot. */
   cmd_end_pass(&c0);
   CHECK(hk_cmd_ensure_geometry_heap(&c0));
   CHECK(c0.heap_slot == 0);
   CHECK(f.dev.heap_leases[1] == 0);
   CHECK(f.dev.heap_leases[0] == 2);

   cmd_reset(&c0);
   cmd_reset(&c1);
   check_no_leases(&f.dev);
   fixture_fini(&f);

   /* A failed descriptor map unreferences the unpublished heap BO. */
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.rodata_heap_bo._map = NULL;
   struct hk_cmd_buffer cmap;
   cmd_init(&f, &cmap);
   CHECK(!hk_cmd_ensure_geometry_heap(&cmap));
   CHECK(cmap.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(fake_bo_create_calls == 1);
   CHECK(fake_bo_unref_calls == 1);
   CHECK(f.dev.heap_slots[0] == NULL);
   CHECK(cmap.heap_leased == 0);
   check_no_leases(&f.dev);
   fixture_fini(&f);
}

static void
test_oom_rotates_across_allocated_slots(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);

   struct hk_cmd_buffer cbs[3];
   for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i) {
      cmd_init(&f, &cbs[i]);
      CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]) && cbs[i].heap_slot == i);
   }

   cmd_reset(&cbs[1]);
   now_ns += ONE_SECOND_NS + 1;
   cmd_reset(&cbs[1]);
   CHECK(f.dev.heap_slots[1] == NULL);
   fail_create_on_call = -1;

   /* The cursor starts at 3, wraps to 0, then skips the trimmed slot 1. */
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[1]) && cbs[1].heap_slot == 0);
   cmd_end_pass(&cbs[1]);
   CHECK(hk_cmd_ensure_geometry_heap(&cbs[1]) && cbs[1].heap_slot == 2);
   CHECK(cbs[1].heap_leased == (BITFIELD_BIT(0) | BITFIELD_BIT(2)));
   CHECK(f.dev.heap_leases[0] == 2 && f.dev.heap_leases[2] == 2);

   for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i)
      cmd_reset(&cbs[i]);
   check_no_leases(&f.dev);
   fixture_fini(&f);
}

static void
test_ring_disabled_chip(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G13G, true);

   struct hk_cmd_buffer a, b;
   cmd_init(&f, &a);
   cmd_init(&f, &b);
   CHECK(hk_cmd_ensure_geometry_heap(&a));
   CHECK(hk_cmd_ensure_geometry_heap(&b));
   CHECK(a.heap_slot == 0 && b.heap_slot == 0);
   CHECK(a.heap_leased == 0 && b.heap_leased == 0);
   CHECK(fake_bo_create_calls == 1);
   check_no_leases(&f.dev);

   cmd_reset(&a);
   cmd_reset(&b);
   fixture_fini(&f);
}

static void *
stress_worker(void *ptr)
{
   struct test_fixture *f = ptr;
   struct hk_cmd_buffer cbs[4];
   for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i)
      cmd_init(f, &cbs[i]);

   for (unsigned iter = 0; iter < 500; ++iter) {
      for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i) {
         CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]));
         CHECK(cbs[i].heap_slot < HK_HEAP_SLOTS);
         if ((iter + i) % 3 == 0) {
            cmd_end_pass(&cbs[i]);
            CHECK(hk_cmd_ensure_geometry_heap(&cbs[i]));
            CHECK(cbs[i].heap_slot < HK_HEAP_SLOTS);
         }
      }
      for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i)
         cmd_reset(&cbs[i]);
   }
   return NULL;
}

static void
test_multithreaded_stress(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, true);
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);

   pthread_t threads[4];
   for (unsigned t = 0; t < ARRAY_SIZE(threads); ++t)
      CHECK(pthread_create(&threads[t], NULL, stress_worker, &f) == 0);
   for (unsigned t = 0; t < ARRAY_SIZE(threads); ++t)
      CHECK(pthread_join(threads[t], NULL) == 0);

   /* 4 threads x 4 live CBs = 16 > HK_HEAP_SLOTS exercises saturation under
    * concurrency; after all threads reset, every refcount must return to 0. */
   CHECK(fake_bo_create_calls <= HK_HEAP_SLOTS);
   check_no_leases(&f.dev);
   fixture_fini(&f);
}

#define MIB (UINT64_C(1) << 20)

static void
submit_cmd(struct test_fixture *f, struct hk_cmd_buffer *cmd)
{
   struct vk_command_buffer *list[] = {&cmd->vk};
   hk_submit_count_heap_slots(&f->dev, list, 1);
}

/* A pass overflows a slot (each slot reports into its own word): lease-mode
 * devices double the slot size (up to heap_slot_max_B) instead of losing the
 * device. Held slots keep their size; new and idle slots come back at the new
 * size. A held smaller slot may report again from submissions already made,
 * but one submitted again after reporting that overflows again loses the
 * device. At the cap, and on a round-robin ring, the device is lost as
 * before. */
static void
test_overflow_grows_slots(void)
{
   struct test_fixture f;
   uint32_t status[HK_HEAP_SLOTS] = {0};
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   f.dev.rodata.heap_overflow = status;
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);
   CHECK(f.dev.heap_slot_bytes[0] == 128 * MIB);

   struct hk_cmd_buffer a, b, c, d;
   cmd_init(&f, &a);
   cmd_init(&f, &b);
   cmd_init(&f, &c);
   cmd_init(&f, &d);
   CHECK(hk_cmd_ensure_geometry_heap(&a));
   CHECK(a.heap_slot == 0 && f.rodata_map[0].size == 128 * MIB);
   /* Only resubmissions of a recording are counted. */
   submit_cmd(&f, &a);
   CHECK(f.dev.heap_slot_submits[0] == 0 && a.heap_submitted);

   /* A's 128 MiB slot overflowed: the slots grow. */
   status[0] = 128;
   CHECK(hk_device_grow_geometry_heap(&f.dev));
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   CHECK(status[0] == 0);
   CHECK(f.dev.heap_slot_stale_submits[0] == 1);

   /* A still holds slot 0 at its old size; B gets a new 256 MiB slot. */
   CHECK(hk_cmd_ensure_geometry_heap(&b));
   CHECK(b.heap_slot == 1);
   CHECK(f.rodata_map[0].size == 128 * MIB);
   CHECK(f.rodata_map[1].size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[1] == 256 * MIB);
   CHECK(f.rodata_map[1].base == f.dev.heap_slots[1]->va->addr);

   /* A pass of a submission already made reports slot 0 again: allowed. */
   status[0] = 128;
   CHECK(hk_device_grow_geometry_heap(&f.dev));
   CHECK(status[0] == 0 && f.dev.heap_slot_size_B == 256 * MIB);

   /* A is submitted again without re-recording and overflows again. */
   submit_cmd(&f, &a);
   CHECK(f.dev.heap_slot_submits[0] == 1);
   status[0] = 128;
   CHECK(!hk_device_grow_geometry_heap(&f.dev));
   CHECK(status[0] == 128);
   status[0] = 0;

   /* Once A is reset, slot 0 is idle and is replaced when next leased. */
   const uint32_t unrefs = fake_bo_unref_calls;
   cmd_reset(&a);
   CHECK(f.dev.heap_slot_stale_submits[0] == 0 && !a.heap_submitted);
   CHECK(hk_cmd_ensure_geometry_heap(&c));
   CHECK(c.heap_slot == 0);
   CHECK(f.rodata_map[0].size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 256 * MIB);
   CHECK(f.dev.heap_slots[0]->size == 256 * MIB);
   CHECK(f.rodata_map[0].base == f.dev.heap_slots[0]->va->addr);
   CHECK(fake_bo_unref_calls == unrefs + 1);

   /* A late report about the replaced 128 MiB BO: cleared, and C's lease of
    * the new slot is not charged with it. */
   submit_cmd(&f, &c);
   status[0] = 128;
   CHECK(hk_device_grow_geometry_heap(&f.dev));
   CHECK(status[0] == 0 && f.dev.heap_slot_stale_submits[0] == 0);
   submit_cmd(&f, &c);

   /* Two slots of the current size report at once: one doubling, and both
    * are then held smaller slots. */
   status[0] = 256;
   status[1] = 256;
   CHECK(hk_device_grow_geometry_heap(&f.dev));
   CHECK(f.dev.heap_slot_size_B == 512 * MIB);
   CHECK(status[0] == 0 && status[1] == 0);
   CHECK(f.dev.heap_slot_stale_submits[0] != 0);
   CHECK(f.dev.heap_slot_stale_submits[1] != 0);

   /* At the cap the overflow is fatal again. */
   CHECK(hk_cmd_ensure_geometry_heap(&d));
   CHECK(d.heap_slot == 2 && f.dev.heap_slot_bytes[2] == 512 * MIB);
   status[2] = 512;
   CHECK(!hk_device_grow_geometry_heap(&f.dev));
   CHECK(f.dev.heap_slot_size_B == 512 * MIB && status[2] == 512);
   status[2] = 0;

   /* A replacement that cannot be allocated keeps the old slot. */
   cmd_reset(&b);
   cmd_reset(&c);
   cmd_reset(&d);
   fail_create_on_call = -1;
   struct hk_cmd_buffer e;
   cmd_init(&f, &e);
   CHECK(hk_cmd_ensure_geometry_heap(&e));
   CHECK(e.heap_slot == 0);
   CHECK(f.dev.heap_slots[0] != NULL);
   CHECK(f.rodata_map[0].size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 256 * MIB);
   CHECK(f.rodata_map[0].base == f.dev.heap_slots[0]->va->addr);
   cmd_reset(&e);
   fail_create_on_call = 0;
   check_no_leases(&f.dev);
   fixture_fini(&f);

   /* A slot whose BO came out of the cache larger than requested is still
    * replaced by its requested size, the size its descriptor holds. */
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   f.dev.rodata.heap_overflow = status;
   fake_bo_oversize = true;
   CHECK(hk_device_ensure_geometry_heap(&f.dev) == VK_SUCCESS);
   CHECK(f.dev.heap_slots[0]->size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 128 * MIB);
   cmd_init(&f, &a);
   CHECK(hk_cmd_ensure_geometry_heap(&a));
   status[0] = 128;
   CHECK(hk_device_grow_geometry_heap(&f.dev));
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   cmd_reset(&a);
   CHECK(hk_cmd_ensure_geometry_heap(&a));
   CHECK(a.heap_slot == 0 && f.rodata_map[0].size == 256 * MIB);
   CHECK(f.dev.heap_slot_bytes[0] == 256 * MIB);
   cmd_reset(&a);
   fake_bo_oversize = false;
   fixture_fini(&f);

   /* All slots held: a new recording shares a slot of the current size
    * rather than one held since before the growth; fresh recordings sharing
    * a slot are not counted as resubmissions. */
   fixture_init(&f, AGX_CHIP_G17P, true);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   f.dev.rodata.heap_overflow = status;
   struct hk_cmd_buffer held[HK_HEAP_SLOTS], late[2];
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      cmd_init(&f, &held[i]);
      CHECK(hk_cmd_ensure_geometry_heap(&held[i]));
      CHECK(held[i].heap_slot == i);
   }
   status[3] = 128;
   CHECK(hk_device_grow_geometry_heap(&f.dev));
   CHECK(f.dev.heap_slot_size_B == 256 * MIB);
   cmd_reset(&held[5]);
   CHECK(hk_cmd_ensure_geometry_heap(&held[5]));
   CHECK(held[5].heap_slot == 5 && f.dev.heap_slot_bytes[5] == 256 * MIB);
   for (unsigned i = 0; i < 2; ++i) {
      cmd_init(&f, &late[i]);
      CHECK(hk_cmd_ensure_geometry_heap(&late[i]));
      CHECK(late[i].heap_slot == 5);
      submit_cmd(&f, &late[i]);
   }
   CHECK(f.dev.heap_slot_submits[5] == 0);
   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i)
      cmd_reset(&held[i]);
   cmd_reset(&late[0]);
   cmd_reset(&late[1]);
   check_no_leases(&f.dev);
   fixture_fini(&f);

   /* Round-robin ring (several backing graphics queues): never grows, and
    * submissions are not counted. */
   fixture_init(&f, AGX_CHIP_G17P, false);
   f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   f.dev.heap_slot_max_B = 512 * MIB;
   f.dev.rodata.heap_overflow = status;
   cmd_init(&f, &a);
   a.heap_leased = 1;
   submit_cmd(&f, &a);
   CHECK(f.dev.heap_slot_submits[0] == 0);
   status[0] = 128;
   CHECK(!hk_device_grow_geometry_heap(&f.dev));
   CHECK(f.dev.heap_slot_size_B == HK_GEOMETRY_HEAP_SIZE_B && status[0] == 128);
   fixture_fini(&f);

   /* The cap scales with memory: 1/32, power of two, 128 MiB..2 GiB. */
   CHECK(hk_geometry_heap_max_size_B(0) == 128 * MIB);
   CHECK(hk_geometry_heap_max_size_B(1024 * MIB) == 128 * MIB);
   CHECK(hk_geometry_heap_max_size_B(8192 * MIB) == 256 * MIB);
   CHECK(hk_geometry_heap_max_size_B(16384 * MIB) == 512 * MIB);
   CHECK(hk_geometry_heap_max_size_B(36864 * MIB) == 1024 * MIB);
   CHECK(hk_geometry_heap_max_size_B(49152 * MIB) == 1024 * MIB);
   CHECK(hk_geometry_heap_max_size_B(262144 * MIB) == 2048 * MIB);
}

/* hk_device_grow_geometry_heap() clears per-slot overflow words with
 * p_atomic_cmpxchg(), which traps with SIGBUS on AArch64 write-combining
 * mappings. Verify hk_upload_rodata() maps heap_bo CPU write-back. */
static void
test_heap_rodata_writeback(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct test_fixture f;
      struct agx_bo sampler_bo = {0};
      struct agx_va sampler_va = {.addr = UINT64_C(0x200000000), .size_B = 4096};
      fixture_init(&f, chips[c], true);
      f.dev.rodata.heap_bo = NULL;
      sampler_bo.va = &sampler_va;
      f.dev.samplers.table.bo = &sampler_bo;

      CHECK(hk_upload_rodata(&f.dev) == VK_SUCCESS);
      CHECK(f.dev.rodata.heap_bo != NULL);
      CHECK((f.dev.rodata.heap_bo->flags & AGX_BO_WRITEBACK) != 0);
      CHECK(f.dev.rodata.heap == f.dev.rodata.heap_bo->va->addr);
      CHECK(f.dev.rodata.heap_overflow_addr ==
            f.dev.rodata.heap + HK_HEAP_SLOTS * sizeof(struct poly_heap));
      CHECK(f.dev.rodata.heap_overflow != NULL);

      f.dev.heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
      f.dev.heap_slot_max_B = 512 * MIB;
      f.dev.rodata.heap_overflow[0] = 128;
      if (agx_chip_native_or_m5(chips[c])) {
         CHECK(hk_device_grow_geometry_heap(&f.dev));
         CHECK(f.dev.heap_slot_size_B == 256 * MIB);
         CHECK(f.dev.rodata.heap_overflow[0] == 0);
      } else {
         CHECK(!hk_device_grow_geometry_heap(&f.dev));
         CHECK(f.dev.heap_slot_size_B == HK_GEOMETRY_HEAP_SIZE_B);
      }

      agx_bo_unreference(&f.dev.dev, f.dev.rodata.heap_bo);
      agx_bo_unreference(&f.dev.dev, f.dev.rodata.indexed_heap_pointers_bo);
      agx_bo_unreference(&f.dev.dev, f.dev.rodata.bo);
      fixture_fini(&f);
   }
}

/* Exercise the full M5 (unpinned AGX_POSTGFX) ring-heap-slot recording path:
 * hk_queue_reset_heap() -> hk_cmd_buffer_end_graphics() ->
 * hk_dispatch_imm_writes() -> libagx_write_u32s() -> hk_dispatch_precomp_m5()
 * -> hk_cmd_buffer_get_cs_general() -> hk_sync_resolve_submit().
 *
 * A pure heap reset must preserve heap_reset_only across emission of its own
 * write helper so disjoint CDM work can overtake it; a separate post-graphics
 * command or non-heap immediate write joining the stream must still promote it
 * to a regular GFX|GFX_MEM post-graphics stream. */
enum m5_heap_reset_case {
   M5_HEAP_RESET_PURE,
   M5_HEAP_RESET_JOIN_NON_HEAP_WRITE,
   M5_HEAP_RESET_JOIN_POSTGFX_CMD,
};

static void
run_m5_heap_reset_recording_case(enum m5_heap_reset_case mode)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17S, true);
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   f.dev.dev.params.num_clusters_total = 2;
   f.pdev.vk.properties.maxComputeSharedMemorySize = 32768;
   f.pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f.dev.rodata.heap = UINT64_C(0x10000000);
   f.dev.rodata.heap_overflow_addr =
      f.dev.rodata.heap + HK_HEAP_SLOTS * sizeof(struct poly_heap);
   list_inithead(&f.pool.free_cs);

   struct agx_bo prog_bo = {0};
   prog_bo.dev = &f.dev.dev;
   p_atomic_set(&prog_bo.refcnt, 16);
   struct agx_precompiled_shader prog = {0};
   prog.bo = &prog_bo;
   prog.ptr = UINT64_C(0x100000003c0);
   prog.info.main_size = 64;
   prog.info.nr_gprs = 8;
   prog.info.agx3_staging_known = true;
   prog.b.workgroup = (struct agx_workgroup){32, 1, 1};
   f.dev.bg_eot.precomp[LIBAGX_WRITE_U32S] = &prog;
   f.dev.bg_eot.precomp[LIBAGX_WRITE_U32S_ORDERED] = &prog;

   struct hk_cmd_buffer cmd;
   cmd_init(&f, &cmd);
   list_inithead(&cmd.control_streams);
   cmd.large_bos = UTIL_DYNARRAY_INIT;

   static uint8_t streams_buf[HK_G17P_VDM_ROOT_SIZE + 4 * HK_M5_CDM_ROOT_SIZE];
   static uint8_t main_buf[4096];
   static uint8_t ioto_buf[4096];
   memset(streams_buf, 0, sizeof(streams_buf));
   memset(main_buf, 0, sizeof(main_buf));
   memset(ioto_buf, 0, sizeof(ioto_buf));

   cmd.uploader.streams.map = streams_buf;
   cmd.uploader.streams.capacity = sizeof(streams_buf);
   cmd.uploader.streams.base = UINT64_C(0x20000000);
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.main.base = UINT64_C(0x30000000);

   struct agx_va ioto_va = {
      .addr = UINT64_C(0x10000090000),
      .size_B = sizeof(ioto_buf),
   };
   struct agx_bo ioto_bo = {0};
   ioto_bo.dev = &f.dev.dev;
   ioto_bo.va = &ioto_va;
   ioto_bo.size = sizeof(ioto_buf);
   ioto_bo.flags = AGX_BO_HOST_PTR;
   ioto_bo._map = ioto_buf;
   cmd.ioto.bo = &ioto_bo;
   cmd.ioto.map = ioto_buf;
   cmd.ioto.base = ioto_va.addr;
   cmd.ioto.capacity = sizeof(ioto_buf);

   /* Begin a render pass using ring slot 0 (encoded heap_slot = 1) and queue
    * its geometry-heap reset onto post_gfx. */
   hk_sync_begin_rendering(&cmd, false);
   struct hk_cs *r1 = hk_cs_create(&cmd, false);
   CHECK(r1 != NULL);
   list_addtail(&r1->node, &cmd.control_streams);
   cmd.current_cs.gfx = r1;
   hk_sync_stream_created(&cmd, r1, &cmd.current_cs.gfx, false);
   r1->stats.cmds = 1;
   hk_sync_heap_slot_used(&cmd, 0);
   hk_queue_reset_heap(&cmd, f.dev.rodata.heap);

   struct hk_cs *hr = cmd.current_cs.post_gfx;
   CHECK(hr != NULL && !vk_command_buffer_has_error(&cmd.vk));
   CHECK(hr->sync.heap_reset_only && hr->sync.kind == 0 &&
         hr->sync.heap_slot == 1);
   CHECK(cmd.sync.last_any[HK_SYNC_CDM] == NULL);

   if (mode == M5_HEAP_RESET_JOIN_NON_HEAP_WRITE) {
      hk_queue_write(&cmd, UINT64_C(0x40000000), 1, true);
      CHECK(!vk_command_buffer_has_error(&cmd.vk));
      CHECK(!hr->sync.heap_reset_only &&
            hr->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
            cmd.sync.last_any[HK_SYNC_CDM] == hr);
   } else if (mode == M5_HEAP_RESET_JOIN_POSTGFX_CMD) {
      uint64_t dummy_params = UINT64_C(0x40000000);
      hk_dispatch_precomp(&cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_POSTGFX,
                          LIBAGX_WRITE_U32S, &dummy_params,
                          sizeof(dummy_params));
      CHECK(!vk_command_buffer_has_error(&cmd.vk));
      CHECK(cmd.current_cs.post_gfx == hr && hr->stats.cmds == 1);
      CHECK(!hr->sync.heap_reset_only &&
            hr->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
            cmd.sync.last_any[HK_SYNC_CDM] == hr);
   }

   /* End graphics: triggers hk_cmd_buffer_end_compute_internal(&post_gfx) ->
    * hk_dispatch_imm_writes() -> libagx_write_u32s(AGX_POSTGFX) ->
    * hk_dispatch_precomp_m5() -> hk_cmd_buffer_get_cs_general(). */
   CHECK(hk_cmd_buffer_end_graphics(&cmd));
   hk_sync_end_rendering(&cmd, false);
   CHECK(!vk_command_buffer_has_error(&cmd.vk));
   CHECK(cmd.current_cs.post_gfx == NULL);
   CHECK(hr->stats.calls == 0);

   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;

   if (mode == M5_HEAP_RESET_PURE) {
      CHECK(hr->stats.cmds == 1);
      CHECK(hr->sync.heap_reset_only && hr->sync.kind == 0 &&
            hr->sync.heap_slot == 1);
      CHECK(cmd.sync.last_any[HK_SYNC_CDM] == NULL);
      CHECK(hk_sync_cs_is_deferrable_heap_reset(&queue, hr));
   } else {
      CHECK(hr->stats.cmds ==
            (mode == M5_HEAP_RESET_JOIN_POSTGFX_CMD ? 2u : 1u));
      CHECK(!hr->sync.heap_reset_only &&
            hr->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM));
      CHECK(cmd.sync.last_any[HK_SYNC_CDM] == hr);
      CHECK(!hk_sync_cs_is_deferrable_heap_reset(&queue, hr));
   }

   /* Record an independent CDM stream after the pass and resolve submission. */
   struct hk_cs *c1 = hk_cmd_buffer_get_cs(&cmd, true);
   CHECK(c1 != NULL && !vk_command_buffer_has_error(&cmd.vk));
   c1->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cmd);

   struct hk_cmd_buffer *cmds[] = {&cmd};
   CHECK(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   if (mode == M5_HEAP_RESET_PURE) {
      CHECK(c1->sync.resolved.index == 1 && hr->sync.resolved.index == 2);
      CHECK(hr->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
            hr->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(queue.sync.last_heap_slot[0][HK_SYNC_CDM] == 2);
   } else {
      CHECK(hr->sync.resolved.index == 1 && c1->sync.resolved.index == 2);
      CHECK(queue.sync.last_heap_slot[0][HK_SYNC_CDM] == 1);
   }

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f.pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.large_bos);
   util_dynarray_fini(&cmd.sync_pass_records);
   fixture_fini(&f);
}

static void
test_m5_heap_reset_recording_path(void)
{
   run_m5_heap_reset_recording_case(M5_HEAP_RESET_PURE);
   run_m5_heap_reset_recording_case(M5_HEAP_RESET_JOIN_NON_HEAP_WRITE);
   run_m5_heap_reset_recording_case(M5_HEAP_RESET_JOIN_POSTGFX_CMD);
}

int
main(void)
{
   test_queue_topology_gating();
   test_sequential_reuse();
   test_concurrent_live_and_release();
   test_saturated_counterexample(0, true);
   test_saturated_counterexample(1, true);
   test_saturated_counterexample(7, true);
   test_saturated_counterexample(0, false);
   test_saturated_counterexample(1, false);
   test_saturated_counterexample(7, false);
   test_idle_trim(TEST_TRIM_HEALTHY);
   test_idle_trim(TEST_TRIM_VK_LOST);
   test_idle_trim(TEST_TRIM_VM_ERROR_MIRROR);
   test_multipass_wraparound_and_double_reset();
   test_oom_and_map_failure_cleanup();
   test_oom_rotates_across_allocated_slots();
   test_ring_disabled_chip();
   test_multithreaded_stress();
   test_overflow_grows_slots();
   test_heap_rodata_writeback();
   test_m5_heap_reset_recording_path();
   return 0;
}
