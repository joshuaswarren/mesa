/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "asahi/libagx/query.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define MOCK_SYNCOBJ_MAX 128u
static uint64_t mock_syncobj_points[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_calls[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_total_calls;

int
drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                uint32_t handle_count)
{
   (void)fd;
   for (uint32_t i = 0; i < handle_count; ++i) {
      mock_syncobj_total_calls++;
      if (handles[i] == 0 || handles[i] >= MOCK_SYNCOBJ_MAX)
         return -1;
      mock_syncobj_calls[handles[i]]++;
      points[i] = mock_syncobj_points[handles[i]];
   }
   return 0;
}

static void
reset_mock_syncobj(void)
{
   memset(mock_syncobj_points, 0, sizeof(mock_syncobj_points));
   memset(mock_syncobj_calls, 0, sizeof(mock_syncobj_calls));
   mock_syncobj_total_calls = 0;
}

static void
init_fake_queue(struct hk_queue *queue, uint32_t syncobj, uint64_t signalled)
{
   memset(queue, 0, sizeof(*queue));
   queue->drm.syncobj = syncobj;
   queue->drm.signalled_value = signalled;
}

static void
init_cdm_cs(struct hk_cs *cs)
{
   memset(cs, 0, sizeof(*cs));
   cs->type = HK_CS_CDM;
}

static void
init_vdm_cs(struct hk_cs *cs)
{
   memset(cs, 0, sizeof(*cs));
   cs->type = HK_CS_VDM;
}

struct query_test_env {
   struct vk_instance inst;
   struct vk_physical_device phys;
   struct hk_device dev;
};

static void
query_test_env_init(struct query_test_env *env, enum agx_chip chip)
{
   memset(env, 0, sizeof(*env));
   env->inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   env->inst.base.client_visible = true;
   list_inithead(&env->inst.debug_utils.callbacks);
   mtx_init(&env->inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&env->inst.debug_report.callbacks);
   mtx_init(&env->inst.debug_report.callbacks_mutex, mtx_plain);
   env->phys.instance = &env->inst;
   env->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   env->dev.vk.base.device = &env->dev.vk;
   env->dev.vk.physical = &env->phys;
   env->dev.vk.alloc = *vk_default_allocator();
   list_inithead(&env->dev.vk.queues);
   env->dev.dev.fd = -1;
   env->dev.dev.chip = chip;
}

static void
query_test_env_fini(struct query_test_env *env)
{
   mtx_destroy(&env->inst.debug_report.callbacks_mutex);
   mtx_destroy(&env->inst.debug_utils.callbacks_mutex);
}

static void
check_results_bounds(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* 2-query XFB pool (2 u64 reports per query): 8B avail + 32B reports = 40B. */
   alignas(8) uint8_t pool_mem[64];
   memset(pool_mem, 0, sizeof(pool_mem));
   uint32_t *avail = (uint32_t *)pool_mem;
   avail[0] = 1;
   avail[1] = 1;
   uint64_t *reports = (uint64_t *)(pool_mem + 8);
   reports[0] = 11;
   reports[1] = 22;
   reports[2] = 33;
   reports[3] = 44;

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
   pool.vk.query_count = 2;
   pool.query_start = 8;
   pool.query_stride = 16;
   pool.bo_map = pool_mem;

   /* Valid read of both queries succeeds and returns expected values. */
   uint64_t ok_out[4] = {0};
   assert(hk_GetQueryPoolResults(
             hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
             0, 2, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT) ==
          VK_SUCCESS);
   assert(ok_out[0] == 11 && ok_out[1] == 22 &&
          ok_out[2] == 33 && ok_out[3] == 44);

   /* Undersized dataSize (< 16-byte tuple) must fail without overwriting tail. */
   uint8_t small_out[32];
   memset(small_out, 0xaa, sizeof(small_out));
   VkResult res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, 8, small_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);
   for (unsigned i = 0; i < sizeof(small_out); ++i)
      assert(small_out[i] == 0xaa);

   /* Stride pushing second query past dataSize (and 64-bit stride wraparound). */
   memset(small_out, 0xbb, sizeof(small_out));
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 2, 24, small_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);
   for (unsigned i = 0; i < sizeof(small_out); ++i)
      assert(small_out[i] == 0xbb);

   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 2, sizeof(small_out), small_out, (UINT64_MAX / 2) + 8,
      VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* Out-of-bounds query range and 32-bit firstQuery + queryCount wraparound. */
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      2, 1, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      UINT32_MAX, 2, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* NULL pData with nonzero queryCount must fail cleanly instead of crashing. */
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, 16, NULL, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* Unmapped pool (bo_map == NULL) must fail cleanly instead of deref NULL. */
   pool.bo_map = NULL;
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   query_test_env_fini(&env);
}

static void
check_reset_oob(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* 2-query timestamp pool: 16B reports followed by 16B canary. */
   alignas(8) uint8_t pool_mem[32];
   memset(pool_mem, 0xcc, sizeof(pool_mem));

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 2;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo_map = pool_mem;

   /* Out-of-bounds and wrapping resets must be rejected without touching canaries. */
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 2, 1);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 1, 2);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), UINT32_MAX, 2);
   for (unsigned i = 0; i < sizeof(pool_mem); ++i)
      assert(pool_mem[i] == 0xcc);

   /* Valid reset updates only [0, 16) and preserves canary [16, 32). */
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 0, 2);
   for (unsigned i = 0; i < 16; ++i)
      assert(pool_mem[i] == 0xff);
   for (unsigned i = 16; i < 32; ++i)
      assert(pool_mem[i] == 0xcc);

   query_test_env_fini(&env);
}

static void
check_begin_indexed_oob(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   struct agx_va fake_va = {.addr = 0x100000};
   struct agx_bo fake_bo;
   memset(&fake_bo, 0, sizeof(fake_bo));
   fake_bo.va = &fake_va;

   struct hk_query_pool xfb_pool;
   memset(&xfb_pool, 0, sizeof(xfb_pool));
   xfb_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   xfb_pool.vk.query_type = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
   xfb_pool.vk.query_count = 2;
   xfb_pool.query_start = 8;
   xfb_pool.query_stride = 16;
   xfb_pool.bo = &fake_bo;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   const uint64_t canary = UINT64_C(0xdeadbeefcafebabe);
   cmd->state.gfx.prims_generated_query[0] = canary;

   /* Stream index 4 is out of bounds for xfb_query[4] and would overwrite
    * prims_generated_query[0] immediately after it in hk_graphics_state. */
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&xfb_pool), 0, 0, 4);
   assert(cmd->state.gfx.prims_generated_query[0] == canary);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds query index must also fail cleanly with command buffer error. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&xfb_pool), 2, 0, 0);
   assert(cmd->state.gfx.xfb_query[0] == 0);
   assert(vk_command_buffer_has_error(&cmd->vk));

   free(cmd);
   query_test_env_fini(&env);
}

static void
check_copy_agx2_bounds(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* Unsupported queryType at creation must return an error, not UNREACHABLE(). */
   VkQueryPool bad_pool = VK_NULL_HANDLE;
   VkQueryPoolCreateInfo bad_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = (VkQueryType)999,
      .queryCount = 1,
   };
   assert(hk_CreateQueryPool(hk_device_to_handle(&env.dev), &bad_ci, NULL,
                             &bad_pool) == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(bad_pool == VK_NULL_HANDLE);

   struct agx_va fake_va = {.addr = 0x200000};
   struct agx_bo fake_bo;
   memset(&fake_bo, 0, sizeof(fake_bo));
   fake_bo.va = &fake_va;

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 2;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo = &fake_bo;

   struct hk_buffer dst_buf;
   memset(&dst_buf, 0, sizeof(dst_buf));
   dst_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   dst_buf.vk.size = 16;
   dst_buf.vk.device_address = 0x300000;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;

   /* Destination span (dstOffset=8 + 2*8 = 24 > 16) on AGX2 must set cmd error
    * before touching any control stream. */
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&pool), 0, 2,
                              hk_buffer_to_handle(&dst_buf), 8, 8,
                              VK_QUERY_RESULT_64_BIT);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds query range on AGX2 copy must set cmd error. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&pool), 2, 1,
                              hk_buffer_to_handle(&dst_buf), 0, 8,
                              VK_QUERY_RESULT_64_BIT);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds AGX2 GPU reset must set cmd error before acquiring a CS. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdResetQueryPool(hk_cmd_buffer_to_handle(cmd),
                        hk_query_pool_to_handle(&pool), 2, 1);
   assert(vk_command_buffer_has_error(&cmd->vk));

   free(cmd);
   query_test_env_fini(&env);
}

static void
check_victim_not_ready(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17S);

   uint64_t slot = LIBAGX_QUERY_UNAVAILABLE;
   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 1;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo_map = &slot;

   /* On M5 with all queues idle, an unavailable query fails as a recovery
    * victim (*never = true). Without VK_QUERY_RESULT_PARTIAL_BIT,
    * vkGetQueryPoolResults must return VK_NOT_READY, not VK_SUCCESS. */
   uint64_t out[2] = {0x5555555555555555ull, 0x5555555555555555ull};
   VkResult res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool), 0, 1,
      sizeof(out), out, sizeof(out),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_NOT_READY);
   assert(out[0] == 0 && out[1] == 0);

   /* With VK_QUERY_RESULT_PARTIAL_BIT explicitly requested, VK_SUCCESS is kept. */
   out[0] = out[1] = 0x5555555555555555ull;
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool), 0, 1,
      sizeof(out), out, sizeof(out),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_PARTIAL_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_SUCCESS);
   assert(out[0] == 0 && out[1] == 0);

   /* Multi-query range: query 0 is a recovery victim (status = VK_NOT_READY),
    * followed by query 1 which waits via oq_submit / wait_for_available and
    * becomes ready (available = true). Loop-accumulated VK_NOT_READY must not
    * be overwritten by VK_SUCCESS from query 1's wait path. */
   uint64_t slots[2] = {LIBAGX_QUERY_UNAVAILABLE, 0x1234ull};
   struct hk_oq_submit oq_sub[2] = {0};
   struct hk_query_pool pool2;
   memset(&pool2, 0, sizeof(pool2));
   pool2.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool2.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool2.vk.query_count = 2;
   pool2.query_start = 0;
   pool2.query_stride = 8;
   pool2.bo_map = slots;
   pool2.oq_submit = oq_sub;

   uint64_t out2[4] = {0x55, 0x55, 0x55, 0x55};
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool2), 0, 2,
      sizeof(out2), out2, sizeof(uint64_t) * 2,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_NOT_READY);
   assert(out2[0] == 0 && out2[1] == 0);
   assert(out2[2] == 0x1234ull && out2[3] == 1);

   query_test_env_fini(&env);
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (strcmp(argv[1], "--check-results-bounds") == 0) {
         check_results_bounds();
      } else if (strcmp(argv[1], "--check-reset-oob") == 0) {
         check_reset_oob();
      } else if (strcmp(argv[1], "--check-begin-indexed-oob") == 0) {
         check_begin_indexed_oob();
      } else if (strcmp(argv[1], "--check-copy-agx2-bounds") == 0) {
         check_copy_agx2_bounds();
      } else if (strcmp(argv[1], "--check-victim-not-ready") == 0) {
         check_victim_not_ready();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      return 0;
   }
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.dev.fd = -1;
   dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   hk_query_stamps_init(&dev);

   struct hk_queue q1, q2;
   reset_mock_syncobj();
   init_fake_queue(&q1, 1, 10);
   init_fake_queue(&q2, 2, 20);
   mock_syncobj_points[1] = 10;
   mock_syncobj_points[2] = 20;

   /* Feature-gated off: note_cs is a no-op and conflict fails closed. */
   struct hk_device dev_off;
   memset(&dev_off, 0, sizeof(dev_off));
   dev_off.dev.fd = -1;
   hk_query_stamps_init(&dev_off);
   struct hk_cs prod_off;
   init_cdm_cs(&prod_off);
   prod_off.timestamp.end = (struct agx_timestamp_req){ .handle = 7, .offset_B = 16 };
   hk_query_stamps_note_cs(&dev_off, &q1, 11, &prod_off);
   assert(dev_off.query_stamps.pending.size == 0);
   struct hk_cs cons_off;
   init_cdm_cs(&cons_off);
   assert(hk_query_stamps_conflict(&dev_off, &q1, 12, &cons_off));
   hk_query_stamps_finish(&dev_off);

   /* Pending CDM end timestamp on handle 7, offset 16 (bytes [16, 24)), point 11. */
   struct hk_cs prod_cdm;
   init_cdm_cs(&prod_cdm);
   prod_cdm.timestamp.end = (struct agx_timestamp_req){
      .handle = 7,
      .offset_B = 16,
   };
   hk_query_stamps_note_cs(&dev, &q1, 11, &prod_cdm);

   /* Pending VDM oq_stamp on handle 8, offset 32 (bytes [32, 40)), point 21. */
   struct hk_cs prod_vdm;
   init_vdm_cs(&prod_vdm);
   prod_vdm.oq_stamp[2] = (struct agx_timestamp_req){
      .handle = 8,
      .offset_B = 32,
   };
   hk_query_stamps_note_cs(&dev, &q2, 21, &prod_vdm);

   /* Disjoint range on same handle -> no conflict. */
   struct hk_cs cons;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 7, 0, 16);
   hk_cs_note_query_range(&cons, 7, 24, 16);
   /* Recorded words decide the flag only: query_access stays "copy or
    * reset" for its other users (sibling kicks, packing). */
   assert(!cons.query_access);
   assert(!cons.query_access_untracked);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* A copy of an unbound pool (handle 0) records no word: no conflict. */
   init_cdm_cs(&cons);
   cons.query_access = true;
   hk_cs_note_query_range(&cons, 0, 0, 0);
   assert(!cons.query_access_ranges.size && !cons.query_access_untracked);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Overlapping range on handle 7 -> conflict while point 11 > signalled 10.
    * Checking from the same in-progress submission (point 11) must return
    * conflict without issuing any drmSyncobjQuery ioctl. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 7, 8, 16);
   mock_syncobj_total_calls = 0;
   assert(hk_query_stamps_conflict(&dev, &q1, 11, &cons));
   assert(mock_syncobj_total_calls == 0);
   assert(hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   assert(mock_syncobj_calls[1] == 1);

   /* Once q1 advances past point 11, the pending entry retires and clears. */
   p_atomic_set(&q1.drm.signalled_value, 11);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Overlapping VDM oq_stamp on handle 8 -> conflict until unbound or cleared. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 8, 32, 8);
   assert(hk_query_stamps_conflict(&dev, &q2, 22, &cons));

   /* Unbinding handle 8 removes its pending entries. */
   hk_query_stamps_unbind(&dev, 8);
   assert(!hk_query_stamps_conflict(&dev, &q2, 22, &cons));

   /* Re-add handle 8 on q2 and clear q2. */
   hk_query_stamps_note_cs(&dev, &q2, 22, &prod_vdm);
   assert(hk_query_stamps_conflict(&dev, &q2, 23, &cons));
   hk_query_stamps_clear_queue(&dev, &q2);
   assert(!hk_query_stamps_conflict(&dev, &q2, 23, &cons));

   /* Untracked access always fails closed. */
   cons.query_access_untracked = true;
   assert(hk_query_stamps_conflict(&dev, &q2, 23, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Merging CDM streams preserves query_access_ranges and untracked flag. */
   struct hk_cs a, b;
   init_cdm_cs(&a);
   init_cdm_cs(&b);
   uint8_t dummy_a[4096] = {0}, dummy_b[64] = {0};
   a.start = a.current = dummy_a;
   a.end = dummy_a + sizeof(dummy_a);
   b.start = dummy_b;
   b.current = dummy_b + 16;
   b.end = dummy_b + sizeof(dummy_b);
   hk_query_stamps_note_cs(&dev, &q2, 23, &prod_vdm);
   hk_cs_note_query_range(&b, 8, 32, 8);
   hk_cs_merge_cdm_until(&a, &b, b.current);
   assert(!a.query_access);
   assert(!a.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &a));
   util_dynarray_fini(&a.query_access_ranges);
   util_dynarray_fini(&b.query_access_ranges);
   util_dynarray_fini(&a.compute_resources);
   util_dynarray_fini(&b.compute_resources);

   /* Merging an untracked CDM stream propagates query_access_untracked. */
   init_cdm_cs(&a);
   init_cdm_cs(&b);
   a.start = a.current = dummy_a;
   a.end = dummy_a + sizeof(dummy_a);
   b.start = dummy_b;
   b.current = dummy_b + 16;
   b.end = dummy_b + sizeof(dummy_b);
   b.query_access = true;
   b.query_access_untracked = true;
   hk_cs_merge_cdm_until(&a, &b, b.current);
   assert(a.query_access);
   assert(a.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &a));
   util_dynarray_fini(&a.query_access_ranges);
   util_dynarray_fini(&b.query_access_ranges);
   util_dynarray_fini(&a.compute_resources);
   util_dynarray_fini(&b.compute_resources);

   /* Fallback bound occlusion store (imm_write_query_ranges without oq_stamps)
    * records its range even with 64-bit offsets above 4 GiB. */
   init_cdm_cs(&cons);
   hk_cs_note_imm_write_query_range(&cons, 8, 32, 8);
   hk_cs_note_imm_write_query_range(&cons, 9, UINT64_C(0x100000020), 8);
   util_dynarray_foreach(&cons.imm_write_query_ranges,
                         struct hk_query_access_range, r) {
      hk_cs_note_query_range(&cons, r->handle, r->start_B, r->end_B - r->start_B);
   }
   assert(!cons.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &cons));
   util_dynarray_fini(&cons.imm_write_query_ranges);
   util_dynarray_fini(&cons.query_access_ranges);

   /* Large burst of distinct pending stamps grows the hash index cleanly,
    * deduplicates repeat updates in place, and shrinks cleanly on unbind. */
   for (unsigned k = 0; k < 2048; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 100,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 100, &p);
   }
   const size_t after_burst = dev.query_stamps.pending.size;
   assert(dev.query_stamps.slot_cap >= 4096);
   assert(dev.query_stamps.prune_threshold >= 2048);
   for (unsigned k = 0; k < 2048; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 100,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 101, &p);
   }
   assert(dev.query_stamps.pending.size == after_burst);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 100, 2047 * 8, 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   p_atomic_set(&q1.drm.signalled_value, 100);
   assert(hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   p_atomic_set(&q1.drm.signalled_value, 101);
   assert(!hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 100);

   /* More than 32 distinct queues exercise heap growth in the per-call
    * queried-queue cache: retire 2 overlapping stamps per queue across 40
    * queues via drmSyncobjQuery and verify exactly 1 ioctl per queue. */
   reset_mock_syncobj();
   struct hk_queue many_queues[40];
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q) {
      const uint32_t handle = 10u + q;
      init_fake_queue(&many_queues[q], handle, 5);
      mock_syncobj_points[handle] = 5;
      for (unsigned k = 0; k < 2; ++k) {
         struct hk_cs p;
         init_cdm_cs(&p);
         p.timestamp.end = (struct agx_timestamp_req){
            .handle = 200,
            .offset_B = (q * 2 + k) * 8,
         };
         hk_query_stamps_note_cs(&dev, &many_queues[q], 6, &p);
      }
   }
   /* Now advance the mock kernel timeline on all 40 queues without updating
    * cached signalled_value, so the conflict check must query all 40 queues,
    * growing hk_query_queue_set past its 32-queue inline buffer. */
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q) {
      const uint32_t handle = 10u + q;
      mock_syncobj_points[handle] = 6;
      mock_syncobj_calls[handle] = 0;
   }
   mock_syncobj_total_calls = 0;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 200, 0, ARRAY_SIZE(many_queues) * 16);
   assert(!hk_query_stamps_conflict(&dev, &many_queues[0], 7, &cons));
   assert(mock_syncobj_total_calls == ARRAY_SIZE(many_queues));
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q)
      assert(mock_syncobj_calls[10u + q] == 1);
   util_dynarray_fini(&cons.query_access_ranges);
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q)
      hk_query_stamps_clear_queue(&dev, &many_queues[q]);

   /* Conflict scan budget: a retired stamp followed by > 4096 live stamps
    * fails closed in O(1) bounded time without retiring in place or rebuilding
    * the hash index under the lock. Keep point 199 unsignalled while inserting
    * all stamps so insertion-time pruning cannot remove it before the checks. */
   p_atomic_set(&q1.drm.signalled_value, 198);
   mock_syncobj_points[1] = 198;
   const size_t base_budget_size = dev.query_stamps.pending.size;
   {
      struct hk_cs retired;
      init_cdm_cs(&retired);
      retired.timestamp.end = (struct agx_timestamp_req){
         .handle = 300,
         .offset_B = 0,
      };
      hk_query_stamps_note_cs(&dev, &q1, 199, &retired);
   }
   const size_t entry_size = dev.query_stamps.pending.size - base_budget_size;
   assert(entry_size > 0);
   for (unsigned k = 1; k <= 4200; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 300,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 200, &p);
   }
   const size_t before_budget_check = dev.query_stamps.pending.size;
   assert(before_budget_check == base_budget_size + 4201 * entry_size);
   p_atomic_set(&q1.drm.signalled_value, 199);
   mock_syncobj_points[1] = 199;
   uint32_t *const slot_index_before = dev.query_stamps.slot_index;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 300, 0, 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(dev.query_stamps.pending.size == before_budget_check);
   assert(dev.query_stamps.slot_index == slot_index_before);
   util_dynarray_fini(&cons.query_access_ranges);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 301, 0, 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(dev.query_stamps.pending.size == before_budget_check);
   assert(dev.query_stamps.slot_index == slot_index_before);
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 300);

   /* Fixed-size query pool reuse: once a startup burst populates > 4096 slots
    * and those stamps retire, reusing existing slots (in-place updates with no
    * new insertions) must amortize-prune the retired entries so subsequent
    * disjoint conflict checks do not stay wedged above the 4096 scan budget. */
   p_atomic_set(&q1.drm.signalled_value, 209);
   mock_syncobj_points[1] = 209;
   for (unsigned k = 0; k < 4200; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 302,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 210, &p);
   }
   assert(dev.query_stamps.pending_count >= 4200);
   p_atomic_set(&q1.drm.signalled_value, 210);
   mock_syncobj_points[1] = 210;
   for (unsigned k = 0; k < 512; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 302,
         .offset_B = (k % 32) * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 211, &p);
   }
   assert(dev.query_stamps.pending_count <= 32 + 16);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 302, 40 * 8, 8);
   assert(!hk_query_stamps_conflict(&dev, &q1, 212, &cons));
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 302);

   /* Capped prune_threshold: after a 2500-stamp burst, prune_threshold stays
    * bounded (count + 512) instead of doubling to 5000, so retired entries
    * prune well before accumulating past HK_QUERY_STAMPS_CONFLICT_BUDGET. */
   p_atomic_set(&q1.drm.signalled_value, 219);
   mock_syncobj_points[1] = 219;
   for (unsigned k = 0; k < 2500; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 303,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 220, &p);
   }
   assert(dev.query_stamps.prune_threshold <= 3100);
   p_atomic_set(&q1.drm.signalled_value, 220);
   mock_syncobj_points[1] = 220;
   for (unsigned k = 2500; k < 3100; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 303,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 221, &p);
   }
   assert(dev.query_stamps.pending_count <= 600 + 16);
   hk_query_stamps_unbind(&dev, 303);

   /* Oversized timestamp pool (> 4 GiB) is rejected at creation time rather
    * than failing recording with VK_ERROR_FEATURE_NOT_PRESENT. */
   struct vk_instance dummy_inst;
   struct vk_physical_device dummy_phys;
   memset(&dummy_inst, 0, sizeof(dummy_inst));
   memset(&dummy_phys, 0, sizeof(dummy_phys));
   dummy_inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   dummy_inst.base.client_visible = true;
   list_inithead(&dummy_inst.debug_utils.callbacks);
   mtx_init(&dummy_inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&dummy_inst.debug_report.callbacks);
   mtx_init(&dummy_inst.debug_report.callbacks_mutex, mtx_plain);
   dummy_phys.instance = &dummy_inst;
   dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev.vk.base.device = &dev.vk;
   dev.vk.physical = &dummy_phys;
   dev.vk.alloc = *vk_default_allocator();
   VkQueryPool huge_pool = VK_NULL_HANDLE;
   VkQueryPoolCreateInfo huge_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 0x30000000u,
   };
   assert(hk_CreateQueryPool(hk_device_to_handle(&dev), &huge_ci, NULL,
                             &huge_pool) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(huge_pool == VK_NULL_HANDLE);
   mtx_destroy(&dummy_inst.debug_report.callbacks_mutex);
   mtx_destroy(&dummy_inst.debug_utils.callbacks_mutex);

   /* Dispatched immediate writes must drain imm_write_query_ranges and
    * imm_write_query_untracked after promoting them into query_access_*,
    * so a later non-query immediate write that rotates to another stream
    * does not inherit stale already-dispatched query ranges or untracked state. */
   {
      struct hk_cmd_buffer *imm_cmd = calloc(1, sizeof(*imm_cmd));
      assert(imm_cmd);
      imm_cmd->vk.base.device = &dev.vk;

      struct hk_cs imm_a, imm_b, imm_c;
      init_cdm_cs(&imm_a);
      init_cdm_cs(&imm_b);
      init_cdm_cs(&imm_c);
      imm_a.sync.seq = 1;
      imm_b.sync.seq = 2;
      imm_c.sync.seq = 3;
      hk_drm_attachment_set_init(&imm_a.compute_attachments);
      hk_drm_attachment_set_init(&imm_b.compute_attachments);
      hk_drm_attachment_set_init(&imm_c.compute_attachments);

      struct util_dynarray writes = UTIL_DYNARRAY_INIT;
      struct libagx_imm_write w = {
         .address = 0x100000,
         .value = 1,
      };
      util_dynarray_append(&writes, w);

      /* Same-stream dispatch promotes the query range and clears pending
       * imm_write_query_ranges so a later rotation stays query-free. */
      hk_cs_note_imm_write_query_range(&imm_a, 8, 32, 8);
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_a, &writes);
      assert(imm_a.query_access_ranges.size > 0);
      assert(hk_query_stamps_conflict(&dev, &q2, 24, &imm_a));
      assert(imm_a.imm_write_query_ranges.size == 0);
      assert(!imm_a.imm_write_query_untracked);

      /* Later non-query write rotating imm_a -> imm_b must not copy imm_a's
       * already-dispatched query range onto imm_b. */
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_b, &writes);
      assert(imm_b.query_access_ranges.size == 0);
      assert(!imm_b.query_access_untracked);
      assert(!hk_query_stamps_conflict(&dev, &q2, 24, &imm_b));
      assert(imm_b.imm_write_query_ranges.size == 0);
      assert(!imm_b.imm_write_query_untracked);

      /* Untracked imm_write_query_untracked dispatched across a rotation
       * imm_a -> imm_b must drain on imm_b too so a further rotation to imm_c
       * does not mark imm_c untracked. */
      imm_a.imm_write_query_untracked = true;
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_b, &writes);
      assert(!imm_a.imm_write_query_untracked);
      assert(imm_b.query_access_untracked);
      assert(!imm_b.imm_write_query_untracked);

      hk_finish_dispatched_imm_writes(imm_cmd, &imm_b, &imm_c, &writes);
      assert(!imm_c.query_access_untracked);
      assert(!imm_c.imm_write_query_untracked);
      assert(!hk_query_stamps_conflict(&dev, &q2, 24, &imm_c));

      util_dynarray_fini(&writes);
      util_dynarray_fini(&imm_a.query_access_ranges);
      util_dynarray_fini(&imm_a.imm_write_query_ranges);
      util_dynarray_fini(&imm_b.query_access_ranges);
      util_dynarray_fini(&imm_b.imm_write_query_ranges);
      util_dynarray_fini(&imm_c.query_access_ranges);
      util_dynarray_fini(&imm_c.imm_write_query_ranges);
      free(imm_cmd);
   }

   /* Query-access CDM stream isolation helpers: user compute dispatches must
    * not piggyback onto a query-access CDM stream, and bound query meta
    * operations must close a query-free user compute stream while keeping
    * back-to-back query meta commands coalesced. */
   {
      struct hk_cmd_buffer *qcmd = calloc(1, sizeof(*qcmd));
      assert(qcmd);
      qcmd->vk.base.device = &dev.vk;
      list_inithead(&qcmd->control_streams);

      uint32_t qcs_buf[64];
      struct hk_cs qcs;
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.stats.calls = 1;
      qcmd->current_cs.cs = &qcs;

      assert(!hk_cs_has_query_access(NULL));
      assert(!hk_cs_has_query_access(&qcs));

      /* Query-free stream is left open by hk_cmd_split_query_access_cs(). */
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);

      /* Bound query meta splits a query-free user compute stream when
       * NO_QUERY_ACCESS is supported, unless pool_handle == 0 or pin_cs. */
      dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_compute_before_query_access(qcmd, 0);
      assert(qcmd->current_cs.cs == &qcs);

      qcmd->sync.pin_cs = true;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->sync.pin_cs = false;

      qcs.stats.calls = 0;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      qcs.stats.calls = 1;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == NULL);

      /* Already query-access stream stays coalesced across back-to-back query
       * meta commands, and is split when a user compute dispatch arrives. */
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.stats.calls = 1;
      hk_cs_note_query_range(&qcs, 8, 32, 8);
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;

      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      qcmd->in_meta = true;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->in_meta = false;

      qcmd->sync.pin_cs = true;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->sync.pin_cs = false;

      dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      /* Untracked and pending imm_write query access also trigger splitting. */
      util_dynarray_fini(&qcs.query_access_ranges);
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.query_access_untracked = true;
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      hk_cs_note_imm_write_query_range(&qcs, 8, 32, 8);
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);
      util_dynarray_fini(&qcs.imm_write_query_ranges);

      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.imm_write_query_untracked = true;
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      free(qcmd);
   }

   hk_query_stamps_finish(&dev);
   check_results_bounds();
   check_reset_oob();
   check_begin_indexed_oob();
   check_copy_agx2_bounds();
   check_victim_not_ready();
   puts("hk_query_stamps: ok");
   return 0;
}
