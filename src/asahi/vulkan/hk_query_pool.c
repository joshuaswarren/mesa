/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_query_pool.h"
#include "hk_query_oq.h"
#include "hk_frame_anatomy.h"

#include <errno.h>
#include <xf86drm.h>

#include "agx_compile.h"
#include "agx_pack.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_queue.h"
#include "hk_pipeline_statistics_core.h"
#include "hk_queue.h"
#include "hk_shader.h"
#include "hk_acceleration_structure.h"

#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_enum_to_str.h"

#include "asahi/lib/agx_bo.h"
#include "asahi/libagx/libagx.h"
#include "asahi/libagx/query.h"
#include "asahi/libagx/gen1_as.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include "drm-uapi/asahi_drm.h"
#include "c11/threads.h"
#include "util/os_time.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

struct hk_query_report {
   uint64_t value;
};
static_assert(sizeof(struct hk_query_report) == sizeof(uint64_t),
              "CPU result ABI requires contiguous u64 reports");

static inline bool
hk_has_available(const struct hk_query_pool *pool)
{
   return pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP;
}

static inline bool
hk_is_acceleration_structure_query(VkQueryType type)
{
   return type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR ||
          type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR ||
          type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR ||
          type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR;
}

static inline void *
hk_query_pool_map(const struct hk_query_pool *pool)
{
   if (likely(pool->bo_map))
      return pool->bo_map;
   return pool->bo ? agx_bo_map(pool->bo) : NULL;
}

static uint16_t *
hk_pool_oq_index_ptr(const struct hk_query_pool *pool)
{
   /* A pool whose BO allocation failed (every BO creation fails once the VM
    * is lost) reaches here from hk_CreateQueryPool's error path. */
   void *map = hk_query_pool_map(pool);
   return map ? (uint16_t *)((char *)map + pool->query_start) : NULL;
}

static inline bool
hk_query_type_supported(VkQueryType type)
{
   switch (type) {
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_TIMESTAMP:
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      return true;
   default:
      return hk_is_acceleration_structure_query(type);
   }
}

static inline bool
hk_query_range_valid(const struct hk_query_pool *pool, uint32_t first,
                     uint32_t count)
{
   return first <= pool->vk.query_count &&
          count <= pool->vk.query_count - first;
}

static uint32_t
hk_reports_per_query(struct hk_query_pool *pool)
{
   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_TIMESTAMP:
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
      return 1;
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      return util_bitcount(pool->vk.pipeline_statistics);
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      // Primitives succeeded and primitives needed
      return 2;
   default:
      return 0;
   }
}

static uint64_t
hk_query_available_size(const struct hk_query_pool *pool)
{
   return sizeof(uint32_t) << pool->avail_shift;
}

static uint64_t
hk_query_available_offset(struct hk_query_pool *pool, uint32_t query)
{
   assert(hk_has_available(pool));
   assert(query < pool->vk.query_count);
   return (uint64_t)query * hk_query_available_size(pool);
}

static uint64_t
hk_query_available_addr(struct hk_query_pool *pool, uint32_t query)
{
   return pool->bo->va->addr + hk_query_available_offset(pool, query);
}

/* The availability slot of a query, nonzero once available. A 64-bit slot
 * holds 1 when a queued store made the query available and a retirement
 * timestamp when the kernel did (hk_cmd_end_query_stamped()). */
static uint64_t
hk_query_available_value(struct hk_query_pool *pool, uint32_t query)
{
   void *slot = (char *)hk_query_pool_map(pool) +
                hk_query_available_offset(pool, query);
   if (pool->avail_shift)
      return p_atomic_read((uint64_t *)slot);
   return p_atomic_read((uint32_t *)slot);
}

static void
hk_query_set_available_host(struct hk_query_pool *pool, uint32_t query,
                            bool available)
{
   void *slot = (char *)hk_query_pool_map(pool) +
                hk_query_available_offset(pool, query);
   if (pool->avail_shift)
      *(uint64_t *)slot = available;
   else
      *(uint32_t *)slot = available;
}

static uint64_t
hk_query_offset(struct hk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return pool->query_start + query * pool->query_stride;
}

static uint64_t
hk_query_report_addr(struct hk_device *dev, struct hk_query_pool *pool,
                     uint32_t query)
{
   if (pool->oq_queries) {
      uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
      return dev->occlusion_queries.bo->va->addr +
             (oq_index[query] * sizeof(uint64_t));
   } else {
      return pool->bo->va->addr + hk_query_offset(pool, query);
   }
}

static struct hk_query_report *
hk_query_report_map(struct hk_device *dev, struct hk_query_pool *pool,
                    uint32_t query)
{
   if (pool->oq_queries) {
      if (!dev->occlusion_queries.bo)
         return NULL;
      uint64_t *queries = (uint64_t *)agx_bo_map(dev->occlusion_queries.bo);
      uint16_t *oq_index = hk_pool_oq_index_ptr(pool);

      if (!queries || !oq_index || oq_index[query] == LIBAGX_QUERY_INDEX_UNUSED)
         return NULL;

      return (struct hk_query_report *)&queries[oq_index[query]];
   } else {
      char *map = hk_query_pool_map(pool);
      return map ? (void *)(map + hk_query_offset(pool, query)) : NULL;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteAccelerationStructuresPropertiesKHR(
   VkCommandBuffer commandBuffer, uint32_t accelerationStructureCount,
   const VkAccelerationStructureKHR *pAccelerationStructures,
   VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t kind;
   switch (queryType) {
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
      kind = 0;
      break;
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
      kind = 1;
      break;
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
      kind = 2;
      break;
   default:
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   const bool soft_as = !dev->g17p_native_as && !dev->m5_native_as &&
                        dev->vk.as_build_ops != NULL;
   if ((!dev->g17p_native_as && !dev->m5_native_as && !soft_as) ||
       pool->vk.query_type != queryType ||
       firstQuery > pool->vk.query_count ||
       accelerationStructureCount > pool->vk.query_count - firstQuery) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!accelerationStructureCount)
      return;
   hk_cmd_split_compute_before_query_access(cmd, pool->handle);
   if (!hk_query_command_cs(cmd))
      return;
   for (uint32_t i = 0; i < accelerationStructureCount; ++i) {
      VK_FROM_HANDLE(vk_acceleration_structure, as, pAccelerationStructures[i]);
      if (soft_as) {
         hk_soft_as_write_property(commandBuffer, as, queryType,
                                   hk_query_report_addr(dev, pool, firstQuery + i));
      } else if (dev->g17p_native_as) {
         uint64_t metadata = hk_gen1_as_metadata_addr(cmd, as);
         if (!metadata)
            return;
         libagx_gen1_as_property(cmd, agx_1d(1), AGX_BARRIER_ALL,
            vk_acceleration_structure_get_va(as),
            metadata, hk_query_report_addr(dev, pool, firstQuery + i),
            queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR ? 0 :
            queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR ? 1 :
            queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR ? 2 : 3);
      } else {
         libagx_agx3_as_property(cmd, agx_1d(1), AGX_BARRIER_ALL,
            ALIGN_POT(vk_acceleration_structure_get_va(as), UINT64_C(1024)),
            hk_query_report_addr(dev, pool, firstQuery + i), kind);
      }
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      /* Acceleration-structure property pools have no kernel timestamp
       * binding (pool->handle), so this store touches nothing the kernel
       * publishes. */
      hk_queue_write(cmd, hk_query_available_addr(pool, firstQuery + i), 1, false);
   }
}

static void
hk_note_dispatched_imm_write_queries(struct hk_cs *cs)
{
   if (cs->imm_write_query_untracked) {
      cs->query_access_untracked = true;
      cs->imm_write_query_untracked = false;
   }
   util_dynarray_foreach(&cs->imm_write_query_ranges,
                         struct hk_query_access_range, r) {
      hk_cs_note_query_range(cs, r->handle, r->start_B, r->end_B - r->start_B);
   }
   util_dynarray_clear(&cs->imm_write_query_ranges);
}

void
hk_finish_dispatched_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                struct hk_cs *dst,
                                struct util_dynarray *writes)
{
   if (dst != cs) {
      if (dst->sync.heap_reset_only)
         hk_sync_promote_heap_reset(cmd, dst);
      hk_sync_inherit_stream(cmd, dst, cs);
      if (cmd->sync.in_pass_marker_cs == cs)
         cmd->sync.in_pass_marker_cs = dst;
      if (cs->imm_write_query_untracked) {
         dst->imm_write_query_untracked = true;
         cs->imm_write_query_untracked = false;
      }
      if (cs->imm_write_query_ranges.size) {
         if (!dst->imm_write_query_ranges.data)
            dst->imm_write_query_ranges = UTIL_DYNARRAY_INIT;
         util_dynarray_append_dynarray(&dst->imm_write_query_ranges,
                                       &cs->imm_write_query_ranges);
         util_dynarray_clear(&cs->imm_write_query_ranges);
      }
   }
   util_dynarray_foreach(writes, struct libagx_imm_write, write) {
      if (write->kind == LIBAGX_IMM_WRITE_HEAP_RESET) {
         hk_drm_attachment_set_add(&dst->compute_attachments, write->address,
                                   sizeof(struct poly_heap));
         hk_drm_attachment_set_add(&dst->compute_attachments,
                                   write->address + write->value,
                                   sizeof(uint32_t));
      } else {
         hk_drm_attachment_set_add(&dst->compute_attachments, write->address,
                                   sizeof(write->value));
      }
   }
   hk_note_dispatched_imm_write_queries(dst);
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   /* As soon as we mark a query available, it needs to be available system
    * wide, otherwise a CPU-side get result can query. As such, we cache flush
    * before and then let coherency works its magic. Without this barrier, we
    * get flakes in
    *
    * dEQP-VK.query_pool.occlusion_query.get_results_conservative_size_64_wait_query_without_availability_draw_triangles_discard
    *
    * Non-query immediate data writes (buffer markers and coalesced 4B buffer
    * updates) do not set imm_writes_need_flush and avoid the redundant flush.
    */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);
   /* Detach the queued writes before emitting so recursive lookups or error
    * paths cannot re-enter or double-drain this stream. */
   struct util_dynarray writes = cs->imm_writes;
   cs->imm_writes = UTIL_DYNARRAY_INIT;
   const bool need_flush = cs->imm_writes_need_flush;
   const bool ordered = cs->imm_writes_ordered;
   cs->imm_writes_need_flush = false;
   cs->imm_writes_ordered = false;

   if (cs->sync.heap_reset_only) {
      bool heap_only = !need_flush;
      util_dynarray_foreach(&writes, struct libagx_imm_write, w) {
         if (w->kind != LIBAGX_IMM_WRITE_HEAP_RESET) {
            heap_only = false;
            break;
         }
      }
      if (!heap_only)
         hk_sync_promote_heap_reset(cmd, cs);
   }

   if (need_flush)
      hk_cdm_cache_flush(dev, cs);

   perf_debug(cmd, "Queued writes");

   uint32_t count =
      util_dynarray_num_elements(&writes, struct libagx_imm_write);
   assert(count > 0);

   uint64_t params = hk_pool_upload(cmd, writes.data, writes.size, 16);
   if (vk_command_buffer_has_error(&cmd->vk)) {
      util_dynarray_fini(&writes);
      return;
   }

   /* Hold deferred clears across the precompiled dispatch so the stream getter
    * cannot flush a render clear and recursively finalize/destroy `cs`. Also
    * clear imm_write_recording so the helper dispatch acquires its stream as
    * normal compute work. */
   const bool saved_hold = cmd->state.deferred_clear_hold;
   const bool saved_imm_rec = cmd->state.imm_write_recording;
   cmd->state.deferred_clear_hold = true;
   cmd->state.imm_write_recording = false;

   /* A deferred stream (hk_query_oq.c) is judged at the end of the command
    * buffer, when it is no longer current: a post-graphics dispatch would
    * open a new stream after every later command, a query copy or reset
    * included. Write into the stream itself, as native AGX3 and general CS
    * immediate writes do. */
   const bool pin = agx_chip_native_agx3(dev->dev.chip) ||
                    cs != cmd->current_cs.post_gfx;
   if (pin) {
      /* End-of-stream writes belong to this exact stream. Pin it while the
       * common helper obtains its CDM stream so writes stay ordered in place. */
      struct hk_cs *saved = cmd->current_cs.cs;
      bool pinned = cmd->sync.pin_cs;
      cmd->current_cs.cs = cs;
      cmd->sync.pin_cs = true;
      if (ordered && count > 1) {
         libagx_write_u32s_ordered(cmd, agx_1d(1), AGX_BARRIER_ALL, params,
                                   count);
      } else {
         libagx_write_u32s(cmd, agx_1d(count), AGX_BARRIER_ALL, params);
      }
      struct hk_cs *dst = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
      cmd->current_cs.cs = (saved == cs) ? dst : saved;
      if (dst != cs && cmd->current_cs.post_gfx == cs)
         cmd->current_cs.post_gfx = dst;
      cmd->sync.pin_cs = pinned;
      cmd->state.imm_write_recording = saved_imm_rec;
      cmd->state.deferred_clear_hold = saved_hold;

      if (!vk_command_buffer_has_error(&cmd->vk))
         hk_finish_dispatched_imm_writes(cmd, cs, dst, &writes);
      util_dynarray_fini(&writes);
      return;
   }

   /* Preserve pure heap-reset classification while the helper reacquires
    * post_gfx to emit this stream's own ring-heap-slot reset write. Any
    * non-heap write or cache flush already promoted cs above. */
   const bool saved_heap_rec = cmd->sync.heap_reset_recording;
   cmd->sync.heap_reset_recording = cs->sync.heap_reset_only;
   if (ordered && count > 1) {
      libagx_write_u32s_ordered(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_POSTGFX,
                                params, count);
   } else {
      libagx_write_u32s(cmd, agx_1d(count), AGX_BARRIER_ALL | AGX_POSTGFX,
                        params);
   }
   cmd->sync.heap_reset_recording = saved_heap_rec;
   struct hk_cs *dst = cmd->current_cs.post_gfx ? cmd->current_cs.post_gfx : cs;
   cmd->state.imm_write_recording = saved_imm_rec;
   cmd->state.deferred_clear_hold = saved_hold;
   if (!vk_command_buffer_has_error(&cmd->vk))
      hk_finish_dispatched_imm_writes(cmd, cs, dst, &writes);
   util_dynarray_fini(&writes);
}

void
hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_stamp_copy *copies, unsigned count)
{
   assert(cs->type == HK_CS_CDM && count > 0);
   assert(cs == cmd->current_cs.cs);

   perf_debug(cmd, "Timestamp copies");

   struct agx_ptr params =
      hk_pool_alloc(cmd, count * sizeof(struct libagx_timestamp_copy), 16);
   if (!params.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   struct libagx_timestamp_copy *pairs = params.cpu;
   for (unsigned i = 0; i < count; ++i) {
      /* Only timestamp queries are copied (agx_timestamp_req::event). */
      assert(copies[i].src.addr && !copies[i].src.event && copies[i].dst.addr);
      pairs[i] = (struct libagx_timestamp_copy){
         .dest = copies[i].dst.addr,
         .src = copies[i].src.addr,
      };
   }

   /* One launch, then one flush for all of them. */
   libagx_copy_timestamps(cmd, agx_1d(count), AGX_BARRIER_ALL, params.gpu);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* Both words are query memory the launch accesses. */
   struct hk_cs *launch = cmd->current_cs.cs;
   for (unsigned i = 0; i < count; ++i) {
      hk_cmd_note_query_range(cmd, launch, copies[i].src.handle,
                              copies[i].src.offset_B, sizeof(uint64_t));
      hk_cmd_note_query_range(cmd, launch, copies[i].dst.handle,
                              copies[i].dst.offset_B, sizeof(uint64_t));
   }
}

/* Free the geometry heap whose descriptor is at heap_addr after this pass,
 * recording in the slot's dev->rodata.heap_overflow word whether an allocation
 * of the pass ran past it (LIBAGX_IMM_WRITE_HEAP_RESET; hk_check_status()
 * handles it). */
void
hk_queue_reset_heap(struct hk_cmd_buffer *cmd, uint64_t heap_addr)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool fresh_ring_reset =
      !cmd->current_cs.post_gfx && cmd->sync.pass_heap_slot != 0;
   cmd->sync.heap_reset_recording = fresh_ring_reset;
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.post_gfx, true);
   cmd->sync.heap_reset_recording = false;
   if (!cs)
      return;
   if (!fresh_ring_reset && cs->sync.heap_reset_only)
      hk_sync_promote_heap_reset(cmd, cs);

   /* Each slot reports into its own word, so the driver knows which slot
    * overflowed (hk_device_grow_geometry_heap()). */
   const uint64_t slot =
      (heap_addr - dev->rodata.heap) / sizeof(struct poly_heap);
   assert(heap_addr >= dev->rodata.heap && slot < HK_HEAP_SLOTS);
   const struct libagx_imm_write imm = {
      .address = heap_addr,
      .value = (uint32_t)(dev->rodata.heap_overflow_addr +
                          slot * sizeof(uint32_t) - heap_addr),
      .kind = LIBAGX_IMM_WRITE_HEAP_RESET,
   };
   if (!cs->imm_writes.data)
      cs->imm_writes = UTIL_DYNARRAY_INIT;
   util_dynarray_append(&cs->imm_writes, imm);
}

void
hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
               bool after_gfx)
{
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
      cmd, after_gfx ? &cmd->current_cs.post_gfx : &cmd->current_cs.cs, true);
   if (!cs)
      return;

   /* TODO: Generalize this mechanism suitably */
   if (after_gfx) {
      struct libagx_imm_write imm = {.address = address, .value = value};

      if (!cs->imm_writes.data) {
         cs->imm_writes = UTIL_DYNARRAY_INIT;
      }

      util_dynarray_append(&cs->imm_writes, imm);
      cs->imm_writes_need_flush = true;
      return;
   }

   /* As soon as we mark a query available, it needs to be available system
    * wide, otherwise a CPU-side get result can query. As such, we cache flush
    * before and then let coherency works its magic. Without this barrier, we
    * get flakes in
    *
    * dEQP-VK.query_pool.occlusion_query.get_results_conservative_size_64_wait_query_without_availability_draw_triangles_discard
    */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_cdm_cache_flush(dev, cs);

   perf_debug(cmd, "Queued write");
   if (agx_chip_native_agx3(dev->dev.chip)) {
      hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs, address,
                             sizeof(value), value);
      return;
   }

   libagx_write_u32(cmd, agx_1d(1), AGX_BARRIER_ALL, address, value);
}

/* Publish @value after the pre-graphics helpers already recorded for the
 * current render, in the same stream. */
static void
hk_queue_write_pre_gfx(struct hk_cmd_buffer *cmd, uint64_t address,
                       uint32_t value)
{
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   if (!cs)
      return;

   /* Make the producers' counters visible before the availability word, as
    * hk_queue_write() does. */
   hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
   libagx_write_u32(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, address,
                    value);
}

static void
hk_queue_query_available_write(struct hk_cmd_buffer *cmd,
                               struct hk_query_pool *pool, uint32_t query,
                               uint32_t value, bool after_gfx)
{
   /* A post-graphics availability stream writes only query memory: classify
    * it as HK_SYNC_STAMP so application pipeline barriers do not stall later
    * graphics or compute work behind it, while query commands, timestamps,
    * and events still order after it (hk_sync.h). */
   const uint8_t saved_kind = cmd->sync.kind_override;
   if (after_gfx)
      cmd->sync.kind_override = HK_SYNC_STAMP;
   hk_queue_write(cmd, hk_query_available_addr(pool, query), value, after_gfx);
   cmd->sync.kind_override = saved_kind;
   if (!pool->handle || vk_command_buffer_has_error(&cmd->vk))
      return;

   const uint64_t offset_B = hk_query_available_offset(pool, query);
   const uint64_t size_B = hk_query_available_size(pool);
   if (after_gfx) {
      hk_cmd_note_imm_write_query_range(cmd, cmd->current_cs.post_gfx,
                                        pool->handle, offset_B, size_B);
   } else {
      hk_cmd_note_query_range(cmd, cmd->current_cs.cs, pool->handle, offset_B,
                              size_B);
   }
}

static void
hk_cmd_end_query_stamped(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                         uint32_t query)
{
   struct hk_cs *render = cmd->current_cs.gfx;
   const uint64_t offset_B = hk_query_available_offset(pool, query);

   /* Fast path: stage up to 3 availability writes inline on the active render
    * stream so single-render command buffers never allocate and discard a
    * post_gfx CDM stream and its 64 KiB control-stream root. */
   if (!cmd->current_cs.post_gfx &&
       (!cmd->state.oq_pending_render ||
        cmd->state.oq_pending_render == render) &&
       render->oq_pending_count < ARRAY_SIZE(render->oq_pending) &&
       offset_B <= UINT32_MAX) {
      render->oq_pending[render->oq_pending_count++] = (struct hk_oq_pending){
         .avail_addr = hk_query_available_addr(pool, query),
         .handle = pool->handle,
         .offset_B = (uint32_t)offset_B,
         .avail_size = (uint8_t)hk_query_available_size(pool),
      };
      cmd->state.oq_pending_render = render;
      return;
   }

   hk_flush_oq_pending(cmd);

   const uint32_t render_seq = render->sync.seq;
   const bool saved_oq_single = cmd->sync.oq_single_render_post_gfx;
   cmd->sync.oq_single_render_post_gfx = true;
   hk_queue_query_available_write(cmd, pool, query, 1, true);
   cmd->sync.oq_single_render_post_gfx = saved_oq_single;

   struct hk_cs *cs = cmd->current_cs.post_gfx;
   if (!cs || vk_command_buffer_has_error(&cmd->vk))
      return;

   if (offset_B > UINT32_MAX)
      return;

   if (!cs->oq_stamps.data)
      cs->oq_stamps = UTIL_DYNARRAY_INIT;

   const struct hk_oq_stamp stamp = {
      .handle = pool->handle,
      .offset_B = (uint32_t)offset_B,
      .render_seq = render_seq,
   };
   util_dynarray_append(&cs->oq_stamps, stamp);
}

/* Mark the stream that received a query copy or reset (query_access), and
 * record the words it touches in a kernel-bound timestamp buffer so
 * submission can still set DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS when none of
 * them has a host publication pending. Pools without a binding have no such
 * words. */
static void
hk_note_query_access(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                     uint32_t first_index, uint32_t num_queries)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   if (!cs)
      return;

   cs->query_access = true;
   if (!pool->handle || !num_queries || !hk_cmd_tracks_query_ranges(cmd))
      return;

   if (hk_has_available(pool)) {
      hk_cs_note_query_range(
         cs, pool->handle, hk_query_available_offset(pool, first_index),
         (uint64_t)num_queries * hk_query_available_size(pool));
   } else if (pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP) {
      hk_cs_note_query_range(cs, pool->handle,
                             hk_query_offset(pool, first_index),
                             (uint64_t)num_queries * pool->query_stride);
   } else {
      cs->query_access_untracked = true;
   }
}

static VkResult hk_ensure_occlusion_query(struct hk_device *dev,
                                          struct hk_query_pool *pool,
                                          uint32_t query);

/* See hk_graphics_state::occlusion. */
static void
hk_oq_end_segment(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (!gfx->occlusion.in_segment)
      return;

   for (unsigned i = 0; i < gfx->occlusion.active_count; ++i) {
      /* The segment's count goes to the query's own counter, so it needs one
       * now even if no draw assigned it (hk_ensure_occlusion_query_for_draw). */
      struct hk_query_pool *pool = gfx->occlusion.active[i].pool;
      const uint32_t query = gfx->occlusion.active[i].query;
      VkResult result =
         hk_ensure_occlusion_query(hk_cmd_buffer_device(cmd), pool, query);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      const uint32_t merge =
         p_atomic_read(&hk_pool_oq_index_ptr(pool)[query]) |
         (gfx->occlusion.segment << 16);
      util_dynarray_append(&cmd->oq_merges, merge);
      gfx->occlusion.active[i].overlapped = true;
   }
   gfx->occlusion.in_segment = false;
}

/* Point draws at what the active queries now need. */
static void
hk_oq_select_counter(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   gfx->occlusion.pending_pool = NULL;
   if (gfx->occlusion.active_count == 0) {
      gfx->occlusion.mode = AGX_VISIBILITY_MODE_NONE;
   } else if (gfx->occlusion.active_count == 1) {
      /* Draws count into the query's counter; the first draw assigns it if
       * nothing has yet. */
      struct hk_query_pool *pool = gfx->occlusion.active[0].pool;
      const uint32_t query = gfx->occlusion.active[0].query;
      const uint16_t index = p_atomic_read(&hk_pool_oq_index_ptr(pool)[query]);
      if (index != LIBAGX_QUERY_INDEX_UNUSED) {
         gfx->occlusion.index = index;
      } else {
         gfx->occlusion.pending_pool = pool;
         gfx->occlusion.pending_query = query;
      }
      gfx->occlusion.mode = gfx->occlusion.active[0].precise
                               ? AGX_VISIBILITY_MODE_COUNTING
                               : AGX_VISIBILITY_MODE_BOOLEAN;
   } else {
      const uint64_t zero = 0;
      unsigned index;
      VkResult result = hk_descriptor_table_add(
         dev, &dev->occlusion_queries, &zero, sizeof(zero), &index);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }

      const uint16_t segment = index;
      util_dynarray_append(&cmd->oq_segments, segment);
      gfx->occlusion.segment = segment;
      gfx->occlusion.in_segment = true;
      gfx->occlusion.index = segment;
      gfx->occlusion.mode = AGX_VISIBILITY_MODE_COUNTING;
   }
}

void
hk_flush_oq_merges(struct hk_cmd_buffer *cmd)
{
   const unsigned count =
      util_dynarray_num_elements(&cmd->oq_merges, uint32_t);
   /* A query still active at the previous flush ends overlapped with no
    * merge left: its availability still waits here. */
   if (!count && !cmd->oq_merged_available.size)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t kind_override = cmd->sync.kind_override;

   /* The counters arrive when the render finishes. */
   cmd->sync.kind_override = HK_SYNC_ALL;
   hk_cmd_buffer_end_graphics(cmd);
   hk_cmd_buffer_end_compute(cmd);
   struct hk_cs *cs = hk_query_command_cs(cmd);
   const uint64_t merges =
      cs && count
         ? hk_pool_upload(cmd, cmd->oq_merges.data, count * sizeof(uint32_t), 4)
         : 0;
   if (!cs || (count && !merges)) {
      cmd->sync.kind_override = kind_override;
      return;
   }

   if (count) {
      struct libagx_merge_occlusion_args info = {
         .results = dev->occlusion_queries.bo->va->addr,
         .merges = merges,
         .count = count,
      };
      libagx_merge_occlusion_struct(cmd, agx_1d(1), AGX_BARRIER_ALL, info);
   }
   /* The merged counters and availability words are not recorded as ranges */
   if (cmd->current_cs.cs) {
      cmd->current_cs.cs->query_access = true;
      cmd->current_cs.cs->query_access_untracked = true;
   }

   util_dynarray_foreach(&cmd->oq_merged_available, uint64_t, address)
      hk_queue_write(cmd, *address, 1, false);

   /* Draws into a query that is still active must not race the addition. */
   hk_sync_after_stream(cmd, cmd->current_cs.cs ? cmd->current_cs.cs : cs,
                        HK_SYNC_ALL);

   cmd->sync.kind_override = kind_override;
   util_dynarray_clear(&cmd->oq_merges);
   util_dynarray_clear(&cmd->oq_merged_available);
}

void
hk_release_oq_segments(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   util_dynarray_foreach(&cmd->oq_segments, uint16_t, segment)
      hk_descriptor_table_remove(dev, &dev->occlusion_queries, *segment);
   util_dynarray_clear(&cmd->oq_segments);
   util_dynarray_clear(&cmd->oq_merges);
   util_dynarray_clear(&cmd->oq_merged_available);
}

static void
hk_dispatch_query_reset(struct hk_cmd_buffer *cmd, uint32_t num_queries,
                        unsigned barrier, struct libagx_reset_query_args args)
{
   const unsigned variant = libagx_query_layout_variant(
      args.reports_per_query, args.availability != 0, args.oq_index != 0,
      args.availability_shift);
   libagx_reset_query_struct(cmd, agx_1d(num_queries), barrier, args, variant);
}

static void
emit_zero_queries_g17p(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                       uint32_t first_index, uint32_t num_queries,
                       bool set_available)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (first_index > pool->vk.query_count ||
       num_queries > pool->vk.query_count - first_index) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (num_queries == 0)
      return;

   if (pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP &&
       pool->vk.query_type != VK_QUERY_TYPE_OCCLUSION &&
       pool->vk.query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS &&
       pool->vk.query_type != VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT &&
       pool->vk.query_type != VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT &&
       pool->vk.query_type != VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT &&
       !hk_is_acceleration_structure_query(pool->vk.query_type)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const uint32_t reports = hk_reports_per_query(pool);
   if (!reports || pool->query_stride !=
                      (uint64_t)reports * sizeof(struct hk_query_report) ||
       (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION &&
        pool->oq_queries != pool->vk.query_count)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* Use the same indexed batch as AGX2. The hardware counter heap is not
    * necessarily contiguous, so the kernel follows the pool's u16 remap.
    * Publishing availability is a separate operation when synthesizing
    * multiview results: the helper's strong barrier makes every zero report
    * visible before the following availability store. */
   const bool publish_available =
      set_available && hk_has_available(pool) &&
      hk_query_reset_publish_meta_fill(dev->dev.chip, pool->avail_shift);
   struct libagx_reset_query_args info = {
      .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
      .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                  : pool->bo->va->addr + pool->query_start,
      .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,
      .first_query = first_index,
      .reports_per_query = reports,
      .set_available = set_available && !publish_available,
      .availability_shift = pool->avail_shift,
   };
   struct drm_asahi_attachment reset_spans[2];
   uint32_t reset_span_count = 0;
   if (hk_has_available(pool)) {
      reset_spans[reset_span_count++] = (struct drm_asahi_attachment){
         .pointer = hk_query_available_addr(pool, first_index),
         .size = (uint64_t)num_queries * hk_query_available_size(pool),
      };
   }
   if (pool->oq_queries) {
      reset_spans[reset_span_count++] = (struct drm_asahi_attachment){
         .pointer = dev->occlusion_queries.bo->va->addr,
         .size = (uint64_t)AGX_MAX_OCCLUSION_QUERIES * sizeof(uint64_t),
      };
   } else {
      reset_spans[reset_span_count++] = (struct drm_asahi_attachment){
         .pointer = hk_query_report_addr(dev, pool, first_index),
         .size = (uint64_t)num_queries * pool->query_stride,
      };
   }
   hk_cmd_reserve_compute_attachments(cmd, reset_spans, reset_span_count);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   struct hk_cs *cs =
      set_available ? cmd->current_cs.cs : hk_cmd_buffer_get_cs(cmd, true);
   if (!set_available && !cs)
      return;
   if (!set_available && !cs->query_reset_pending && cs->stats.cmds) {
      /* Earlier copies may still be reading this pool. Only consecutive
       * resets can omit this dependency. */
      hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
      hk_cdm_cache_flush(dev, cs);
   }

   hk_dispatch_query_reset(
      cmd, num_queries,
      set_available ? AGX_BARRIER_ALL : AGX_BARRIER_OVERLAP, info);
   hk_note_query_access(cmd, pool, first_index, num_queries);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   cs = cmd->current_cs.cs;
   assert(cs);
   if (!set_available) {
      cs->query_reset_pending = true;
      cs->stats.query_reset_dispatches++;
      cs->stats.query_reset_queries += num_queries;
   }
   if (hk_has_available(pool)) {
      hk_drm_attachment_set_add(&cs->compute_attachments,
         hk_query_available_addr(pool, first_index),
         (uint64_t)num_queries * hk_query_available_size(pool));
   }
   if (pool->oq_queries) {
      /* A later-recorded command may assign a counter before this reset runs. */
      hk_drm_attachment_set_add(&cs->compute_attachments,
         dev->occlusion_queries.bo->va->addr,
         (uint64_t)AGX_MAX_OCCLUSION_QUERIES * sizeof(uint64_t));
   } else {
      hk_drm_attachment_set_add(&cs->compute_attachments,
         hk_query_report_addr(dev, pool, first_index),
         (uint64_t)num_queries * pool->query_stride);
   }

   if (publish_available) {
      hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs,
         hk_query_available_addr(pool, first_index),
         (uint64_t)num_queries * hk_query_available_size(pool), 1);
      if (pool->handle && !vk_command_buffer_has_error(&cmd->vk)) {
         hk_cmd_note_query_range(
            cmd, cmd->current_cs.cs, pool->handle,
            hk_query_available_offset(pool, first_index),
            (uint64_t)num_queries * hk_query_available_size(pool));
      }
   }
}

static void
emit_zero_queries(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   perf_debug(cmd, "Query pool zero");

   if (!hk_query_range_valid(pool, first_index, num_queries) ||
       !hk_query_type_supported(pool->vk.query_type)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (num_queries == 0)
      return;

   if (hk_query_reset_batch_supported(dev->dev.chip)) {
      emit_zero_queries_g17p(cmd, pool, first_index, num_queries,
                             set_available);
      return;
   }

   const uint32_t reports = hk_reports_per_query(pool);
   if (!reports) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct libagx_reset_query_args info = {
      .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
      .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                  : pool->bo->va->addr + pool->query_start,
      .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,

      .first_query = first_index,
      .reports_per_query = reports,
      .set_available = set_available,
      .availability_shift = pool->avail_shift,
   };

   hk_dispatch_query_reset(cmd, num_queries, AGX_BARRIER_ALL, info);
   hk_note_query_access(cmd, pool, first_index, num_queries);
   if (!set_available && !vk_command_buffer_has_error(&cmd->vk) &&
       cmd->current_cs.cs) {
      cmd->current_cs.cs->stats.query_reset_dispatches++;
      cmd->current_cs.cs->stats.query_reset_queries += num_queries;
   }
}

static void
host_zero_queries(struct hk_device *dev, struct hk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   if (!num_queries || !hk_query_range_valid(pool, first_index, num_queries))
      return;

   char *pool_map = hk_query_pool_map(pool);
   if (!pool_map)
      return;
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      const struct hk_pipeline_statistics_layout layout = {
         .query_count = pool->vk.query_count,
         .reports_per_query = hk_reports_per_query(pool),
         .query_start_B = pool->query_start,
         .query_stride_B = pool->query_stride,
         .size_B = pool->query_start +
                   ((uint64_t)pool->vk.query_count * pool->query_stride),
      };
      hk_pipeline_statistics_reset_host(pool_map, &layout, first_index,
                                        num_queries, set_available);
      return;
   }

   const bool has_avail = hk_has_available(pool);
   if (has_avail) {
      const uint64_t avail_size = hk_query_available_size(pool);
      char *avail_dst = pool_map + hk_query_available_offset(pool, first_index);
      if (!set_available) {
         memset(avail_dst, 0, (size_t)num_queries * (size_t)avail_size);
      } else if (pool->avail_shift) {
         uint64_t *slots = (uint64_t *)avail_dst;
         for (uint32_t i = 0; i < num_queries; ++i)
            slots[i] = 1;
      } else {
         uint32_t *slots = (uint32_t *)avail_dst;
         for (uint32_t i = 0; i < num_queries; ++i)
            slots[i] = 1;
      }
   }

   if (pool->oq_queries) {
      if (!p_atomic_read(&pool->oq_any_allocated))
         return;
      uint64_t *queries = (uint64_t *)agx_bo_map(dev->occlusion_queries.bo);
      const uint16_t *oq_index = (const uint16_t *)(pool_map + pool->query_start);
      for (uint32_t i = 0; i < num_queries; ++i) {
         const uint16_t idx = oq_index[first_index + i];
         if (idx != LIBAGX_QUERY_INDEX_UNUSED)
            queries[idx] = 0;
      }
      return;
   }

   static_assert(LIBAGX_QUERY_UNAVAILABLE == UINT64_MAX,
                 "bulk memset relies on 0xff byte fill for unavailable sentinel");
   const size_t report_bytes = (size_t)num_queries * (size_t)pool->query_stride;
   char *report_dst = pool_map + hk_query_offset(pool, first_index);
   memset(report_dst, (has_avail || set_available) ? 0x00 : 0xff, report_bytes);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_query_pool *pool;

   if (!hk_query_type_supported(pCreateInfo->queryType))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   bool occlusion = pCreateInfo->queryType == VK_QUERY_TYPE_OCCLUSION;
   bool timestamp = pCreateInfo->queryType == VK_QUERY_TYPE_TIMESTAMP;
   unsigned occlusion_queries = occlusion ? pCreateInfo->queryCount : 0;

   /* Counters are assigned on first use (hk_ensure_occlusion_query()), and
    * every pool of the device shares AGX_MAX_OCCLUSION_QUERIES of them. A
    * pool with more queries than that can never have all of them in use:
    * refuse it here, as an eager allocation would, rather than let a later
    * recording fail once its queries have taken the rest. */
   if (occlusion_queries > AGX_MAX_OCCLUSION_QUERIES) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "occlusion query pool of %u queries: the device "
                       "has %u counters",
                       occlusion_queries, AGX_MAX_OCCLUSION_QUERIES);
   }

   pool =
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Occlusion availability lives in 64-bit slots of a bound timestamp
    * buffer (hk_cmd_end_query_stamped()) on chips whose kernel writes them at
    * render retirement. */
   const bool stamped =
      occlusion && hk_oq_render_stamps_supported(&dev->dev);
   pool->avail_shift = stamped ? 1 : 0;

   /* We place the availability first and then data. Pipeline-statistics pools
    * use the independently tested 64-bit layout path so large query counts
    * cannot wrap a 32-bit BO size. */
   size_t bo_size = 0;
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      struct hk_pipeline_statistics_layout layout;
      if (!hk_pipeline_statistics_layout_init(
             pool->vk.query_count, pool->vk.pipeline_statistics, &layout) ||
          layout.size_B > SIZE_MAX) {
         vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      pool->query_start = layout.query_start_B;
      pool->query_stride = layout.query_stride_B;
      bo_size = layout.size_B;
   } else {
      pool->query_start = 0;
      if (hk_has_available(pool)) {
         pool->query_start =
            align64((uint64_t)pool->vk.query_count *
                       hk_query_available_size(pool),
                    sizeof(struct hk_query_report));
      }

      const uint32_t reports_per_query = hk_reports_per_query(pool);
      pool->query_stride =
         (uint64_t)reports_per_query * sizeof(struct hk_query_report);
   }

   if (pool->vk.query_count > 0) {
      if (pool->vk.query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS) {
         bo_size = pool->query_start;

         /* For occlusion queries, we stick the query index remapping here */
         if (occlusion_queries)
            bo_size += sizeof(uint16_t) * (size_t)pool->vk.query_count;
         else
            bo_size += pool->query_stride * (size_t)pool->vk.query_count;
      }

      /* Kernel timestamp requests carry a 32-bit byte offset. Validate the
       * addressable range up front so a created timestamp pool never fails
       * recording later, and fall back to queued availability stores for
       * oversized occlusion pools. */
      if (timestamp &&
          hk_query_offset(pool, pool->vk.query_count - 1) > UINT32_MAX) {
         vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      const bool can_bind_stamped =
         stamped &&
         hk_query_available_offset(pool, pool->vk.query_count - 1) <=
            UINT32_MAX;

      /* The kernel requires that timestamp buffers are SHARED */
      enum agx_bo_flags flags = AGX_BO_WRITEBACK;
      if (timestamp || can_bind_stamped)
         flags |= AGX_BO_SHARED;

      pool->bo = agx_bo_create(&dev->dev, bo_size, 0, flags, "Query pool");
      pool->bo_map = pool->bo ? agx_bo_map(pool->bo) : NULL;
      if (!pool->bo || !pool->bo_map) {
         hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool), pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      /* Timestamp buffers must be explicitly bound as such before we can use
       * them.
       */
      if (timestamp) {
         int ret = agx_bind_timestamps(&dev->dev, pool->bo, &pool->handle);
         if (ret) {
            hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool),
                                pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }

         assert(pool->handle && "handles are nonzero");
         hk_frame_anatomy_bind_pool(dev, pool->handle, agx_bo_map(pool->bo),
                                    pool->bo->size);
      }

      /* Without a binding, every query end keeps the queued store. */
      if (can_bind_stamped &&
          agx_bind_timestamps(&dev->dev, pool->bo, &pool->handle))
         pool->handle = 0;
   }

   uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
   assert(oq_index || !occlusion_queries);

   /* See hk_oq_submission_done(): only the native AGX3 path needs the
    * submission point. */
   if (occlusion_queries && agx_chip_native_agx3(dev->dev.chip)) {
      pool->oq_submit =
         vk_zalloc2(&dev->vk.alloc, pAllocator,
                    sizeof(*pool->oq_submit) * occlusion_queries, 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pool->oq_submit) {
         hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool), pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   /* Applications may reserve far more queries than they use. Keep the pool's
    * logical indices independent of the finite hardware counter heap, and
    * assign a counter only when a command needs one. */
   if (occlusion_queries)
      memset(oq_index, 0xff, occlusion_queries * sizeof(*oq_index));
   pool->oq_queries = occlusion_queries;

   if (pCreateInfo->flags & VK_QUERY_POOL_CREATE_RESET_BIT_KHR)
      host_zero_queries(dev, pool, 0, pool->vk.query_count, false);

   *pQueryPool = hk_query_pool_to_handle(pool);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyQueryPool(VkDevice device, VkQueryPool queryPool,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   if (!pool)
      return;

   if (pool->oq_queries && p_atomic_read(&pool->oq_any_allocated)) {
      uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
      for (unsigned i = 0; oq_index && i < pool->oq_queries; ++i) {
         if (oq_index[i] != LIBAGX_QUERY_INDEX_UNUSED)
            hk_descriptor_table_remove(dev, &dev->occlusion_queries,
                                       oq_index[i]);
      }
   }

   if (pool->handle) {
      hk_query_stamps_unbind(dev, pool->handle);
      hk_frame_anatomy_unbind_pool(dev, pool->handle);
      dev->dev.ops.bo_unbind_object(&dev->dev, pool->handle);
   }

   agx_bo_unreference(&dev->dev, pool->bo);
   vk_free2(&dev->vk.alloc, pAllocator, pool->oq_submit);
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
hk_ResetQueryPool(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
                  uint32_t queryCount)
{
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(hk_device, dev, device);

   if (!queryCount || !hk_query_range_valid(pool, firstQuery, queryCount))
      return;

   host_zero_queries(dev, pool, firstQuery, queryCount, false);

   for (uint32_t i = 0; pool->oq_submit && i < queryCount; i++)
      p_atomic_set(&pool->oq_submit[firstQuery + i].point, 0);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                     uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   perf_debug(cmd, "Reset query pool");

   /* The reset runs after every earlier use of the pool and before every
    * later one (Vulkan 1.4, 17.2): its result every later query command on
    * the queue observes without further synchronization. Zeroing is compute
    * on every generation.
    *
    * Only timestamp writes and query commands use timestamp queries, and both
    * order themselves after the reset (hk_query_reset_cs()), so nothing else
    * waits for it. The other query types are written by draws and dispatches
    * as well: everything after their reset waits on it. */
   if (!hk_query_range_valid(pool, firstQuery, queryCount) ||
       !hk_query_type_supported(pool->vk.query_type)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!queryCount)
      return;

   /* Additions recorded before the reset must not land after it. */
   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION)
      hk_flush_oq_merges(cmd);

   hk_cmd_split_compute_before_query_access(cmd, pool->handle);

   const bool stamps = pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP;
   cmd->sync.kind_override = stamps ? HK_SYNC_QRESET : HK_SYNC_ALL;
   cmd->state.query_reset_recording = true;
   struct hk_cs *cs = stamps ? hk_query_reset_cs(cmd) : hk_query_command_cs(cmd);
   if (cs) {
      cmd->sync.has_gpu_query_reset = true;
      emit_zero_queries(cmd, pool, firstQuery, queryCount, false);
   }
   cmd->state.query_reset_recording = false;
   cmd->sync.kind_override = 0;
   if (!cs)
      return;

   struct hk_cs *last = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
   if (stamps)
      hk_sync_query_reset_done(cmd, last);
   else
      hk_sync_after_stream(cmd, last, HK_SYNC_ALL);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                      VkPipelineStageFlags2 stage, VkQueryPool queryPool,
                      uint32_t query)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   hk_m5_pass_merge_end_ordered(cmd, "timestamp");
   hk_flush_deferred_clears(cmd);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP ||
       query >= pool->vk.query_count) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note(dev, "timestamp stage=0x%llx query=%u in_pass=%u",
                            (unsigned long long)stage, query,
                            cmd->state.gfx.render.tilebuffer.nr_samples != 0 &&
                               cmd->current_cs.gfx != NULL);
   }

   const uint64_t offset_B = hk_query_offset(pool, query);
   assert(!pool->handle || offset_B <= UINT32_MAX);
   const struct agx_timestamp_req req = {
      .addr = hk_query_report_addr(dev, pool, query),
      .handle = pool->handle,
      .offset_B = (uint32_t)offset_B,
   };

   /* The stamp rides on a command's native start or end timestamp; which
    * command, and what it must wait on, follows from the stage. */
   hk_sync_write_timestamp(cmd, stage, req);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* From the Vulkan spec:
    *
    *   "If vkCmdWriteTimestamp2 is called while executing a render pass
    *    instance that has multiview enabled, the timestamp uses N consecutive
    *    query indices in the query pool (starting at query) where N is the
    *    number of bits set in the view mask of the subpass the command is
    *    executed in. The resulting query values are determined by an
    *    implementation-dependent choice of one of the following behaviors:"
    *
    * In our case, only the first query is used, so we emit zeros for the
    * remaining queries, as described in the first behavior listed in the
    * Vulkan spec:
    *
    *   "The first query is a timestamp value and (if more than one bit is set
    *   in the view mask) zero is written to the remaining queries."
    */
   if (cmd->state.gfx.render.view_mask != 0) {
      const uint32_t num_queries =
         util_bitcount(cmd->state.gfx.render.view_mask);
      if (num_queries > 1) {
         if (num_queries - 1 > pool->vk.query_count - query - 1) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         emit_zero_queries(cmd, pool, query + 1, num_queries - 1, true);
      }
   }
}

static VkResult
hk_ensure_occlusion_query(struct hk_device *dev, struct hk_query_pool *pool,
                          uint32_t query)
{
   uint16_t *entry = &hk_pool_oq_index_ptr(pool)[query];
   if (p_atomic_read(entry) != LIBAGX_QUERY_INDEX_UNUSED)
      return VK_SUCCESS;

   const uint64_t zero = 0;
   unsigned index;
   VkResult result = hk_descriptor_table_add(
      dev, &dev->occlusion_queries, &zero, sizeof(zero), &index);
   if (result != VK_SUCCESS) {
      /* The recording fails with it (vk_command_buffer_set_error()), and an
       * application that submits it anyway loses the device. vk_errorf()
       * reaches only debug messengers in release builds: say why here. */
      mesa_loge_once("occlusion queries: all %u counters are assigned to "
                     "queries of live pools; a recording that begins one "
                     "more fails with %s",
                     AGX_MAX_OCCLUSION_QUERIES, vk_Result_to_str(result));
      return result;
   }

   /* Different command buffers may record the same query concurrently. Publish
    * one initialized counter and return any redundant allocation to the heap. */
   uint16_t previous =
      p_atomic_cmpxchg(entry, LIBAGX_QUERY_INDEX_UNUSED, (uint16_t)index);
   if (previous != LIBAGX_QUERY_INDEX_UNUSED)
      hk_descriptor_table_remove(dev, &dev->occlusion_queries, index);
   else
      p_atomic_set(&pool->oq_any_allocated, true);
   return VK_SUCCESS;
}

bool
hk_ensure_occlusion_query_for_draw(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_query_pool *pool = gfx->occlusion.pending_pool;
   if (!pool || gfx->occlusion.mode == AGX_VISIBILITY_MODE_NONE)
      return true;

   uint32_t query = gfx->occlusion.pending_query;
   VkResult result =
      hk_ensure_occlusion_query(hk_cmd_buffer_device(cmd), pool, query);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }

   gfx->occlusion.index = hk_pool_oq_index_ptr(pool)[query];
   gfx->occlusion.pending_pool = NULL;
   gfx->dirty |= HK_DIRTY_OCCLUSION;
   return true;
}

static void
hk_cmd_begin_end_query(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                       uint32_t query, uint32_t index,
                       VkQueryControlFlags flags, bool end)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool graphics = false, pre_gfx = false, overlapped = false;

   if (!hk_query_type_supported(pool->vk.query_type) ||
       query >= pool->vk.query_count) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      if (query >= pool->oq_queries) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      hk_cmd_mark_gfx_used(cmd);
      if (agx_chip_native_or_m5(dev->dev.chip)) {
         /* A reset precedes each legal query use and zeros any assigned
          * counter at execution time. An empty Begin/End pair therefore
          * only needs to publish availability, without reserving a counter. */
         cmd->state.gfx.occlusion.pending_pool = end ? NULL : pool;
         cmd->state.gfx.occlusion.pending_query = query;
      } else {
         VkResult result = hk_ensure_occlusion_query(dev, pool, query);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
         cmd->state.gfx.occlusion.index = oq_index[query];
      }

      if (agx_chip_native_agx3(dev->dev.chip)) {
         struct hk_graphics_state *gfx = &cmd->state.gfx;

         hk_oq_end_segment(cmd);
         if (end) {
            for (unsigned i = 0; i < gfx->occlusion.active_count; ++i) {
               if (gfx->occlusion.active[i].pool == pool &&
                   gfx->occlusion.active[i].query == query) {
                  overlapped = gfx->occlusion.active[i].overlapped;
                  gfx->occlusion.active[i] =
                     gfx->occlusion.active[--gfx->occlusion.active_count];
                  break;
               }
            }
         } else if (gfx->occlusion.active_count <
                    HK_MAX_ACTIVE_OCCLUSION_QUERIES) {
            unsigned i = gfx->occlusion.active_count++;
            gfx->occlusion.active[i].pool = pool;
            gfx->occlusion.active[i].query = query;
            gfx->occlusion.active[i].precise =
               flags & VK_QUERY_CONTROL_PRECISE_BIT;
            gfx->occlusion.active[i].overlapped = false;
         } else {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         }
         hk_oq_select_counter(cmd);
         if (!end) {
            gfx->occlusion.begin_render_seq =
               cmd->current_cs.gfx ? cmd->current_cs.gfx->sync.seq : 0;
         }
      } else if (end) {
         cmd->state.gfx.occlusion.mode = AGX_VISIBILITY_MODE_NONE;
      } else {
         cmd->state.gfx.occlusion.mode = flags & VK_QUERY_CONTROL_PRECISE_BIT
                                            ? AGX_VISIBILITY_MODE_COUNTING
                                            : AGX_VISIBILITY_MODE_BOOLEAN;
         cmd->state.gfx.occlusion.begin_render_seq =
            cmd->current_cs.gfx ? cmd->current_cs.gfx->sync.seq : 0;
      }

      cmd->state.gfx.dirty |= HK_DIRTY_OCCLUSION;
      if (end && pool->oq_submit) {
         const struct hk_oq_end oq_end = {.pool = pool, .query = query};
         util_dynarray_append(&cmd->oq_ends, oq_end);
      }
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT: {
      if (index >= ARRAY_SIZE(cmd->state.gfx.xfb_query)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      hk_cmd_mark_gfx_used(cmd);
      uint64_t addr = hk_query_report_addr(dev, pool, query);
      cmd->state.gfx.xfb_query[index] = end ? 0 : addr;

      /* The counters are written by the geometry helpers in the
       * pre-graphics stream of the render that draws. The general compute
       * stream is not ordered after that stream: it stays open across
       * render begins and need not wait on later pre-graphics work. On M5,
       * publish availability after the helpers in the same pre-graphics
       * stream, or after the graphics work when the current render has no
       * such stream (or there is no current render). */
      if (agx_chip_g17_m5(dev->dev.chip)) {
         if (cmd->current_cs.gfx && cmd->current_cs.pre_gfx)
            pre_gfx = true;
         else
            graphics = true;
      }
      break;
   }

   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT: {
      if (index >= ARRAY_SIZE(cmd->state.gfx.prims_generated_query)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      hk_cmd_mark_gfx_used(cmd);
      /* Counted like the transform feedback query's primitives-needed
       * report: in the pre-graphics helpers of each draw. */
      uint64_t addr = hk_query_report_addr(dev, pool, query);
      cmd->state.gfx.prims_generated_query[index] = end ? 0 : addr;
      /* As for the pipeline statistics written by the same helpers, publish
       * availability after the graphics work. */
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT: {
      hk_cmd_mark_gfx_used(cmd);
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);
      cmd->state.gfx.descriptors.root.mesh_prims_query =
         end ? 0 : hk_query_report_addr(dev, pool, query);
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      hk_cmd_mark_gfx_used(cmd);
      struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);

      root->draw.pipeline_stats =
         end ? 0 : hk_query_report_addr(dev, pool, query);
      root->draw.pipeline_stats_flags =
         end ? 0 : pool->vk.pipeline_statistics;

      /* IA/VS/clip counters may be written by the pre-graphics helper and FS
       * counters by the VDM workload itself, so any graphics statistic makes
       * availability a post-graphics write. A compute-only query increments
       * and publishes availability in the same ordered general CDM stream.
       * Mixed queries also select post-graphics; when no VDM is live that
       * stream is appended after the current compute stream. */
      graphics = pool->vk.pipeline_statistics &
                 ~VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
      break;
   }

   default:
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* We need to set available=1 after the graphics work finishes. */
   if (end) {
      perf_debug(cmd, "Query ending, type %u", pool->vk.query_type);
      /* Renders of one queue may finish out of order: a query that spans
       * renders keeps the store, which waits on every render before it.
       * Only native AGX3 occlusion pools have a bound availability buffer
       * (pool->handle, see hk_CreateQueryPool()); M5 transform feedback
       * queries publish after their pre-graphics helpers. */
      if (overlapped) {
         const uint64_t address = hk_query_available_addr(pool, query);
         util_dynarray_append(&cmd->oq_merged_available, address);
      } else if (pre_gfx) {
         hk_queue_write_pre_gfx(cmd, hk_query_available_addr(pool, query), 1);
         if (pool->handle && !vk_command_buffer_has_error(&cmd->vk)) {
            hk_cmd_note_query_range(cmd, cmd->current_cs.pre_gfx,
                                    pool->handle,
                                    hk_query_available_offset(pool, query),
                                    hk_query_available_size(pool));
         }
      } else if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION &&
                 pool->handle && cmd->current_cs.gfx &&
                 cmd->current_cs.gfx->sync.seq ==
                    cmd->state.gfx.occlusion.begin_render_seq) {
         hk_cmd_end_query_stamped(cmd, pool, query);
      } else {
         hk_queue_query_available_write(cmd, pool, query, 1, graphics);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t query, VkQueryControlFlags flags,
                           uint32_t index)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   hk_m5_pass_merge_end_ordered(cmd, "query");
   hk_flush_deferred_clears(cmd);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   hk_cmd_begin_end_query(cmd, pool, query, index, flags, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                         uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   hk_m5_pass_merge_end_ordered(cmd, "query");
   hk_flush_deferred_clears(cmd);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   hk_cmd_begin_end_query(cmd, pool, query, index, 0, true);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* From the Vulkan spec:
    *
    *   "If queries are used while executing a render pass instance that has
    *    multiview enabled, the query uses N consecutive query indices in
    *    the query pool (starting at query) where N is the number of bits set
    *    in the view mask in the subpass the query is used in. How the
    *    numerical results of the query are distributed among the queries is
    *    implementation-dependent."
    *
    * In our case, only the first query is used, so we emit zeros for the
    * remaining queries.
    */
   if (cmd->state.gfx.render.view_mask != 0) {
      const uint32_t num_queries =
         util_bitcount(cmd->state.gfx.render.view_mask);
      if (num_queries > 1) {
         if (num_queries - 1 > pool->vk.query_count - query - 1) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         perf_debug(cmd, "Multiview query zeroing");
         emit_zero_queries(cmd, pool, query + 1, num_queries - 1, true);
      }
   }
}

static bool
hk_query_is_available(struct hk_device *dev, struct hk_query_pool *pool,
                      uint32_t query)
{
   if (hk_has_available(pool)) {
      return hk_query_available_value(pool, query) != 0;
   } else {
      const struct hk_query_report *report =
         hk_query_report_map(dev, pool, query);

      return report->value != LIBAGX_QUERY_UNAVAILABLE;
   }
}

#define HK_QUERY_TIMEOUT 2000000000ull

void
hk_query_note_submit(struct hk_cmd_buffer *cmd, struct hk_queue *queue,
                     uint64_t point)
{
   util_dynarray_foreach(&cmd->oq_ends, struct hk_oq_end, e) {
      struct hk_oq_submit *s = &e->pool->oq_submit[e->query];
      /* Readers check the point again after the queue: clear it first so
       * they never pair this queue with the previous point. */
      p_atomic_set(&s->point, 0);
      p_atomic_set(&s->queue, queue);
      p_atomic_set(&s->point, point);
   }
}

/* The submission at point was refused before the kernel took it: its
 * occlusion queries are pending in no submission again. */
void
hk_query_forget_submit(struct hk_cmd_buffer *cmd, struct hk_queue *queue,
                       uint64_t point)
{
   util_dynarray_foreach(&cmd->oq_ends, struct hk_oq_end, e) {
      struct hk_oq_submit *s = &e->pool->oq_submit[e->query];
      if (p_atomic_read(&s->queue) == queue && p_atomic_read(&s->point) == point)
         p_atomic_set(&s->point, 0);
   }
}

struct hk_pending_query_stamp {
   uint32_t handle;
   uint64_t offset_B;
   struct hk_queue *queue;
   uint64_t point;
};

/* The conflict scan is linear: every pending stamp is compared with every
 * range of the stream, without the hash index. This caps that work at a fixed
 * number of comparisons under dev->query_stamps.lock. A stream whose scan
 * would exceed it fails closed: it gets no NO_QUERY_ACCESS, as if it
 * conflicted. */
#define HK_QUERY_STAMPS_CONFLICT_BUDGET 4096u

static size_t
hk_query_stamps_next_prune_threshold(size_t count)
{
   /* Double while small for O(1) amortized pruning, but cap linear growth
    * above 512 entries so retired stamps cannot accumulate past
    * HK_QUERY_STAMPS_CONFLICT_BUDGET and force false fail-closed conflicts. */
   return MIN2(MAX2(64u, count * 2), count + 512u);
}

void
hk_query_stamps_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->query_stamps.lock, mtx_plain);
   dev->query_stamps.pending = UTIL_DYNARRAY_INIT;
   dev->query_stamps.slot_index = NULL;
   dev->query_stamps.slot_cap = 0;
   dev->query_stamps.prune_threshold = 64;
   dev->query_stamps.updates_since_prune = 0;
   dev->query_stamps.pending_count = 0;
   dev->query_stamps.oom = false;
   dev->query_stamps.ready = true;
}

void
hk_query_stamps_finish(struct hk_device *dev)
{
   if (!dev->query_stamps.ready)
      return;
   free(dev->query_stamps.slot_index);
   dev->query_stamps.slot_index = NULL;
   dev->query_stamps.slot_cap = 0;
   util_dynarray_fini(&dev->query_stamps.pending);
   simple_mtx_destroy(&dev->query_stamps.lock);
   dev->query_stamps.ready = false;
}

static uint64_t
hk_query_stamp_hash(uint32_t handle, uint64_t offset_B,
                    const struct hk_queue *queue)
{
   uint64_t h = (uint64_t)handle * UINT64_C(0x9e3779b97f4a7c15);
   h ^= offset_B + UINT64_C(0xbf58476d1ce4e5b9) + (h << 6) + (h >> 2);
   h ^= (uint64_t)(uintptr_t)queue + UINT64_C(0x94d049bb133111eb) +
        (h << 6) + (h >> 2);
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   h *= UINT64_C(0x94d049bb133111eb);
   h ^= h >> 31;
   return h;
}

static bool
hk_query_stamps_rebuild_index_locked(struct hk_device *dev, size_t min_entries)
{
   const struct hk_pending_query_stamp *entries =
      dev->query_stamps.pending.data;
   const size_t count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   const size_t target = MAX2(count, min_entries);

   if (target == 0) {
      if (dev->query_stamps.slot_index) {
         if (dev->query_stamps.slot_cap > 1024) {
            free(dev->query_stamps.slot_index);
            dev->query_stamps.slot_index = NULL;
            dev->query_stamps.slot_cap = 0;
         } else {
            memset(dev->query_stamps.slot_index, 0,
                   dev->query_stamps.slot_cap * sizeof(uint32_t));
         }
      }
      return true;
   }

   if (count >= UINT32_MAX || target > SIZE_MAX / 2) {
      __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
      return false;
   }

   size_t want_cap = 64;
   while (want_cap < target * 2) {
      if (want_cap > SIZE_MAX / 2) {
         __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
         return false;
      }
      want_cap *= 2;
   }

   if (want_cap > dev->query_stamps.slot_cap) {
      if (want_cap > SIZE_MAX / sizeof(uint32_t)) {
         __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
         return false;
      }
      uint32_t *new_index = calloc(want_cap, sizeof(uint32_t));
      if (!new_index) {
         __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
         return false;
      }
      free(dev->query_stamps.slot_index);
      dev->query_stamps.slot_index = new_index;
      dev->query_stamps.slot_cap = want_cap;
   } else if (dev->query_stamps.slot_cap > 1024 &&
              want_cap * 4 <= dev->query_stamps.slot_cap) {
      uint32_t *shrunk = calloc(want_cap, sizeof(uint32_t));
      if (shrunk) {
         free(dev->query_stamps.slot_index);
         dev->query_stamps.slot_index = shrunk;
         dev->query_stamps.slot_cap = want_cap;
      } else {
         memset(dev->query_stamps.slot_index, 0,
                dev->query_stamps.slot_cap * sizeof(uint32_t));
      }
   } else {
      memset(dev->query_stamps.slot_index, 0,
             dev->query_stamps.slot_cap * sizeof(uint32_t));
   }

   const size_t mask = dev->query_stamps.slot_cap - 1;
   uint32_t *index = dev->query_stamps.slot_index;
   for (size_t i = 0; i < count; ++i) {
      size_t pos = (size_t)hk_query_stamp_hash(
         entries[i].handle, entries[i].offset_B, entries[i].queue) & mask;
      while (index[pos] != 0)
         pos = (pos + 1) & mask;
      index[pos] = (uint32_t)(i + 1);
   }
   return true;
}

static struct hk_pending_query_stamp *
hk_query_stamps_find_locked(struct hk_device *dev, struct hk_queue *queue,
                            uint32_t handle, uint64_t offset_B)
{
   if (!dev->query_stamps.slot_cap)
      return NULL;

   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t mask = dev->query_stamps.slot_cap - 1;
   const uint32_t *index = dev->query_stamps.slot_index;
   size_t pos = (size_t)hk_query_stamp_hash(handle, offset_B, queue) & mask;
   for (;;) {
      const uint32_t slot = index[pos];
      if (!slot)
         return NULL;
      struct hk_pending_query_stamp *e = &entries[slot - 1];
      if (e->handle == handle && e->offset_B == offset_B && e->queue == queue)
         return e;
      pos = (pos + 1) & mask;
   }
}

/* A stamp is published once its queue point is reached: the kernel writes a
 * command's timestamps before it signals the command's fence, and the queue
 * syncobj point waits for every command of its submission. */
static bool
hk_query_stamp_done_locked(struct hk_device *dev,
                           const struct hk_pending_query_stamp *e,
                           bool allow_query)
{
   if (e->point <= p_atomic_read(&e->queue->drm.signalled_value))
      return true;
   if (!allow_query)
      return false;

   uint64_t reached = 0;
   if (drmSyncobjQuery(dev->dev.fd, &e->queue->drm.syncobj, &reached, 1) == 0) {
      hk_queue_note_signalled(e->queue, reached);
      if (e->point <= reached)
         return true;
   }
   return false;
}

struct hk_query_queue_set {
   struct hk_queue *inline_buf[32];
   struct hk_queue **items;
   size_t count;
   size_t cap;
   bool oom;
};

static void
hk_query_queue_set_init(struct hk_query_queue_set *set)
{
   set->items = set->inline_buf;
   set->count = 0;
   set->cap = ARRAY_SIZE(set->inline_buf);
   set->oom = false;
}

static void
hk_query_queue_set_fini(struct hk_query_queue_set *set)
{
   if (set->items != set->inline_buf)
      free(set->items);
}

static bool
hk_query_queue_set_take(struct hk_query_queue_set *set, struct hk_queue *queue)
{
   for (size_t q = 0; q < set->count; ++q) {
      if (set->items[q] == queue)
         return false;
   }
   if (set->oom)
      return false;
   if (set->count == set->cap) {
      if (set->cap > SIZE_MAX / 2 / sizeof(*set->items)) {
         set->oom = true;
         return false;
      }
      const size_t new_cap = set->cap * 2;
      struct hk_queue **new_items = malloc(new_cap * sizeof(*new_items));
      if (!new_items) {
         set->oom = true;
         return false;
      }
      memcpy(new_items, set->items, set->count * sizeof(*new_items));
      if (set->items != set->inline_buf)
         free(set->items);
      set->items = new_items;
      set->cap = new_cap;
   }
   set->items[set->count++] = queue;
   return true;
}

static void
hk_query_stamps_prune_locked(struct hk_device *dev, bool query_queues,
                             struct hk_queue *skip_queue, uint64_t skip_point)
{
   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t old_count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   size_t count = old_count;
   struct hk_query_queue_set queried;
   hk_query_queue_set_init(&queried);

   size_t i = 0;
   while (i < count) {
      bool allow_query = false;
      if (query_queues &&
          !(entries[i].queue == skip_queue && entries[i].point == skip_point) &&
          entries[i].point >
             p_atomic_read(&entries[i].queue->drm.signalled_value)) {
         allow_query = hk_query_queue_set_take(&queried, entries[i].queue);
      }

      if (hk_query_stamp_done_locked(dev, &entries[i], allow_query)) {
         entries[i] = entries[--count];
      } else {
         i++;
      }
   }
   hk_query_queue_set_fini(&queried);

   dev->query_stamps.pending.size =
      count * sizeof(struct hk_pending_query_stamp);
   __atomic_store_n(&dev->query_stamps.pending_count, (uint32_t)count,
                    __ATOMIC_RELEASE);
   dev->query_stamps.prune_threshold =
      hk_query_stamps_next_prune_threshold(count);
   dev->query_stamps.updates_since_prune = 0;
   if (count != old_count)
      hk_query_stamps_rebuild_index_locked(dev, count);
}

/* Drop the pending stamps of a destroyed pool (handle) or of a finished
 * queue: neither can be published to, or observed through, again. */
static void
hk_query_stamps_drop(struct hk_device *dev, uint32_t handle,
                     const struct hk_queue *queue)
{
   if (!dev->query_stamps.ready)
      return;

   simple_mtx_lock(&dev->query_stamps.lock);
   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t old_count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   size_t count = old_count;
   size_t i = 0;
   while (i < count) {
      if ((handle && entries[i].handle == handle) ||
          (queue && entries[i].queue == queue))
         entries[i] = entries[--count];
      else
         i++;
   }
   dev->query_stamps.pending.size =
      count * sizeof(struct hk_pending_query_stamp);
   __atomic_store_n(&dev->query_stamps.pending_count, (uint32_t)count,
                    __ATOMIC_RELEASE);
   dev->query_stamps.prune_threshold =
      MIN2(dev->query_stamps.prune_threshold,
           hk_query_stamps_next_prune_threshold(count));
   dev->query_stamps.updates_since_prune = 0;
   if (count != old_count)
      hk_query_stamps_rebuild_index_locked(dev, count);
   simple_mtx_unlock(&dev->query_stamps.lock);
}

void
hk_query_stamps_unbind(struct hk_device *dev, uint32_t handle)
{
   if (handle)
      hk_query_stamps_drop(dev, handle, NULL);
}

void
hk_query_stamps_clear_queue(struct hk_device *dev, struct hk_queue *queue)
{
   hk_query_stamps_drop(dev, 0, queue);
}

static bool
hk_query_stamp_overlaps_cs(const struct hk_pending_query_stamp *e,
                           const struct hk_cs *cs)
{
   const uint64_t stamp_start = e->offset_B;
   const uint64_t stamp_end = stamp_start + sizeof(uint64_t);

   util_dynarray_foreach(&cs->query_access_ranges, struct hk_query_access_range,
                         r) {
      if (r->handle == e->handle && stamp_start < r->end_B &&
          r->start_B < stamp_end)
         return true;
   }
   return false;
}

/* Whether cs may touch a query word whose host publication is still pending,
 * so it must not get DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS. True whenever the
 * answer is unknown. A stream with no recorded words cannot conflict,
 * whether or not it copies or resets queries (query_access). */
bool
hk_query_stamps_conflict(struct hk_device *dev, struct hk_queue *queue,
                         uint64_t current_point, const struct hk_cs *cs)
{
   if (!(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS))
      return true;
   if (!dev->query_stamps.ready || cs->query_access_untracked)
      return true;
   if (!cs->query_access_ranges.size)
      return false;

   if (__atomic_load_n(&dev->query_stamps.pending_count, __ATOMIC_ACQUIRE) == 0 &&
       !__atomic_load_n(&dev->query_stamps.oom, __ATOMIC_ACQUIRE))
      return false;

   const size_t range_count = util_dynarray_num_elements(
      &cs->query_access_ranges, struct hk_query_access_range);

   /* Build a 64-bit bloom mask of the pool handles this stream touches outside
    * the lock so pending stamps from unrelated pools reject in O(1) without
    * scanning cs->query_access_ranges or consuming conflict budget. */
   uint64_t handle_mask = 0;
   util_dynarray_foreach(&cs->query_access_ranges, struct hk_query_access_range,
                         r) {
      handle_mask |= BITFIELD64_BIT(r->handle & 63u);
   }

   simple_mtx_lock(&dev->query_stamps.lock);
   if (dev->query_stamps.oom) {
      simple_mtx_unlock(&dev->query_stamps.lock);
      return true;
   }

   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);

   /* Keep conflict checks read-only on pending[] and slot_index[]: entry
    * retirement and O(N) hash-table rebuilds belong in the amortized prune
    * path so a budgeted conflict check stays strictly O(1) under the lock. */
   struct hk_query_queue_set queried;
   hk_query_queue_set_init(&queried);
   bool conflict = false;
   size_t work = 0;
   for (size_t i = 0; i < count; ++i) {
      const bool same_submit =
         entries[i].queue == queue && entries[i].point == current_point;
      if (!(handle_mask & BITFIELD64_BIT(entries[i].handle & 63u)) ||
          (!same_submit &&
           entries[i].point <=
              p_atomic_read(&entries[i].queue->drm.signalled_value))) {
         if (++work > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
            conflict = true;
            break;
         }
         continue;
      }
      if (work + range_count > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
         conflict = true;
         break;
      }
      work += range_count;
      if (!hk_query_stamp_overlaps_cs(&entries[i], cs))
         continue;
      if (same_submit) {
         conflict = true;
         break;
      }
      bool allow_query = hk_query_queue_set_take(&queried, entries[i].queue);
      if (!hk_query_stamp_done_locked(dev, &entries[i], allow_query)) {
         conflict = true;
         break;
      }
   }
   hk_query_queue_set_fini(&queried);
   simple_mtx_unlock(&dev->query_stamps.lock);
   return conflict;
}

static void
hk_query_stamps_note_one_locked(struct hk_device *dev, struct hk_queue *queue,
                                uint64_t point, uint32_t handle,
                                uint64_t offset_B)
{
   if (!handle || dev->query_stamps.oom)
      return;

   struct hk_pending_query_stamp *existing =
      hk_query_stamps_find_locked(dev, queue, handle, offset_B);
   if (existing) {
      if (point > existing->point)
         existing->point = point;
      /* Fixed-size query pools reuse existing slots every frame. Without
       * amortized pruning on reuse, once pending[] has grown past
       * HK_QUERY_STAMPS_CONFLICT_BUDGET (e.g. after a startup burst), retired
       * entries stay wedged above the budget forever and force every
       * conflict check to fail closed. */
      size_t count = util_dynarray_num_elements(
         &dev->query_stamps.pending, struct hk_pending_query_stamp);
      if (count >= HK_QUERY_STAMPS_CONFLICT_BUDGET / 2 &&
          ++dev->query_stamps.updates_since_prune >= MAX2(128u, count / 16)) {
         hk_query_stamps_prune_locked(dev, true, queue, point);
      }
      return;
   }

   size_t count = util_dynarray_num_elements(&dev->query_stamps.pending,
                                             struct hk_pending_query_stamp);
   if (count >= dev->query_stamps.prune_threshold) {
      hk_query_stamps_prune_locked(dev, true, queue, point);
      count = util_dynarray_num_elements(&dev->query_stamps.pending,
                                         struct hk_pending_query_stamp);
   }

   if (count >= UINT32_MAX - 1) {
      __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
      return;
   }

   if (!dev->query_stamps.slot_cap ||
       (count + 1) * 2 > dev->query_stamps.slot_cap) {
      if (!hk_query_stamps_rebuild_index_locked(dev, count + 1))
         return;
   }

   struct hk_pending_query_stamp *slot = util_dynarray_grow_bytes(
      &dev->query_stamps.pending, 1, sizeof(*slot));
   if (!slot) {
      __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
      return;
   }

   *slot = (struct hk_pending_query_stamp){
      .handle = handle,
      .offset_B = offset_B,
      .queue = queue,
      .point = point,
   };

   const size_t mask = dev->query_stamps.slot_cap - 1;
   uint32_t *index = dev->query_stamps.slot_index;
   size_t pos = (size_t)hk_query_stamp_hash(handle, offset_B, queue) & mask;
   while (index[pos] != 0)
      pos = (pos + 1) & mask;
   index[pos] = (uint32_t)(count + 1);
   __atomic_store_n(&dev->query_stamps.pending_count, (uint32_t)(count + 1),
                    __ATOMIC_RELEASE);
}

void
hk_query_stamps_note_req(struct hk_device *dev, struct hk_queue *queue,
                         uint64_t point, uint32_t handle, uint32_t offset_B)
{
   if (!handle || !dev->query_stamps.ready ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS))
      return;

   simple_mtx_lock(&dev->query_stamps.lock);
   hk_query_stamps_note_one_locked(dev, queue, point, handle, offset_B);
   simple_mtx_unlock(&dev->query_stamps.lock);
}

void
hk_query_stamps_note_cs(struct hk_device *dev, struct hk_queue *queue,
                        uint64_t point, const struct hk_cs *cs)
{
   if (!dev->query_stamps.ready ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS))
      return;

   bool any = cs->timestamp.start.handle || cs->timestamp.end.handle ||
              cs->timestamp.vtx_end.handle;
   if (!any && cs->type == HK_CS_VDM) {
      for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
         if (cs->oq_stamp[i].handle) {
            any = true;
            break;
         }
      }
   }
   if (!any)
      return;

   simple_mtx_lock(&dev->query_stamps.lock);
   hk_query_stamps_note_one_locked(dev, queue, point,
                                   cs->timestamp.start.handle,
                                   cs->timestamp.start.offset_B);
   hk_query_stamps_note_one_locked(dev, queue, point,
                                   cs->timestamp.end.handle,
                                   cs->timestamp.end.offset_B);
   hk_query_stamps_note_one_locked(dev, queue, point,
                                   cs->timestamp.vtx_end.handle,
                                   cs->timestamp.vtx_end.offset_B);
   if (cs->type == HK_CS_VDM) {
      for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
         hk_query_stamps_note_one_locked(dev, queue, point,
                                         cs->oq_stamp[i].handle,
                                         cs->oq_stamp[i].offset_B);
      }
   }
   simple_mtx_unlock(&dev->query_stamps.lock);
}

/*
 * A render's occlusion counts reach memory with its end-of-render cache
 * maintenance. The availability word is written by a compute stream that
 * the firmware starts once the render's fragment work is done, which can be
 * before that maintenance: the CPU then reads availability 1 and a count of
 * 0 that is right shortly after. The kernel signals a submission only
 * after the maintenance of all its renders, so a CPU read of an occlusion
 * result also requires the submission that ended the query.
 *
 * This is the native AGX3 firmware path: A18 Pro and M4 Pro both return
 * early zero counts. G13 and G14 read correct counts as soon as the
 * availability word is set (0 of 51,200 reads wrong, where the A18 Pro
 * got 31), so they keep that cheaper and earlier check alone.
 */
static VkResult
hk_oq_submission_done(struct hk_device *dev, struct hk_query_pool *pool,
                      uint32_t query, bool wait, bool *done)
{
   *done = true;
   if (!pool->oq_submit)
      return VK_SUCCESS;

   struct hk_oq_submit *s = &pool->oq_submit[query];
   uint64_t point;
   struct hk_queue *queue;
   do {
      point = p_atomic_read(&s->point);
      queue = p_atomic_read(&s->queue);
   } while (point != p_atomic_read(&s->point));
   /* Timeline values only grow, so a point at or below one this queue has
    * been seen to reach is complete: one syncobj wait per submission, not
    * one per query read. */
   if (!point || point <= p_atomic_read(&queue->drm.signalled_value))
      return VK_SUCCESS;

   uint32_t syncobj = queue->drm.syncobj;

   /* Bounded waits so a lost device is noticed; a hung submission ends in
    * the kernel's own timeout. */
   for (;;) {
      int64_t timeout = wait ? (int64_t)os_time_get_absolute_timeout(100000000)
                             : 0;
      /* WAIT_FOR_SUBMIT: the point is noted just before the submit ioctl. */
      int ret = drmSyncobjTimelineWait(dev->dev.fd, &syncobj, &point, 1,
                                       timeout,
                                       DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
                                       NULL);
      if (ret == 0) {
         hk_queue_note_signalled(queue, point);
         return VK_SUCCESS;
      }
      if (ret != -ETIME)
         return vk_device_set_lost(&dev->vk,
                                   "occlusion query submission wait: %d", ret);
      if (!wait) {
         *done = false;
         return VK_SUCCESS;
      }

      VkResult status = vk_device_check_status(&dev->vk);
      if (status != VK_SUCCESS)
         return status;
   }
}

/* Whether every queue has completed all the work submitted to it: nothing
 * waits in a submit thread and each queue timeline reached its last point. */
static bool
hk_queues_idle(struct hk_device *dev)
{
   vk_foreach_queue(vk_queue, &dev->vk) {
      struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);

      mtx_lock(&vk_queue->submit.mutex);
      const bool queued = !list_is_empty(&vk_queue->submit.submits);
      mtx_unlock(&vk_queue->submit.mutex);
      if (queued)
         return false;

      const uint64_t submitted = p_atomic_read(&queue->drm.timeline_value);
      if (submitted <= p_atomic_read(&queue->drm.signalled_value))
         continue;

      uint64_t point = 0;
      if (!queue->drm.syncobj ||
          drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &point, 1))
         return false;
      hk_queue_note_signalled(queue, point);
      if (point < submitted)
         return false;
   }
   return true;
}

/* Wait until query becomes available. *never is set, with VK_SUCCESS, for a
 * query that no submitted work will make available.
 *
 * On M5 the kernel fails a command caught in another command's GPU recovery
 * as a victim: its fence completes with an error, the VM stays usable (its
 * status word stays zero; hk_check_status() loses the device otherwise),
 * and the command does not write the queries it would have ended or
 * timestamped. Vulkan only says a query that never becomes available "may"
 * lose the device (vkGetQueryPoolResults, VK_QUERY_RESULT_WAIT_BIT); losing
 * it here would turn the survivable victim into a device loss. So once
 * every queue is idle with the device intact, report the query unavailable
 * instead of waiting for the timeout. */
static VkResult
hk_query_wait_for_available(struct hk_device *dev, struct hk_query_pool *pool,
                            uint32_t query, bool *never)
{
   uint64_t abs_timeout_ns = os_time_get_absolute_timeout(HK_QUERY_TIMEOUT);
   const bool victims = agx_chip_g17_m5(dev->dev.chip);
   uint32_t spins = 0;
   uint64_t sleep_ns = 10000; /* 10 us initial backoff, capped at 250 us */
   uint64_t next_idle_check_ns = 0;

   *never = false;
   for (;;) {
      if (hk_query_is_available(dev, pool, query))
         return VK_SUCCESS;

      VkResult status = vk_device_check_status(&dev->vk);
      if (status != VK_SUCCESS)
         return status;

      const uint64_t now_ns = os_time_get_nano();
      if (now_ns >= abs_timeout_ns)
         break;

      /* Rate-limit M5 recovery-victim idle probes so waiting does not hammer
       * vk_queue->submit.mutex and drmSyncobjQuery in a tight loop. */
      if (victims && spins >= 32 && now_ns >= next_idle_check_ns) {
         if (hk_queues_idle(dev)) {
            /* The last producer may have retired after the check above. */
            if (hk_query_is_available(dev, pool, query))
               return VK_SUCCESS;
            status = vk_device_check_status(&dev->vk);
            if (status != VK_SUCCESS)
               return status;

            mesa_logw_once("query %u became unavailable for good: all submitted "
                           "work completed without writing it (a command the "
                           "kernel failed as a recovery victim)", query);
            *never = true;
            return VK_SUCCESS;
         }
         next_idle_check_ns = now_ns + 500000; /* 500 us */
      }

      if (spins < 32) {
         spins++;
         thrd_yield();
      } else {
         const uint64_t rem_ns = abs_timeout_ns - now_ns;
         const uint64_t delay_ns = MIN2(sleep_ns, rem_ns);
         struct timespec ts = {
            .tv_sec = (time_t)(delay_ns / 1000000000ull),
            .tv_nsec = (long)(delay_ns % 1000000000ull),
         };
         thrd_sleep(&ts, NULL);
         sleep_ns = MIN2(sleep_ns * 2, (uint64_t)250000);
      }
   }

   if (hk_query_is_available(dev, pool, query))
      return VK_SUCCESS;

   return vk_device_set_lost(&dev->vk, "query timeout");
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetQueryPoolResults(VkDevice device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount,
                       size_t dataSize, void *pData, VkDeviceSize stride,
                       VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   if (!hk_query_type_supported(pool->vk.query_type) ||
       !hk_query_range_valid(pool, firstQuery, queryCount))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   if (!queryCount)
      return vk_device_check_status(&dev->vk);

   const bool wait = (flags & VK_QUERY_RESULT_WAIT_BIT) != 0;
   const uint32_t reports = hk_reports_per_query(pool);
   const uint64_t word_size = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
   const uint64_t tuple_size =
      word_size *
      ((uint64_t)reports + !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
   static const uint64_t zeros[32] = {0};
   if (!reports || reports > ARRAY_SIZE(zeros) || !pData ||
       !hk_query_pool_map(pool) ||
       dataSize < tuple_size ||
       (queryCount > 1 && stride > (dataSize - tuple_size) / (queryCount - 1)))
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult status = VK_SUCCESS;
   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;

      bool available = hk_query_is_available(dev, pool, query);
      bool never = false;
      bool sub_waited = false;
      if (!available && wait) {
         /* Sleep in the kernel timeline wait for an in-flight occlusion
          * submission instead of spinning on availability in userspace. */
         if (pool->oq_submit) {
            bool sub_done = false;
            VkResult wait_res =
               hk_oq_submission_done(dev, pool, query, true, &sub_done);
            if (wait_res != VK_SUCCESS)
               return wait_res;
            available = hk_query_is_available(dev, pool, query);
            sub_waited = available;
         }
         if (!available) {
            VkResult wait_res =
               hk_query_wait_for_available(dev, pool, query, &never);
            if (wait_res != VK_SUCCESS)
               return wait_res;

            available = !never;
         }
      }

      /* A retirement timestamp (any value but the queued store's 1) was
       * written after the end-of-render maintenance: no submission wait. */
      if (available && !sub_waited &&
          !(pool->avail_shift && hk_query_available_value(pool, query) > 1)) {
         VkResult done = hk_oq_submission_done(dev, pool, query, wait, &available);
         if (done != VK_SUCCESS)
            return done;
      }

      const struct hk_query_report *src = hk_query_report_map(dev, pool, query);
      void *dst = (char *)pData + (size_t)i * (size_t)stride;
      if (never) {
         /* Zero results, reported unavailable: nothing was written. */
         hk_query_write_cpu_result(dst, zeros, reports, false,
                                   flags | VK_QUERY_RESULT_PARTIAL_BIT);
         if (!(flags & VK_QUERY_RESULT_PARTIAL_BIT))
            status = VK_NOT_READY;
         continue;
      }
      if (!hk_query_write_cpu_result(dst, src ? &src[0].value : zeros,
                                     reports, available, flags))
         status = VK_NOT_READY;
   }

   /* Availability can already be set when entering this call. Check GPU abort
    * status after observing it too, including robust-index allocation failure. */
   VkResult device_status = vk_device_check_status(&dev->vk);
   return device_status == VK_SUCCESS ? status : device_status;
}

static void
hk_cmd_copy_query_pool_results(struct hk_cmd_buffer *cmd,
                               struct hk_query_pool *pool, uint32_t firstQuery,
                               uint32_t queryCount, struct hk_buffer *dst_buffer,
                               VkDeviceSize dstOffset, VkDeviceSize stride,
                               VkQueryResultFlags flags)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (!hk_query_type_supported(pool->vk.query_type) ||
       !hk_query_range_valid(pool, firstQuery, queryCount)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (!queryCount)
      return;

   const unsigned reports = hk_reports_per_query(pool);
   const unsigned word_size = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
   const uint64_t tuple_size =
      word_size *
      ((uint64_t)reports + !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
   if (!reports || !dst_buffer || dstOffset > dst_buffer->vk.size ||
       tuple_size > dst_buffer->vk.size - dstOffset ||
       (queryCount > 1 &&
        stride > (dst_buffer->vk.size - dstOffset - tuple_size) /
                    (queryCount - 1))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION)
      hk_flush_oq_merges(cmd);

   /* Query availability writes may be deferred to the post-graphics stream.
    * Finish the producing streams before creating a waiting consumer so it
    * cannot spin ahead of its own availability write. Do this before
    * hk_query_command_cs attaches dependencies to the consumer stream. */
   if (agx_chip_native_agx3(dev->dev.chip) &&
       (flags & VK_QUERY_RESULT_WAIT_BIT)) {
      hk_cmd_buffer_end_graphics(cmd);
      hk_cmd_buffer_end_compute(cmd);
   }

   hk_cmd_split_compute_before_query_access(cmd, pool->handle);

   /* The copy reads results and availability every earlier stream may still
    * be producing. Ordering the destination buffer against later use is the
    * application's (it is a transfer operation, Vulkan 1.3, 17.2). */
   if (!hk_query_command_cs(cmd))
      return;

   perf_debug(cmd, "Query pool copy");

   if (agx_chip_native_agx3(dev->dev.chip)) {
      /* The copy reads each counter through the pool's index table. Assign
       * the counters now even if their producers have not been recorded. */
      for (uint32_t i = 0; pool->oq_queries && i < queryCount; i++) {
         VkResult result = hk_ensure_occlusion_query(dev, pool, firstQuery + i);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
      }

      struct libagx_copy_query_g17p_args info = {
         .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
         .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                    : pool->bo->va->addr + pool->query_start,
         .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,
         .first_query = firstQuery,
         .dst_addr = hk_buffer_address_rw(dst_buffer, dstOffset),
         .dst_stride = stride,
         .reports_per_query = reports,
         .flags = flags,
         .availability_shift = pool->avail_shift,
      };

      const uint64_t dst_span_size =
         (uint64_t)(queryCount - 1) * stride + tuple_size;
      hk_cmd_reserve_compute_attachment(cmd, info.dst_addr, dst_span_size);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
      if (!cs)
         return;
      hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
      hk_cdm_cache_flush(dev, cs);
      const unsigned variant = libagx_query_layout_variant(
         reports, info.availability != 0, info.oq_index != 0,
         info.availability_shift);
      libagx_copy_query_g17p_struct(cmd, agx_1d(queryCount), AGX_BARRIER_NONE,
                                   info, variant);
      hk_note_query_access(cmd, pool, firstQuery, queryCount);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      cs = cmd->current_cs.cs;
      hk_drm_attachment_set_add(&cs->compute_attachments, info.dst_addr,
         dst_span_size);
      cs->stats.query_copy_dispatches++;
      cs->stats.query_copy_queries += queryCount;
      cs->stats.query_copy_counters += (uint64_t)queryCount * reports;
      return;
   }

   struct libagx_copy_query_args info = {
      .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
      .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                  : pool->bo->va->addr + pool->query_start,
      .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,

      .first_query = firstQuery,
      .dst_addr = hk_buffer_address_rw(dst_buffer, dstOffset),
      .dst_stride = stride,
      .reports_per_query = hk_reports_per_query(pool),
      .flags = flags,
      .availability_shift = pool->avail_shift,
   };

   const unsigned variant = libagx_query_layout_variant(
      info.reports_per_query, info.availability != 0, info.oq_index != 0,
      info.availability_shift);
   libagx_copy_query_struct(cmd, agx_1d(queryCount), AGX_BARRIER_ALL, info,
                            variant);
   hk_note_query_access(cmd, pool, firstQuery, queryCount);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t firstQuery, uint32_t queryCount,
                           VkBuffer dstBuffer, VkDeviceSize dstOffset,
                           VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(hk_buffer, dst_buffer, dstBuffer);

   cmd->sync.kind_override = HK_SYNC_ALL;
   hk_cmd_copy_query_pool_results(cmd, pool, firstQuery, queryCount,
                                  dst_buffer, dstOffset, stride, flags);
   cmd->sync.kind_override = 0;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyQueryPoolResultsToMemoryKHR(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, const VkStridedDeviceAddressRangeKHR *pDstRange,
   VkAddressCommandFlagsKHR dstFlags, VkQueryResultFlags queryResultFlags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   uint64_t offset_B;
   VkBuffer dst = hk_address_range_buffer(cmd, pDstRange->address,
                                          pDstRange->size, dstFlags, &offset_B);
   if (dst != VK_NULL_HANDLE)
      hk_CmdCopyQueryPoolResults(commandBuffer, queryPool, firstQuery,
                                 queryCount, dst, offset_B, pDstRange->stride,
                                 queryResultFlags);
}
