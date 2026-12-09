/* SPDX-License-Identifier: MIT */
#include <inttypes.h>
#include "agx_chip_caps.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "util/u_cpu_detect.h"
#include "util/u_debug.h"

static inline bool
hk_upload_caches_enabled(enum agx_chip chip)
{
   return agx_chip_native_or_m5(chip) ||
          agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2;
}

static inline struct hk_cmd_bo *
hk_uploader_find_bo(const struct hk_uploader *uploader, const void *cpu)
{
   const uintptr_t p = (uintptr_t)cpu;
   if (uploader->current_bo) {
      struct hk_cmd_bo *bo = uploader->current_bo;
      const uintptr_t base = (uintptr_t)bo->map;
      if (bo->size <= UINTPTR_MAX - base && p >= base && p < base + bo->size)
         return bo;
   }
   if (!list_is_empty(&uploader->bos)) {
      struct hk_cmd_bo *bo =
         list_last_entry(&uploader->bos, struct hk_cmd_bo, link);
      const uintptr_t base = (uintptr_t)bo->map;
      if (bo->size <= UINTPTR_MAX - base && p >= base && p < base + bo->size)
         return bo;
   }
   return NULL;
}

static inline void
hk_cmd_bo_mark_dirty(struct hk_cmd_bo *bo, uint32_t start, uint32_t size)
{
   if (!size)
      return;
   const uint32_t end = MIN2(bo->size, start + size);
   if (bo->dirty_start == bo->dirty_end) {
      bo->dirty_start = start;
      bo->dirty_end = end;
   } else {
      bo->dirty_start = MIN2(bo->dirty_start, start);
      bo->dirty_end = MAX2(bo->dirty_end, end);
   }
}

static struct agx_ptr
hk_pool_root_alloc(struct hk_cmd_buffer *cmd, uint32_t size,
                   uint32_t alignment, bool *cpu_cached_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_is_agx3_single_die(dev->dev.chip))
      return hk_pool_alloc_from_cached(cmd, &cmd->uploader.main, size,
                                       alignment, HK_CMD_BO_MAIN,
                                       cpu_cached_out);

   return hk_pool_alloc_from_cached(cmd, &cmd->uploader.root, size, alignment,
                                    HK_CMD_BO_ROOT, cpu_cached_out);
}

static uint64_t
hk_cmd_buffer_upload_root_for_shader(struct hk_cmd_buffer *cmd,
                                     VkPipelineBindPoint bind_point,
                                     const struct hk_shader *cs_shader)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);
   struct hk_root_descriptor_table *root = &desc->root;
   const bool verify = unlikely(dev->dev.debug & AGX_DBG_VERIFY);

   /* A compute shader's measured root prefix (hk_compile_nir()), or an
    * AGX2/AGX3 graphics pipeline's measured prefix; zero for an unmeasured
    * shader, which takes the whole table. */
   size_t root_size = sizeof(*root);
   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      if (cs_shader)
         root_size = hk_shader_root_size(cs_shader);
   } else if (hk_upload_caches_enabled(dev->dev.chip) &&
              bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      root_size = MIN2(root_size, hk_gfx_root_descriptor_size(cmd));
   }

   root->printf_buffer_address = dev->dev.printf_buffer_address;
   root->sampler_heap_address =
      dev->samplers.table.bo && dev->samplers.table.bo->va
         ? dev->samplers.table.bo->va->addr
         : 0;
   root->physical_sparse_map = dev->physical_sparse_map
      ? dev->physical_sparse_map->va->addr : 0;
   root->physical_sparse_base = dev->dev.main_heap_base;
   root->physical_sparse_size = dev->dev.main_heap_size;
   root->shared_atomic64_locks =
      dev->shared_atomic64_locks ? dev->shared_atomic64_locks->va->addr : 0;

   /* Dynamic buffers past the highest one ever bound are read by no bound
    * layout. Never read the uninitialized hole in an earlier upload. */
   const size_t head_B = MIN2(root_size,
      hk_root_descriptor_offset(dynamic_buffers) +
      desc->dynamic_buffer_end * sizeof(root->dynamic_buffers[0]));
   const size_t tail_B = hk_root_descriptor_offset(set_dynamic_buffer_start);
   /* CPU-decoded descriptor programs use a new root identity to invalidate
    * their native program caches, even when only set memory changed. Reuse
    * compares directly only against CPU write-back (AGX_BO_WRITEBACK) roots. */
   if (desc->uploaded_root_cpu_cached && desc->uploaded_root.gpu &&
       desc->uploaded_root_size == root_size &&
       desc->generation == desc->uploaded_root_generation &&
       desc->dynamic_buffer_end == desc->uploaded_dynamic_buffer_end) {
      root->root_desc_addr = desc->uploaded_root.gpu;
      if (memcmp(desc->uploaded_root.cpu, root, head_B) == 0 &&
          (tail_B >= root_size ||
           memcmp((const uint8_t *)desc->uploaded_root.cpu + tail_B,
                  (const uint8_t *)root + tail_B, root_size - tail_B) == 0)) {
         if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
             (desc->root_change.blend_const_launched ||
              (cmd->state.gfx.root &&
               desc->uploaded_root.gpu != cmd->state.gfx.root))) {
            cmd->state.gfx.g17p_bind_tail.valid = false;
            cmd->state.gfx.g17p_bind_tail.fs_record_in_tail_valid = false;
         }
         if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            cmd->state.gfx.root_cpu = desc->uploaded_root.cpu;
            cmd->state.gfx.root_size = root_size;
            cmd->state.gfx.root_cpu_cached = true;
            if (verify && agx_chip_native_or_m5(dev->dev.chip) &&
                cmd->state.gfx.root_fragment_snapshot_cpu !=
                   desc->uploaded_root.cpu) {
               hk_root_fragment_snapshot_publish(&cmd->state.gfx,
                                                 desc->uploaded_root.cpu, root,
                                                 root_size);
            }
         }
         hk_upload_stat(cmd, root_reuses, 1);
         return desc->uploaded_root.gpu;
      }
   }

   static_assert(sizeof(*root) <= HK_CMD_BO_SIZE,
                 "root descriptor table must fit in root uploader BOs");
   bool root_cached = false;
   struct agx_ptr root_ptr =
      hk_pool_root_alloc(cmd, root_size, 8, &root_cached);
   if (!root_ptr.gpu)
      return 0;

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      cmd->state.gfx.root_cpu = root_ptr.cpu;
      cmd->state.gfx.root_size = root_size;
      cmd->state.gfx.root_cpu_cached = root_cached;
   }

   /* A HAL200 tail built for the old root names it and must be rebuilt
    * before publication. Byte-identical roots keep that identity. */
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
       cmd->state.gfx.root && root_ptr.gpu != cmd->state.gfx.root)
      cmd->state.gfx.g17p_bind_tail.valid = false;
   root->root_desc_addr = root_ptr.gpu;
   /* Capture a shadow snapshot only when the GPU-mapped root is uncached (or
    * AGX_DBG_VERIFY validates shadow parity). CPU write-back roots compare
    * directly from L1-cached root_cpu in hk_agx3_fragment_root_select(). */
   if ((!root_cached || verify) &&
       bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
       agx_chip_native_or_m5(dev->dev.chip)) {
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      hk_root_fragment_snapshot_publish(gfx, root_ptr.cpu, root, root_size);
   }

   memcpy(root_ptr.cpu, root, head_B);
   if (tail_B < root_size)
      memcpy((uint8_t *)root_ptr.cpu + tail_B, (const uint8_t *)root + tail_B,
             root_size - tail_B);

   /* CPU write-back roots need explicit CPU-to-GPU publication. When the
    * upload is contiguous (no unused dynamic_buffers hole) or the hole is
    * small (<= 256 B), defer cleaning to hk_cmd_buffer_publish_cached_uploads()
    * so adjacent roots clean each cache line once linearly after stores drain
    * instead of issuing two inline flushes per upload. Larger holes still
    * clean only the written head/tail inline. */
   if (root_cached && util_has_cache_ops()) {
      const size_t hole_B = tail_B > head_B ? tail_B - head_B : 0;
      if (tail_B >= root_size || hole_B <= 256) {
         struct hk_cmd_bo *root_bo =
            hk_uploader_find_bo(&cmd->uploader.root, root_ptr.cpu);
         if (likely(root_bo != NULL)) {
            const uint32_t rel_off =
               (uint32_t)((const uint8_t *)root_ptr.cpu -
                          (const uint8_t *)root_bo->map);
            hk_cmd_bo_mark_dirty(root_bo, rel_off, (uint32_t)root_size);
            cmd->uploader.root.needs_clean = true;
         } else if (hk_uploader_find_bo(&cmd->uploader.main, root_ptr.cpu)) {
            /* Main uploader BOs are cleaned in full at command-buffer publish. */
            cmd->uploader.main.needs_clean = true;
         } else {
            util_flush_range_no_fence(root_ptr.cpu, root_size);
         }
      } else {
         util_flush_range_no_fence(root_ptr.cpu, head_B);
         util_flush_range_no_fence((uint8_t *)root_ptr.cpu + tail_B,
                                   root_size - tail_B);
      }
   }

   desc->uploaded_root = root_ptr;
   desc->uploaded_root_size = root_size;
   desc->uploaded_root_generation = desc->generation;
   desc->uploaded_dynamic_buffer_end = desc->dynamic_buffer_end;
   desc->uploaded_root_cpu_cached = root_cached;
   hk_upload_stat(cmd, root_uploads, 1);
   hk_upload_stat(cmd, root_bytes, head_B + (tail_B < root_size ? root_size - tail_B : 0));
   return root_ptr.gpu;
}

__attribute__((hot)) uint64_t
hk_cmd_buffer_upload_compute_root(struct hk_cmd_buffer *cmd,
                                  const struct hk_shader *s)
{
   return hk_cmd_buffer_upload_root_for_shader(
      cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s);
}

__attribute__((hot)) uint64_t
hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   const struct hk_shader *cs_shader =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
         ? hk_only_variant(cmd->state.cs.shader)
         : NULL;
   return hk_cmd_buffer_upload_root_for_shader(cmd, bind_point, cs_shader);
}

uint64_t
hk_cmd_upload_constants(struct hk_cmd_buffer *cmd, const struct hk_shader *s,
                        mesa_shader_stage stage)
{
   if (!s || !s->data_size)
      return 0;

   assert(stage < MESA_SHADER_STAGES);
   if (s->constant_data_id &&
       cmd->state.constant_data[stage].id == s->constant_data_id &&
       hk_upload_caches_enabled(hk_cmd_buffer_device(cmd)->dev.chip)) {
      hk_upload_stat(cmd, constant_reuses, 1);
      return cmd->state.constant_data[stage].addr;
   }

   uint64_t addr = hk_pool_upload(cmd, s->data_ptr, s->data_size,
                                  HK_MIN_UBO_ALIGNMENT);
   if (!addr)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   else {
      cmd->state.constant_data[stage].id = s->constant_data_id;
      cmd->state.constant_data[stage].addr = addr;
      hk_upload_stat(cmd, constant_uploads, 1);
      hk_upload_stat(cmd, constant_bytes, s->data_size);
   }
   return addr;
}

void
hk_cmd_upload_draw_params(struct hk_cmd_buffer *cmd, uint32_t first,
                          uint32_t first_instance)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool reuse_enabled =
      hk_upload_caches_enabled(hk_cmd_buffer_device(cmd)->dev.chip);
   uint32_t params[] = {first, first_instance};
   const uint32_t hash =
      ((first * 2654435761u) ^ (first_instance * 2246822519u)) >> 28;
   struct hk_draw_params_cache_entry *entry = &cmd->draw_params_cache[hash];

   if (reuse_enabled && gfx->g17p_draw_params_host_valid) {
      if (gfx->draw_params &&
          gfx->g17p_draw_params_value[0] == first &&
          gfx->g17p_draw_params_value[1] == first_instance) {
         hk_upload_stat(cmd, draw_param_reuses, 1);
         return;
      }

      if (likely(cmd->used_draw_params_cache && entry->valid &&
                 entry->first == first &&
                 entry->first_instance == first_instance)) {
         gfx->draw_params = entry->addr;
         memcpy(gfx->g17p_draw_params_value, params, sizeof(params));
         hk_upload_stat(cmd, draw_param_reuses, 1);
         return;
      }
   }

   const uint64_t addr = hk_pool_upload(cmd, params, sizeof(params), 4);
   gfx->g17p_draw_params_host_valid = addr != 0;
   gfx->draw_params = addr;
   if (!addr)
      return;
   memcpy(gfx->g17p_draw_params_value, params, sizeof(params));
   if (reuse_enabled) {
      entry->first = first;
      entry->first_instance = first_instance;
      entry->valid = 1;
      entry->addr = addr;
      cmd->used_draw_params_cache = true;
   }
   hk_upload_stat(cmd, draw_param_uploads, 1);
   hk_upload_stat(cmd, draw_param_bytes, sizeof(params));
}

void
hk_cmd_upload_draw_id(struct hk_cmd_buffer *cmd, uint32_t draw_id)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool reuse_enabled =
      hk_upload_caches_enabled(hk_cmd_buffer_device(cmd)->dev.chip);
   struct hk_draw_id_cache_entry *entry =
      &cmd->draw_id_cache[draw_id & (ARRAY_SIZE(cmd->draw_id_cache) - 1u)];

   if (reuse_enabled && gfx->g17p_draw_id_host_valid) {
      if (gfx->g17p_draw_id_value == draw_id && gfx->draw_id_ptr) {
         hk_upload_stat(cmd, draw_id_reuses, 1);
         return;
      }

      if (likely(cmd->used_draw_id_cache && entry->valid &&
                 entry->draw_id == draw_id)) {
         gfx->draw_id_ptr = entry->addr;
         gfx->g17p_draw_id_value = draw_id;
         hk_upload_stat(cmd, draw_id_reuses, 1);
         return;
      }
   }

   gfx->g17p_draw_id_value = draw_id;
   /* Native uniform DMA reads a whole dword, including the high half. */
   gfx->draw_id_ptr = hk_pool_upload(cmd, &draw_id, sizeof(draw_id), 4);
   gfx->g17p_draw_id_host_valid = gfx->draw_id_ptr != 0;
   if (!gfx->draw_id_ptr)
      return;
   if (reuse_enabled) {
      entry->draw_id = draw_id;
      entry->valid = 1;
      entry->addr = gfx->draw_id_ptr;
      cmd->used_draw_id_cache = true;
   }
   hk_upload_stat(cmd, draw_id_uploads, 1);
   hk_upload_stat(cmd, draw_id_bytes, sizeof(draw_id));
}

uint64_t
hk_cmd_upload_group_count(struct hk_cmd_buffer *cmd,
                          VkDispatchIndirectCommand group_count)
{
   const uint32_t hash =
      ((group_count.x * 2654435761u) ^ (group_count.y * 2246822519u) ^
       (group_count.z * 3266489917u)) >>
      28;
   struct hk_group_count_cache_entry *entry = &cmd->group_count_cache[hash];
   if (likely(cmd->used_group_count_cache && entry->valid &&
              entry->x == group_count.x && entry->y == group_count.y &&
              entry->z == group_count.z))
      return entry->addr;

   const uint64_t addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);
   if (!addr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return 0;
   }

   entry->x = group_count.x;
   entry->y = group_count.y;
   entry->z = group_count.z;
   entry->valid = 1;
   entry->addr = addr;
   cmd->used_group_count_cache = true;
   return addr;
}

void
hk_cmd_print_upload_stats(struct hk_cmd_buffer *cmd)
{
   const struct hk_upload_stats *s = &cmd->state.upload_stats;
   perf_debug(cmd, "CPU uploads: draws=%" PRIu64
              " descriptor_binds=%" PRIu64 " descriptor_noops=%" PRIu64
              " root=%" PRIu64 "/%" PRIu64 "B root_reuse=%" PRIu64
              " draw_params=%" PRIu64 "/%" PRIu64 "B draw_param_reuse=%" PRIu64
              " draw_id=%" PRIu64 "/%" PRIu64 "B draw_id_reuse=%" PRIu64
              " constants=%" PRIu64 "/%" PRIu64 "B constant_reuse=%" PRIu64,
              s->draws, s->descriptor_binds, s->descriptor_noops,
              s->root_uploads, s->root_bytes, s->root_reuses,
              s->draw_param_uploads, s->draw_param_bytes, s->draw_param_reuses,
              s->draw_id_uploads, s->draw_id_bytes, s->draw_id_reuses,
              s->constant_uploads, s->constant_bytes, s->constant_reuses);
}
