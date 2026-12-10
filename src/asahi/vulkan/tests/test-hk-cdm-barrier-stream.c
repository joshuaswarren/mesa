/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Stream-level CPU-only test for AGX2 CDM barrier narrowing, sparse-site
 * patching, and stream-open gating through libhk. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hk_barrier.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_m5_acceleration_structure.h"

static bool force_next_chunk_switch;
static uint8_t alt_chunk[0x4000];

void __real_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs, size_t space);
void __wrap_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs, size_t space);

void
__wrap_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              size_t space)
{
   if (force_next_chunk_switch && space >= 0x2000) {
      force_next_chunk_switch = false;
      cs->current = alt_chunk;
      cs->end = alt_chunk + sizeof(alt_chunk);
      cs->stream_linked = true;
      return;
   }
   __real_hk_ensure_cs_has_space(cmd, cs, space);
}

static uint32_t
barrier_record(uint32_t mask)
{
   return mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
}

struct fixture {
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint8_t stream[0x8000];
};

static void
fixture_init(struct fixture *f, enum agx_chip chip, uint32_t gpu_gen,
             uint32_t perftest)
{
   memset(f, 0, sizeof(*f));
   force_next_chunk_switch = false;

   f->dev.dev.chip = chip;
   f->dev.dev.params.gpu_generation = gpu_gen;
   f->dev.perftest = perftest;
   f->dev.cdm_barrier_default_mask =
      agx2_cdm_barrier_default_word(chip);
   u_rwlock_init(&f->dev.host_alias.patch_lock);

   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.sparse_sites = UTIL_DYNARRAY_INIT;

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream;
   f->cs.end = f->stream + sizeof(f->stream);
   f->cmd.current_cs.cs = &f->cs;
}

static void
fixture_fini(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sparse_sites);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
}

static bool
sparse_site_recorded(const struct hk_cmd_buffer *cmd, const uint32_t *word)
{
   util_dynarray_foreach(&cmd->sparse_sites, struct hk_sparse_site, site) {
      if (site->word == word)
         return true;
   }
   return false;
}

static VkDependencyInfo
make_ssbo_dep(VkMemoryBarrier2 *mb)
{
   *mb = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
   };
   return (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = mb,
   };
}

static VkDependencyInfo
make_broad_dep(VkMemoryBarrier2 *mb)
{
   *mb = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   return (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = mb,
   };
}

static struct agx_shader_info
make_compute_shader_info(bool uses_images)
{
   struct agx_shader_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .texture_state_count = uses_images ? 1 : 0,
   };
   return info;
}

static uint32_t *
emit_launch(struct fixture *f, struct agx_shader_info *info)
{
   hk_dispatch_with_usc(&f->dev, &f->cs, info, 0x1000, agx_1d(64),
                        agx_workgroup(64, 1, 1));
   return (uint32_t *)f->cs.current - 1;
}

static uint32_t *
emit_precomp_launch(struct fixture *f)
{
   struct agx_cdm_launch_word_0_packed launch = {0};
   f->cmd.state.cs.cdm_barrier_full_needed = true;
   f->cmd.state.cs.cdm_stream_has_images = true;
   hk_dispatch_with_usc_launch(&f->dev, &f->cs, launch, 0x1000, agx_1d(64),
                               agx_workgroup(64, 1, 1), false);
   return (uint32_t *)f->cs.current - 1;
}

/* Pure SSBO barrier between two AGX2 launches emits 0x170 between them and
 * defers the second launch's tail until stream close (0x1ff), while late
 * submit-time sparse patching upgrades both records to 0xfffff. */
static void
test_pure_ssbo_narrows_between_launches(enum agx_chip chip, uint32_t gen)
{
   struct fixture f;
   fixture_init(&f, chip, gen, 0);

   struct agx_shader_info pure = make_compute_shader_info(false);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.state.cs.cdm_barrier_pending);
   assert(!f.cmd.state.cs.cdm_barrier_full_needed);

   emit_launch(&f, &pure);
   uint32_t *b1 = (uint32_t *)after_l1;
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   assert(f.cs.stats.cmds == 2);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(f.cs.cdm_flush_pending);
   assert(sparse_site_recorded(&f.cmd, b1));

   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   uint32_t *b2 = (uint32_t *)f.cs.current - 1;
   assert(*b2 == barrier_record(0x1ffu));
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.stats.flushes == 2);
   assert(sparse_site_recorded(&f.cmd, b2));
   assert((uint8_t *)b2 > (uint8_t *)after_l1);

   /* Late sparse creation upgrades both the narrowed 0x170 record and the
    * trailing 0x1ff record to the full word at submit. */
   struct vk_command_buffer *cmds[] = { &f.cmd.vk };
   hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(*b2 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));

   fixture_fini(&f);
}

/* Even if the second launch triggers a chunk switch, the pending pure SSBO
 * barrier still emits 0x170 before launch 2 and 0x1ff on stream close. */
static void
test_pure_ssbo_narrows_before_chunk_switch(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);

   struct agx_shader_info pure = make_compute_shader_info(false);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(f.cs.cdm_flush_pending);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));

   force_next_chunk_switch = true;
   emit_launch(&f, &pure);
   assert(f.cs.stream_linked);
   uint32_t *b1 = (uint32_t *)after_l1;
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   uint32_t *b2 = (uint32_t *)f.cs.current - 1;
   assert(*b2 == barrier_record(0x1ffu));

   fixture_fini(&f);
}

/* Broad/image/merged barriers and stream close keep the conservative 0x1ff
 * default word; independent launches defer until stream close. */
static void
test_conservative_cases_keep_default_word(void)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   struct agx_shader_info img = make_compute_shader_info(true);
   VkMemoryBarrier2 mb_ssbo, mb_broad;
   VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb_ssbo);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);

   /* 1. No barrier between two launches: zero mid-stream barriers, 0x1ff at close. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   emit_launch(&f, &pure);
   assert(f.cs.stats.flushes == 0);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
   assert(f.cs.stats.flushes == 1);
   fixture_fini(&f);

   /* 2. Broad ALL_COMMANDS barrier between two launches. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   assert(f.cmd.state.cs.cdm_barrier_full_needed);
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 3. Pure SSBO barrier merged with a broader barrier before launch 2. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 4. Image producer -> pure SSBO barrier -> pure consumer. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &img);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 5. Pure producer -> pure SSBO barrier -> image consumer. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &img);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 6. Pure producer -> pure SSBO barrier -> stream close (no launch 2). */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
   assert(f.cs.stats.flushes == 1);
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(!f.cmd.state.cs.cdm_stream_has_images);
   fixture_fini(&f);
}

/* G14G narrowing, sparse devices, and fullcdmbarrier overrides. */
static void
test_full_word_and_overrides(void)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);

   /* G14G uses the reduced 0x1ff AGX2 default word and narrows pure SSBO
    * barriers to 0x170 like G13G/G13X/G14X. */
   fixture_init(&f, AGX_CHIP_G14G, 14, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   fixture_fini(&f);

   /* Sparse resource created before launch 2 inhibits narrowing. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   p_atomic_set(&f.dev.sparse_used, 1);
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);

   /* fullcdmbarrier ends the stream at the barrier and emits 0xfffff. */
   fixture_init(&f, AGX_CHIP_G13X, 13, HK_PERF_FULLCDMBARRIER);
   uint32_t *b1 = emit_launch(&f, &pure);
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);
}

/* Non-M5 HAL300 (G18G) keeps open unsealed compute streams alive across
 * non-host pipeline barriers without AGX2 narrowing state, while sealed/empty
 * streams, pending immediate writes, end timestamps, host barriers,
 * fullcdmbarrier, and open graphics batches still end the compute stream. */
static void
test_stream_open_limits(void)
{
   struct fixture f;
   VkMemoryBarrier2 mb, mb_broad, mb_host;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);
   mb_host = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   VkDependencyInfo dep_host = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_host,
   };

   /* G18G open unsealed stream stays open across compute/general barriers. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.cs.stats.cmds = 1;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   assert(!f.cmd.state.cs.cdm_barrier_pending);

   /* Host access, sealed stream, empty stream, imm_writes, end timestamp,
    * open graphics batch, and FULLCDMBARRIER still close the G18G stream. */
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(f.cs.cdm_barrier_split);
   f.cs.cdm_barrier_split = false;
   f.cs.g18_dispatch_sealed = true;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!hk_cdm_visibility_flush_needed(&f.dev, &f.cs, false));
   f.cs.g18_dispatch_sealed = false;

   f.cs.stats.cmds = 0;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.stats.cmds = 1;

   f.cs.imm_writes.size = sizeof(uint64_t);
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.imm_writes.size = 0;

   f.cs.timestamp.end.handle = 1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.timestamp.end.handle = 0;

   struct hk_cs g18_gfx = {0};
   f.cmd.current_cs.gfx = &g18_gfx;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cmd.current_cs.gfx = NULL;

   f.dev.perftest = HK_PERF_FULLCDMBARRIER;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cs.cdm_barrier_split);
   fixture_fini(&f);

   /* Open graphics batch on AGX2 must also end the compute stream. */
   fixture_init(&f, AGX_CHIP_G13X, 13, 0);
   struct hk_cs gfx_cs = {0};
   f.cs.stats.cmds = 1;
   f.cmd.current_cs.gfx = &gfx_cs;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.state.cs.cdm_barrier_full_needed);
   fixture_fini(&f);
}

static void
test_defer_flush_g13(enum agx_chip chip)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   VkMemoryBarrier2 mb_ssbo, mb_broad;
   VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb_ssbo);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);

   /* 1. Two independent launches: zero barriers between them, 0x1ff at close. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   size_t len1 = (uint8_t *)f.cs.current - f.stream;
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   assert((size_t)((uint8_t *)f.cs.current - f.stream) == 2 * len1);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 1);
   uint32_t *end_w = (uint32_t *)f.cs.current - 1;
   assert(*end_w == barrier_record(0x1ffu));
   assert(sparse_site_recorded(&f.cmd, end_w));
   fixture_fini(&f);

   /* 2. Pure SSBO barrier between two launches emits 0x170; stream close emits
    * 0x1ff; late sparse patching upgrades both to 0xfffff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &pure);
   uint32_t *mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x170u));
   assert(sparse_site_recorded(&f.cmd, mid_w));
   assert(f.cs.cdm_flush_pending);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(!f.cs.cdm_flush_pending);
   uint32_t *tail_w = (uint32_t *)f.cs.current - 1;
   assert(*tail_w == barrier_record(0x1ffu));
   assert(sparse_site_recorded(&f.cmd, tail_w));
   p_atomic_set(&f.dev.sparse_used, 1);
   struct vk_command_buffer *cmds[] = {&f.cmd.vk};
   hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
   assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);

   /* 3. Broad barrier between two launches emits 0x1ff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   emit_launch(&f, &pure);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(f.cs.cdm_flush_pending);
   fixture_fini(&f);

   /* 4. Deferred launch followed by in_meta launch flushes 0x1ff before meta
    * and meta emits trailing 0x1ff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   f.cmd.in_meta = true;
   uint32_t *meta_tail = emit_launch(&f, &pure);
   f.cmd.in_meta = false;
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*meta_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   fixture_fini(&f);

   /* 5. Internal precomp launches (e.g. query reset -> query copy on the same
    * stream) never defer: each emits its own trailing 0x1ff flush. */
   fixture_init(&f, chip, 13, 0);
   uint32_t *p1_tail = emit_precomp_launch(&f);
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 1);
   uint32_t *p2_tail = emit_precomp_launch(&f);
   assert(*p2_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 6. Deferred app dispatch followed by precomp drains 0x1ff before precomp
    * and emits trailing 0x1ff after precomp. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   after_l1 = f.cs.current;
   p1_tail = emit_precomp_launch(&f);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 7. Deferred app dispatch -> pure SSBO barrier -> precomp must upgrade the
    * pending barrier to full 0x1ff (not 0x170) and flush after precomp. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   p1_tail = emit_precomp_launch(&f);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 8. fullcdmbarrier disables deferral and emits 0xfffff per launch. */
   fixture_init(&f, chip, 13, HK_PERF_FULLCDMBARRIER);
   uint32_t *b1 = emit_launch(&f, &pure);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(!f.cs.cdm_flush_pending);
   fixture_fini(&f);
}

/* hk_cdm_flush_recorded() and hk_cdm_flush_orders_image_writes() describe what
 * the flush does: a chip whose stream gets no record must not claim that the
 * stream orders anything. */
static void
test_flush_capability_matches_stream(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen, clusters;
   } cases[] = {
      {AGX_CHIP_G13G, 13, 1}, {AGX_CHIP_G13X, 13, 2}, {AGX_CHIP_G14G, 14, 1},
      {AGX_CHIP_G14X, 14, 2}, {AGX_CHIP_G15G, 15, 1}, {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G15C, 15, 4}, {AGX_CHIP_G16G, 16, 1}, {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G17G, 17, 1}, {AGX_CHIP_G17S, 17, 2}, {AGX_CHIP_G17C, 17, 4},
      {AGX_CHIP_G17D, 17, 8}, {AGX_CHIP_G18G, 18, 1},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned memory = 0; memory < 2; ++memory) {
         struct fixture f;
         fixture_init(&f, cases[i].chip, cases[i].gen, 0);
         f.dev.dev.params.num_clusters_total = cases[i].clusters;
         f.cs.stats.cmds = 1;
         hk_cdm_visibility_flush(&f.dev, &f.cs, memory);

         const bool recorded = f.cs.current != f.cs.start;
         assert(recorded == (f.cs.strong_flush_end != NULL));
         assert(recorded == hk_cdm_flush_recorded(&f.dev));
         assert(recorded || !hk_cdm_flush_orders_image_writes(&f.dev));
         fixture_fini(&f);
      }
   }
}

static void
agx3_reset_cs_with_weak_barrier(struct fixture *f)
{
   f->cs.current = f->stream + 64;
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.strong_flush_end = NULL;
   f->cs.memory_flush_end = NULL;
   f->cs.pending_ssbo_barrier_end = NULL;
   f->cs.pending_ssbo_image_flush = false;
   f->cs.app_dispatch_end = f->cs.current;
   f->cs.stats.cmds = 1;
   f->cs.stats.flushes = 0;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.sync.xfer_write_count = 0;
   f->cmd.sync.xfer_any = NULL;
}

static void
test_agx3_war_and_layout_barrier_flushes(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
   } chips[] = {
      {AGX_CHIP_G15G, 15},
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
      {AGX_CHIP_G17S, 17},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.dev.params.num_clusters_total = 1;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      struct hk_image plain_img;
      memset(&plain_img, 0, sizeof(plain_img));
      plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      plain_img.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_STORAGE_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;

      /* 1. Empty VkDependencyInfo is a complete no-op: preserves suspended
       * pass, sync.epoch, and open weak barrier. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.suspended_pass.valid = true;
      const uint32_t epoch0 = f.cmd.sync.epoch;
      const VkDependencyInfo empty = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      };
      hk_CmdPipelineBarrier2(cb, &empty);
      assert(f.cmd.suspended_pass.valid);
      assert(f.cmd.sync.epoch == epoch0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == f.cs.current);

      /* 2. TOP_OF_PIPE -> FRAGMENT_SHADER (src_kinds == 0) does not bump
       * sync.epoch or emit a CDM flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      const uint32_t epoch1 = f.cmd.sync.epoch;
      VkImageMemoryBarrier2 init_bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&plain_img),
      };
      const VkDependencyInfo init_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &init_bar,
      };
      hk_CmdPipelineBarrier2(cb, &init_dep);
      assert(f.cmd.sync.epoch == epoch1);
      assert(f.cs.strong_flush_end == NULL);

      /* 3. WAR image layout transition (SHADER_READ_ONLY -> GENERAL,
       * COMPUTE -> COMPUTE, SHADER_READ -> SHADER_WRITE) keeps the weak
       * ordering record instead of upgrading to a strong flags=5 flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 war_img = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&plain_img),
      };
      const VkDependencyInfo war_img_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &war_img,
      };
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);

      /* 4. Cross-stage WAR (ALL_COMMANDS -> ALL_COMMANDS, SHADER_READ ->
       * SHADER_WRITE) also keeps the weak ordering record. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 all_war = war_img;
      all_war.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      all_war.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      all_war.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      all_war.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      const VkDependencyInfo all_war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &all_war,
      };
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);

      /* 5. Safety: RAW image transition MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 raw_img = war_img;
      raw_img.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      raw_img.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      raw_img.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      raw_img.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      const VkDependencyInfo raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &raw_img,
      };
      hk_CmdPipelineBarrier2(cb, &raw_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 6. Safety: WAW image barrier MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 waw_img = war_img;
      waw_img.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      waw_img.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      const VkDependencyInfo waw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &waw_img,
      };
      hk_CmdPipelineBarrier2(cb, &waw_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 7. Safety: visibility-only half (srcAccess = 0, dstAccess = READ)
       * MUST emit a strong flush (Vulkan dependency chain). */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 vis_img = war_img;
      vis_img.srcAccessMask = 0;
      vis_img.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      const VkDependencyInfo vis_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &vis_img,
      };
      hk_CmdPipelineBarrier2(cb, &vis_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 8. Safety: queue-family ownership transfer MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 qf_img = war_img;
      qf_img.srcAccessMask = 0;
      qf_img.dstAccessMask = 0;
      qf_img.srcQueueFamilyIndex = 0;
      qf_img.dstQueueFamilyIndex = 1;
      const VkDependencyInfo qf_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &qf_img,
      };
      hk_CmdPipelineBarrier2(cb, &qf_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 9. Safety: pending transfer write forgotten into graphics MUST flush
       * even on a WAR access mask. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.sync.xfer_any = &f.cs;
      VkMemoryBarrier2 xfer_gfx_war = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      };
      const VkDependencyInfo xfer_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &xfer_gfx_war,
      };
      hk_CmdPipelineBarrier2(cb, &xfer_gfx_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 10. Dynamic host-alias tracking: a pure WAR barrier with alias_live==0
       * records no alias patch site (it has no writes to make available even if
       * an alias is imported later), whereas HK_PERF_WEAKBARRIER on a RAW
       * barrier still records one. */
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cmd.alias_sites.size == 0 && f.cs.alias_sites == 0);

      VkMemoryBarrier2 cs_raw = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      const VkDependencyInfo cs_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_raw,
      };
      f.dev.perftest |= HK_PERF_WEAKBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);
      f.dev.perftest &= ~HK_PERF_WEAKBARRIER;
      f.dev.host_alias.dynamic = false;

      /* 11. Active VA aliasing (alias_live > 0): pure WAR/execution barriers
       * still keep the weak ordering tail and never upgrade an existing
       * non-memory-scoped strong flush, while RAW, WAW, visibility-only, QFOT,
       * xfer-to-gfx, and HK_PERF_WEAKBARRIER RAW barriers still take memory
       * scope on VA-tagged chips. */
      const bool expect_mem_scope =
         hk_va_tagged_caches(chips[ci].chip) &&
         hk_cdm_memory_scope_form(&f.dev);
      p_atomic_set(&f.dev.alias_live, 1);

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.stats.flushes == 0);

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.stats.flushes == 0);

      /* Existing non-memory strong flush is not upgraded by a pure WAR. */
      agx3_reset_cs_with_weak_barrier(&f);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.stats.flushes == 1);

      /* Safety under alias_live > 0: RAW, WAW, visibility-only, QFOT, and
       * pending xfer-to-gfx MUST emit a strong (memory-scoped where applicable)
       * flush. */
      const VkDependencyInfo *must_flush[] = {
         &raw_dep,
         &waw_dep,
         &vis_dep,
         &qf_dep,
      };
      for (unsigned mi = 0; mi < ARRAY_SIZE(must_flush); ++mi) {
         agx3_reset_cs_with_weak_barrier(&f);
         hk_CmdPipelineBarrier2(cb, must_flush[mi]);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);
      }

      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.sync.xfer_any = &f.cs;
      hk_CmdPipelineBarrier2(cb, &xfer_gfx_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);

      /* HK_PERF_WEAKBARRIER still obeys !alias_scope on RAW barriers, while
       * pure cross-stage WAR barriers stay weak even with WEAKBARRIER set. */
      f.dev.perftest |= HK_PERF_WEAKBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      if (hk_va_tagged_caches(chips[ci].chip)) {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);
      } else {
         assert(f.cs.strong_flush_end == NULL);
      }

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.stats.flushes == 0);
      f.dev.perftest &= ~HK_PERF_WEAKBARRIER;
      p_atomic_set(&f.dev.alias_live, 0);

      /* 12. Pure compute-stream SSBO barriers on chips with
       * AGX_CAP_CDM_PURE_SSBO_WEAK keep the weak 0x60000160 ordering record
       * when !alias_scope, !cdm_stream_has_images, !gfx_open, !as_build, and
       * !xfer_pending, while recording pending_ssbo_barrier_end and an alias
       * patch site; other chips, image-stream, as_build, fullcdmbarrier, and
       * active-alias cases still emit a strong flush. */
      const bool weak_ssbo_chip =
         agx_chip_has_cap(chips[ci].chip, AGX_CAP_CDM_PURE_SSBO_WEAK);
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.app_dispatch_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* Broad SHADER_READ (covering UBO/sampled/storage reads) stays weak on
       * weak_ssbo_chip with pending_ssbo_image_flush set when no prior
       * image/ray-query dispatch ran, and upgrades on the next
       * image/texel/ray-query dispatch; other chips emit a strong flush
       * immediately. */
      VkMemoryBarrier2 cs_broad_read = cs_raw;
      cs_broad_read.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
      const VkDependencyInfo cs_broad_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_broad_read,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_broad_read_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* DRAW_INDIRECT / INDIRECT_COMMAND_READ and COPY / TRANSFER_READ/WRITE
       * stay deferred on weak_ssbo_chip (with pending_ssbo_image_flush set so
       * any actual indirect or transfer dispatch upgrades the barrier in place
       * before executing), while other chips and pending transfers/imm_writes
       * still flush immediately. */
      VkMemoryBarrier2 cs_ind_raw = cs_raw;
      cs_ind_raw.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_2_COPY_BIT;
      cs_ind_raw.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT;
      cs_ind_raw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_2_COPY_BIT;
      cs_ind_raw.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                 VK_ACCESS_2_TRANSFER_READ_BIT;
      const VkDependencyInfo cs_ind_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_ind_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* With pending transfer work, COPY/TRANSFER barrier MUST flush immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cmd.sync.xfer_any = &f.cs;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.pending_ssbo_barrier_end == NULL);
      assert(!f.cs.pending_ssbo_image_flush);
      f.cmd.sync.xfer_any = NULL;

      /* An unrelated SSBO-only dispatch between a narrowed SSBO barrier and a
       * later storage-texel/image or indirect dispatch MUST retain
       * pending_ssbo_image_flush so the later dispatch still emits a strong
       * flush. A read-only texture or SSBO-only indirect dispatch flushes
       * before running (`needs_flush = true`) without poisoning
       * `cdm_stream_has_images` (`writes_images = false`) for subsequent SSBO
       * barriers. */
      if (weak_ssbo_chip) {
         agx3_reset_cs_with_weak_barrier(&f);
         util_dynarray_clear(&f.cmd.alias_sites);
         f.cs.alias_sites = 0;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);

         /* Unrelated SSBO-only dispatch runs and appends its own weak tail. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;

         /* Read-only texture or indirect SSBO-only dispatch flushes pending
          * SSBO writes before executing, but leaves cdm_stream_has_images false. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 1);

         /* Next SSBO barrier after that read-only/indirect dispatch stays weak. */
         f.cs.current = f.stream + 192;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
         assert(f.cs.strong_flush_end != f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);

         /* Later storage-image-writing dispatch triggers the deferred flush
          * AND sets cdm_stream_has_images so the following barrier flushes. */
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 2);

         /* Closing a stream with an unfulfilled pending_ssbo_image_flush also
          * flushes at stream end so later streams/merges see the writes. */
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, false);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 1);
      }

      /* Compute + graphics shader stages with storage-only access also stay weak
       * on weak_ssbo_chip when no graphics stream is open. */
      VkMemoryBarrier2 cs_gfx_raw = cs_raw;
      cs_gfx_raw.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      cs_gfx_raw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      const VkDependencyInfo cs_gfx_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_gfx_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_gfx_raw_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
      }

      /* Stream with prior image dispatch MUST emit a strong flush and clear
       * cdm_stream_has_images. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.pending_ssbo_barrier_end == NULL);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* UNIFORM_READ stays weak on weak_ssbo_chip (coherent with prior SSBO
       * writes for both main-program and CProg preamble loads) and strong
       * elsewhere; MEMORY_READ MUST still emit a strong flush on every chip. */
      VkMemoryBarrier2 cs_ubo_raw = cs_raw;
      cs_ubo_raw.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
      const VkDependencyInfo cs_ubo_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_ubo_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_ubo_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
      }

      VkMemoryBarrier2 cs_mem_raw = cs_raw;
      cs_mem_raw.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
      const VkDependencyInfo cs_mem_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_mem_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_mem_dep);
      assert(f.cs.strong_flush_end == f.cs.current);

      /* FULLCDMBARRIER override forces a strong flush. */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

      f.dev.host_alias.dynamic = false;

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
}

static void
test_m5_indirect_refit_visibility(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G17C, 17, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 4;
   f.cs.stats.cmds = 1;
   f.cs.current = f.stream + AGX3_CDM_BARRIER_SIZE;
   f.cs.weak_barrier_end = f.cs.current;

   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                          hk_m5_update_barrier_info());

   uint8_t flush[AGX3_CDM_BARRIER_SIZE];
   assert(hk_cdm_pack_visibility_flush(&f.dev, false, flush));
   assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.current == f.stream + sizeof(flush));
   assert(memcmp(f.stream, flush, sizeof(flush)) == 0);
   fixture_fini(&f);
}


static struct hk_cs *
alloc_g18g_cdm_cs(struct hk_cmd_buffer *cmd, uint8_t *buf, size_t cap,
                  size_t used, uint32_t cmds)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs != NULL);
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->start = buf;
   cs->current = buf + used;
   cs->end = buf + cap;
   cs->stats.cmds = cmds;
   cs->stats.calls = cmds;
   cs->sync.kind = HK_SYNC_COMPUTE;
   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static void
destroy_all_control_streams(struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
}

/* Final stream-list test: hk_cmd_buffer_merge_control_streams() merges
 * ordinary adjacent G18G compute streams up to HK_G18_BATCH_LAUNCHES, while
 * preserving mandatory boundaries from HOST-access barriers and
 * FULLCDMBARRIER (including through an earlier merge into the preceding
 * stream). */
static void
test_g18g_merge_control_streams_preserves_barrier_splits(void)
{
   struct fixture f;
   VkMemoryBarrier2 mb_comp, mb_host;
   VkDependencyInfo dep_comp = make_ssbo_dep(&mb_comp);
   mb_host = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   VkDependencyInfo dep_host = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_host,
   };
   uint8_t buf_a[0x1000], buf_b[0x1000], buf_c[0x1000];

   /* 1. Control: two ordinary adjacent G18G streams (63 + 1 launches) merge. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, HK_G18_BATCH_LAUNCHES - 1);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 1);
   struct hk_cs *only = list_first_entry(&f.cmd.control_streams, struct hk_cs, node);
   assert(only->stats.cmds == HK_G18_BATCH_LAUNCHES);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 2. HOST-access barrier closes stream 1 and final merge keeps both separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   struct hk_cs *s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   f.cmd.current_cs.cs = s1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(s1->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 3. FULLCDMBARRIER closes stream 1 and final merge keeps both separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, HK_PERF_FULLCDMBARRIER);
   list_inithead(&f.cmd.control_streams);
   s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   f.cmd.current_cs.cs = s1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_comp));
   assert(s1->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 4. Three streams [A, B(host-split), C]: A+B merge preserving B's split, C stays separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   struct hk_cs *sa = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   struct hk_cs *sb = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   f.cmd.current_cs.cs = sb;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(sb->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_c, sizeof(buf_c), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   assert(sa->stats.cmds == 2 && sa->cdm_barrier_split);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 5. Launch cap still splits 63 + 2 launches. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, HK_G18_BATCH_LAUNCHES - 1);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 2);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);
}


static void
test_hal200_flush_pending_indirect_for_chip(enum agx_chip chip, unsigned arch)
{
   assert(hk_agx3_can_batch_indirect_compute(chip));
   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = chip,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   /* 1. Three overlap-eligible launches elide the two interior weak barriers
    *    (24 + 24 + 28 = 76 bytes) and leave weak_barrier_end / app_dispatch_end
    *    pointing to the final launch's weak barrier. */
   struct fixture f;
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 2. A non-overlap launch in the middle suppresses barrier elision on both
    *    adjacent boundaries (28 + 28 + 28 = 84 bytes). */
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   const bool flags[3] = {true, false, true};
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = flags[i],
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          3 * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 3. A pipeline barrier flushes pending indirect launches before recording
    *    its barrier flush on the final launch's weak barrier. */
   fixture_init(&f, chip, arch, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 4;
   f.cs.current = f.stream;
   f.cs.stats.cmds = 2;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

static void
test_g17p_flush_pending_indirect(void)
{
   test_hal200_flush_pending_indirect_for_chip(AGX_CHIP_G17P, 17);
   test_hal200_flush_pending_indirect_for_chip(AGX_CHIP_G16G, 16);
}

static void
test_g15s_flush_pending_indirect(void)
{
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G17P));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15S));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G16G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G13G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G14X));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15C));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G17G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G18G));

   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G15S,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   uint8_t weak_bytes[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info weak_info = {
      .chip = AGX_CHIP_G15S,
      .flags = 0,
      .wide_visibility = false,
   };
   assert(agx3_cdm_barrier_pack(&weak_info, weak_bytes));

   uint8_t wide_bytes[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info wide_info = {
      .chip = AGX_CHIP_G15S,
      .flags = 0x5,
      .wide_visibility = true,
   };
   assert(agx3_cdm_barrier_pack(&wide_info, wide_bytes));

   /* 1. Normal path: K grid helpers end with a trailing weak barrier.
    *    hk_flush_pending_indirect() upgrades that single weak barrier in place
    *    to G15 wide visibility (0x600215fe, 0 extra bytes), then emits 3
    *    overlap-eligible launches (24 + 24 + 28 = 76 bytes). */
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert(f.cs.stats.flushes == 1);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE +
             2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 2. Chunk-switch path (weak_barrier_end == NULL): appends one 4-byte G15
    *    wide visibility flush before the 3 indirect launches. */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   f.cs.current = (uint32_t *)f.stream;
   f.cs.weak_barrier_end = NULL;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE +
             2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 3. Non-overlap middle launch suppresses barrier elision on both adjacent
    *    boundaries (28 + 28 + 28 = 84 bytes after the upgraded wide flush). */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   const bool flags[3] = {true, false, true};
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = flags[i],
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE + 3 * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 4. Pipeline barrier flushes pending indirect launches first (upgrading
    *    the helper tail to G15 wide visibility for the CDM indirect fetch);
    *    a pure compute-stream SSBO barrier then leaves the final indirect
    *    tail weak (0x60000160) on G15S, while a subsequent non-SSBO barrier
    *    upgrades that final tail in place to wide visibility (0x600215fe). */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 2;
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.stats.cmds = 2;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   const size_t expected_len = AGX3_CDM_BARRIER_SIZE +
                               AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
                               AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE;
   assert((uint8_t *)f.cs.current - f.stream == expected_len);
   assert(memcmp(f.stream + expected_len - sizeof(weak_bytes), weak_bytes,
                 sizeof(weak_bytes)) == 0);

   mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert((uint8_t *)f.cs.current - f.stream == expected_len);
   assert(memcmp(f.stream + expected_len - sizeof(wide_bytes), wide_bytes,
                 sizeof(wide_bytes)) == 0);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

int
main(void)
{
   test_flush_capability_matches_stream();
   test_m5_indirect_refit_visibility();
   test_g17p_flush_pending_indirect();
   test_g15s_flush_pending_indirect();
   test_pure_ssbo_narrows_between_launches(AGX_CHIP_G14X, 14);
   test_pure_ssbo_narrows_before_chunk_switch();
   test_conservative_cases_keep_default_word();
   test_full_word_and_overrides();
   test_stream_open_limits();
   test_g18g_merge_control_streams_preserves_barrier_splits();
   test_defer_flush_g13(AGX_CHIP_G13G);
   test_defer_flush_g13(AGX_CHIP_G13X);
   test_defer_flush_g13(AGX_CHIP_G14G);
   test_defer_flush_g13(AGX_CHIP_G14X);
   test_agx3_war_and_layout_barrier_flushes();
   printf("hk_cdm_barrier_stream: all checks passed\n");
   return 0;
}
