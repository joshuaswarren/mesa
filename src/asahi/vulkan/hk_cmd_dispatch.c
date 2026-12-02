/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "libagx/query.h"
#include "vulkan/vulkan_core.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_pack.h"
#include "agx_scratch.h"
#include "agx_tilebuffer.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_sampler_index.h"
#include "hk_g17p_patch.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_agx3_ioto_program_core.h"
#include "asahi/compiler/agx3_compute_program.h"
#include "asahi/compiler/agx3_transcode.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "asahi/genxml/agx3_cmdstream.h"
#include "asahi/lib/agx3_g17p_grid_helper_core.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "pool.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

/* EXP-G1b's native access::write argument is a PBE pointer followed by a
 * pointer to this control descriptor, including when it follows a sampled
 * texture in the argument table. It is not the read_write clamp scalar. */
static const uint8_t hk_g17p_native_write_control[32] = {
   0x08, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
};

#define HK_G17P_COMPUTE_MAX_RANGES 8u
#define HK_G17P_LOADER_MAX_SHAPES  4u
static_assert(HK_G17P_COMPUTE_MAX_RANGES <= HK_G17P_PATCH_MAX_RANGES,
              "patch plan capacity");

/* The uniform loader of a G17P launch, composed once per program, uniform
 * layout and address shape (hk_g17p_patch.h); each launch copies it with its
 * own range base immediates. */
struct hk_g17p_loader {
   struct hk_g17p_loader *next;

   uint64_t shader_va;
   uint64_t constant_program_va;
   const struct agx3_cprog_inputs *cprog_inputs;
   struct agx3_cdm_direct_template_sources launch_sources;
   uint32_t shader_binary_size;
   uint32_t scratch_size;
   uint32_t compiler_d;
   uint32_t threadgroup_memory_size_B;
   uint32_t constant_program_size;
   uint16_t nr_gprs;
   bool compiler_d_valid;
   bool constant_program_prelude;
   enum agx_ioto_g17p_compute_ldshdr_f1 kind;
   uint8_t range_count;
   uint16_t range_start[HK_G17P_COMPUTE_MAX_RANGES];
   uint16_t range_size[HK_G17P_COMPUTE_MAX_RANGES];

   struct agx3_compute_program launch;
   uint16_t length;
   struct hk_g17p_patch_plan plan;
   uint8_t bytes[];
};

/* Hot recording needs only the published loader bytes for tracing and the
 * compact launch record. Keep the maximum-size composer object off the draw
 * stack; one such frame crosses a host page boundary and faults on the first
 * software tessellation/geometry draw. */
struct hk_g17p_compute_program_ref {
   const uint8_t *bytes;
   uint16_t length;
   struct agx3_compute_program launch;
};

static void
hk_g17p_loader_list_free(void **head)
{
   struct hk_g17p_loader *l = p_atomic_read(head);
   while (l) {
      struct hk_g17p_loader *next = l->next;
      free(l);
      l = next;
   }
   *head = NULL;
}

void
hk_g17p_compute_program_cache_finish(struct hk_device *dev)
{
   for (unsigned i = 0; i < LIBAGX_NUM_PROGRAMS; ++i)
      hk_g17p_loader_list_free(&dev->g17p_compute_program_cache.templates[i]);
}

void
hk_g17p_linked_compute_cache_finish(struct hk_linked_shader *linked)
{
   hk_g17p_loader_list_free(&linked->g17p_compute_templates);
}

static bool
hk_g17p_loader_matches(const struct hk_g17p_loader *l,
                       const struct agx3_g17p_compute_program_desc *d)
{
   if (l->shader_va != d->shader_va || l->kind != d->ldshdr_f1 ||
       l->range_count != d->uniform_range_count ||
       l->shader_binary_size != d->shader_binary_size ||
       l->scratch_size != d->scratch_size || l->nr_gprs != d->nr_gprs ||
       l->compiler_d_valid != d->compiler_d_valid ||
       l->compiler_d != d->compiler_d ||
       l->threadgroup_memory_size_B != d->threadgroup_memory_size_B ||
       l->launch_sources.ti_spill_bytes != d->launch_sources.ti_spill_bytes ||
       l->launch_sources.ti_largest_ipr_bytes !=
          d->launch_sources.ti_largest_ipr_bytes ||
       l->launch_sources.ray_traversal_depth_nonzero !=
          d->launch_sources.ray_traversal_depth_nonzero ||
       l->constant_program_va != d->constant_program.code_va ||
       l->constant_program_size != d->constant_program.code_size ||
       l->constant_program_prelude != d->constant_program.request_prelude ||
       l->cprog_inputs != d->cprog_inputs)
      return false;

   for (unsigned i = 0; i < l->range_count; ++i) {
      if (l->range_start[i] != d->uniform_ranges[i].start_halfs ||
          l->range_size[i] != d->uniform_ranges[i].size_halfs)
         return false;
   }
   return true;
}

static struct hk_g17p_loader *
hk_g17p_loader_create(struct hk_device *dev,
                      const struct agx3_g17p_compute_program_desc *desc,
                      bool independent)
{
   if (desc->uniform_range_count > HK_G17P_COMPUTE_MAX_RANGES)
      return NULL;

   struct agx_ioto_load_relocation rels[HK_G17P_PATCH_MAX_RELOCS];
   size_t rel_count = 0;
   struct agx3_g17p_compute_program_desc composed = *desc;
   /* Any aligned address inside the USC window: the bytes do not depend on
    * it, and every launch binds its own copy. */
   composed.program_va = dev->dev.shader_base + 0x10000;
   composed.relocations = rels;
   composed.relocation_capacity = ARRAY_SIZE(rels);
   composed.relocation_count = &rel_count;
   composed.patchable = independent;

   /* The composer's output object is too large for the recording stack. */
   struct agx3_g17p_compute_program *program = malloc(sizeof(*program));
   if (!program)
      return NULL;

   struct hk_g17p_loader *l = NULL;
   if (!agx3_g17p_compute_program_generate(dev->dev.chip, &composed,
                                           program))
      goto out;

   l = calloc(1, sizeof(*l) + program->length);
   if (!l)
      goto out;

   *l = (struct hk_g17p_loader){
      .shader_va = desc->shader_va,
      .constant_program_va = desc->constant_program.code_va,
      .cprog_inputs = desc->cprog_inputs,
      .launch_sources = desc->launch_sources,
      .shader_binary_size = desc->shader_binary_size,
      .scratch_size = desc->scratch_size,
      .compiler_d = desc->compiler_d,
      .threadgroup_memory_size_B = desc->threadgroup_memory_size_B,
      .constant_program_size = desc->constant_program.code_size,
      .nr_gprs = desc->nr_gprs,
      .compiler_d_valid = desc->compiler_d_valid,
      .constant_program_prelude = desc->constant_program.request_prelude,
      .kind = desc->ldshdr_f1,
      .range_count = desc->uniform_range_count,
      .launch = program->launch,
      .length = program->length,
   };
   memcpy(l->bytes, program->bytes, program->length);
   for (unsigned i = 0; i < l->range_count; ++i) {
      l->range_start[i] = desc->uniform_ranges[i].start_halfs;
      l->range_size[i] = desc->uniform_ranges[i].size_halfs;
   }

   if (!hk_g17p_patch_plan_init(&l->plan, desc->uniform_ranges,
                                desc->uniform_range_count, rels, rel_count,
                                program->length, independent)) {
      free(l);
      l = NULL;
   }

out:
   free(program);
   return l;
}

/* The loader for desc's program and uniform layout, composed on first use.
 * Lists are shared by every command buffer of the device. */
static const struct hk_g17p_loader *
hk_g17p_loader_get(struct hk_device *dev, void **head,
                   const struct agx3_g17p_compute_program_desc *desc)
{
   unsigned shapes = 0;
   for (struct hk_g17p_loader *l = p_atomic_read(head); l; l = l->next) {
      if (!hk_g17p_loader_matches(l, desc))
         continue;
      if (hk_g17p_patch_plan_fits(&l->plan, desc->uniform_ranges))
         return l;
      ++shapes;
   }

   /* A layout whose ranges keep moving relative to each other gets one
    * program with a base per range, which fits any addresses. */
   struct hk_g17p_loader *created =
      hk_g17p_loader_create(dev, desc, shapes >= HK_G17P_LOADER_MAX_SHAPES);
   if (!created)
      return NULL;

   while (true) {
      struct hk_g17p_loader *first = p_atomic_read(head);
      for (struct hk_g17p_loader *l = first; l; l = l->next) {
         if (hk_g17p_loader_matches(l, desc) &&
             hk_g17p_patch_plan_fits(&l->plan, desc->uniform_ranges)) {
            free(created);
            return l;
         }
      }
      created->next = first;
      if (p_atomic_cmpxchg_ptr(head, first, created) == first)
         return created;
   }
}

/* Copy the loader into the command buffer with ranges' addresses. */
static bool
hk_g17p_loader_emit(struct hk_cmd_buffer *cmd, const struct hk_g17p_loader *l,
                    const struct agx3_ioto_uniform_range *ranges,
                    uint64_t *program_va, struct hk_g17p_compute_program_ref *out)
{
   struct hk_ioto_reservation r;
   if (!hk_cmd_reserve_ioto_program(cmd, l->length, "G17P loader", &r))
      return false;

   memcpy(r.map, l->bytes, l->length);
   hk_g17p_patch_plan_apply(&l->plan, ranges, r.map);

   const uint64_t va = hk_cmd_publish_ioto_program(cmd, &r, l->length);
   if (!va)
      return false;

   *program_va = va;
   *out = (struct hk_g17p_compute_program_ref){
      .bytes = r.map,
      .length = l->length,
      .launch = l->launch,
   };
   out->launch.program_va = va;
   return true;
}

static bool
hk_g17p_precompiled_uniform_data_size(
   const struct agx_precompiled_shader *prog, size_t argument_size,
   size_t *uniform_data_size)
{
   if (!prog->info.printf_uniform) {
      *uniform_data_size = argument_size;
      return true;
   }

   if (prog->info.printf_uniform < AGX_ABI_AGX3_PRECOMP_ARG_HALFS)
      return false;

   const size_t printf_offset_B =
      (size_t)(prog->info.printf_uniform - AGX_ABI_AGX3_PRECOMP_ARG_HALFS) * 2;
   *uniform_data_size =
      MAX2(argument_size, printf_offset_B + sizeof(uint64_t));
   return true;
}

static bool
hk_g17p_compute_program_cache_prewarm_kind(
   struct hk_device *dev, enum libagx_program idx, size_t data_size,
   enum agx_ioto_g17p_compute_ldshdr_f1 kind)
{
   struct agx_precompiled_shader *prog =
      agx_get_precompiled(&dev->bg_eot, idx);
   if (!prog || prog->info.rodata.size_16)
      return prog != NULL;

   size_t uniform_data_size;
   if (!hk_g17p_precompiled_uniform_data_size(prog, data_size,
                                               &uniform_data_size))
      return false;

   uint32_t uploaded_size;
   uint16_t uniform_size_halfs;
   if (!hk_agx3_g17p_precompiled_data_layout(
          uniform_data_size, &uploaded_size, &uniform_size_halfs))
      return false;

   struct agx3_cdm_direct_template_sources launch_sources;
   if (!agx3_cdm_direct_template_sources_compute(false, false, false,
                                                  &launch_sources))
      return false;

   const uint32_t threadgroup_memory_size_B =
      prog->info.local_size
         ? MAX2(256u, ALIGN_POT(prog->info.local_size, 64u))
         : 0;
   const struct agx3_ioto_uniform_range range = {
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = uniform_size_halfs,
      .address = dev->dev.shader_base,
   };
   const struct agx3_g17p_compute_program_desc desc = {
      .shader_va = prog->ptr + prog->entry_offset,
      .uniform_ranges = &range,
      .uniform_range_count = 1,
      .shader_binary_size = prog->info.main_size,
      .scratch_size = prog->info.agx3_tps_size,
      .nr_gprs = prog->info.nr_gprs,
      .compiler_d_valid = true,
      .compiler_d = (uint32_t)prog->info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B = threadgroup_memory_size_B,
      .launch_sources = launch_sources,
      .ldshdr_f1 = kind,
   };
   return hk_g17p_loader_get(dev, &dev->g17p_compute_program_cache.templates[idx],
                             &desc) != NULL;
}

bool
hk_g17p_compute_program_cache_prewarm(struct hk_device *dev,
                                      enum libagx_program program,
                                      size_t data_size)
{
   return hk_g17p_compute_program_cache_prewarm_kind(
             dev, program, data_size,
             AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3) &&
          hk_g17p_compute_program_cache_prewarm_kind(
             dev, program, data_size,
             AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1);
}

void
hk_cmd_buffer_begin_compute(struct hk_cmd_buffer *cmd,
                            const VkCommandBufferBeginInfo *pBeginInfo)
{
}

void
hk_cmd_invalidate_compute_state(struct hk_cmd_buffer *cmd)
{
   struct hk_push_descriptor_set *push[HK_MAX_SETS];
   memcpy(push, cmd->state.cs.descriptors.push, sizeof(push));
   memset(&cmd->state.cs, 0, sizeof(cmd->state.cs));
   memcpy(cmd->state.cs.descriptors.push, push, sizeof(push));
}

void
hk_cmd_bind_compute_shader(struct hk_cmd_buffer *cmd,
                           struct hk_api_shader *shader)
{
   cmd->state.cs.shader = shader;
}

/* A compute shader compiled without custom-border emulation dispatches as
 * its emulating twin once the device has created a sampler that needs it. */
static void
hk_cmd_resolve_compute_border(struct hk_cmd_buffer *cmd)
{
   struct hk_api_shader *shader = cmd->state.cs.shader;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (shader && unlikely(shader->border_source) &&
       p_atomic_read(&hk_device_physical(dev)->border_emulation)) {
      struct hk_api_shader *twin = hk_border_twin(dev, shader);
      if (twin)
         cmd->state.cs.shader = twin;
      else
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
}

void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   assert(cs->type == HK_CS_CDM);
   assert(cs->current + AGX_CDM_BARRIER_LENGTH < cs->end &&
          "caller must ensure space");

   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      cs->current = agx_cdm_barrier(cs->current, dev->dev.chip);
      break;

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300: {
      /* A strong flush already ends the stream: every launch has one in its
       * tail, and a second barrier with no launch between them is not a
       * shape Apple's CDM emitter produces. */
      if (cs->current == cs->strong_flush_end)
         return;

      /* Every native 26A434 G18G capture holds only the flag-free 0x60000160
       * (2 occurrences, both launch tails).  The flags=5 strong flush is
       * grounded for G18G as a chained-launch tail (rel24b+), but a
       * standalone barrier with no launch between them is not a shape
       * Apple's CDM emitter produces. Every native launch already ends in
       * that record, so there is nothing to strengthen and no grounded
       * standalone strong record to append: leave the stream as is. This
       * does not claim write visibility beyond what the weak tail gives;
       * see the rel16 notes. */
      if (dev->dev.chip == AGX_CHIP_G18G)
         return;

      /* Apple's CommandEncodingNext emitter uses flags=5 for its strong
       * post-dispatch cache flush on every grounded G15--G17 identity.  Keep
       * Honeykrisp's deliberately conservative flush-after-every-launch
       * policy, but encode it in the target command-stream ISA. */
      const struct agx3_cdm_barrier_info info = {
         .chip = dev->dev.chip,
         .flags = 0x5,
      };
      uint8_t packed[AGX3_CDM_BARRIER_SIZE];
      if (!agx3_cdm_barrier_pack(&info, packed)) {
         mesa_loge("no grounded AGX3 CDM cache flush for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cs->cmd->vk,
                                     VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      /* Native AGX3 launches carry a weak ordering barrier in their tail.
       * When an API operation immediately needs a cache flush, strengthen
       * that record in place. Apple's emitter does not produce adjacent weak
       * and strong barriers, and retaining the weak record buys no ordering
       * while making the control stream larger. */
      if (cs->current == cs->weak_barrier_end) {
         memcpy((uint8_t *)cs->current - sizeof(packed), packed,
                sizeof(packed));
         cs->strong_flush_end = cs->current;
         cs->weak_barrier_end = NULL;
         cs->stats.flushes++;
         return;
      }

      const bool at_stream_start = cs->current == cs->start;
      memcpy(cs->current, packed, sizeof(packed));
      cs->current = (uint32_t *)((uint8_t *)cs->current + sizeof(packed));
      cs->strong_flush_end = cs->current;
      cs->weak_barrier_end = NULL;
      /* A barrier that opens the stream is the post-graphics strong flush.
       * It is canonical here and only here; record it so a later inline
       * concatenation can fold it into the preceding stream's trailing
       * barrier instead of leaving the two adjacent. */
      if (at_stream_start)
         cs->leading_barrier_end = cs->current;
      break;
   }

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      mesa_loge("unknown CDM command-stream generation for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cs->cmd->vk,
                                  VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   cs->stats.flushes++;
}

void
hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                            struct agx_cdm_launch_word_0_packed launch,
                            uint32_t usc, struct agx_grid grid,
                            struct agx_workgroup wg)
{
   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      break;

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300:
      /* `usc` addresses an AGX2 USC block.  AGX3 direct launches instead
       * require a dispatch-local, 64-byte-aligned Ioto program VA.  Reject
       * this legacy entry point until the caller supplies that joined object;
       * never feed an AGX2 launch to CommandEncodingNext. */
      mesa_loge("legacy USC compute launch rejected for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cs->cmd->vk,
                                  VK_ERROR_FEATURE_NOT_PRESENT);
      return;

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      mesa_loge("unknown compute command-stream generation for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cs->cmd->vk,
                                  VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000 /* TODO */);
   cs->stats.cmds++;
   cs->current =
      agx_cdm_launch(cs->current, dev->dev.chip, grid, wg, launch, usc);

   hk_cdm_cache_flush(dev, cs);
}

void
hk_dispatch_with_usc(struct hk_device *dev, struct hk_cs *cs,
                     struct agx_shader_info *info, uint32_t usc,
                     struct agx_grid grid, struct agx_workgroup local_size)
{
   struct agx_cdm_launch_word_0_packed launch;
   agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = info->texture_state_count;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(info->sampler_state_count, false);
      cfg.uniform_register_count = info->push_count;
      cfg.preshader_register_count = info->nr_preamble_gprs;
   }

   hk_dispatch_with_usc_launch(dev, cs, launch, usc, grid, local_size);
}

static bool
hk_g17p_compute_shader_supported(struct hk_shader *s,
                                 struct hk_linked_shader *linked)
{
   /* poly_nir_lower_gs preserves the API geometry stage on the main kernel,
    * even though Honeykrisp has always launched that binary through CDM. */
   return s && linked &&
          (s->b.info.stage == MESA_SHADER_COMPUTE ||
           s->info.stage == MESA_SHADER_GEOMETRY ||
           s->info.stage == MESA_SHADER_TESS_CTRL) &&
          linked->b.bo && linked->b.bo->va && linked->b.size != 0 &&
          linked->b.size <= UINT32_MAX && linked->b.nr_gprs != 0 &&
          !s->b.info.has_preamble && s->b.info.preamble_scratch_size == 0 &&
          s->b.info.scratch_size <= AGX3_G17P_MAX_SPILL_B &&
          linked->b.scratch_size <= AGX3_G17P_MAX_SPILL_B &&
          s->b.info.agx3_staging_known &&
          s->b.info.local_size <= 32768 &&
          s->b.info.texture_state_count == 0 &&
          (s->b.info.sampler_state_count == 0 ||
           ((s->info.agx3_txf_texture_valid ||
             s->info.agx3_storage_image_valid ||
             s->info.agx3_sampled_storage_valid ||
             s->info.agx3_indexed_storage_valid ||
             s->info.agx3_indexed_sampler_valid) &&
            s->b.info.sampler_state_count == 1)) &&
          !s->b.info.uses_sampler_heap &&
          (!linked->b.uses_txf || s->info.agx3_txf_texture_valid ||
           s->info.agx3_storage_image_valid ||
           s->info.agx3_sampled_storage_valid ||
           s->info.agx3_indexed_storage_valid ||
           s->info.agx3_indexed_sampler_valid) &&
          s->info.set_count <= HK_AGX3_G17P_MAX_ROOT_SETS;
}

/* Software VS adds an indexing-parameter range to the seven hardware-VS
 * ranges. Keep its eight-range collectors and exact-program cache together;
 * the compute composer independently bounds the generated load program. */

/* Uniform ABI for compute-emulated vertex work.  Geometry variants use the
 * ordinary root-at-zero compute ABI; the software vertex variant additionally
 * consumes the same VBO, draw-parameter and vertex-parameter ranges that the
 * legacy USC builder uploads.  Ioto copies these byte-identical ranges into
 * the uniform file before launching the compute-stage binary. */
static bool
hk_g17p_compute_uniform_ranges(
   struct hk_shader *s, uint64_t root_ptr, uint64_t texture_pointers,
   struct agx3_ioto_uniform_range ranges[3], size_t *range_count);

static bool
hk_g17p_internal_graphics_uniform_ranges(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, uint64_t root_ptr,
   uint64_t texture_pointers,
   struct agx3_ioto_uniform_range
      ranges[HK_G17P_COMPUTE_MAX_RANGES],
   size_t *range_count)
{
   /* Uniform DMA is only enabled for hardware graphics stages;
    * this internal path cannot publish its span, so fail closed. */
   if (s->b.info.agx3_uniform_dma_count)
      return false;

   if (s->info.stage != MESA_SHADER_VERTEX)
      return hk_g17p_compute_uniform_ranges(s, root_ptr, texture_pointers,
                                             ranges, range_count);

   if (!!texture_pointers != s->info.agx3_indexed_sampler_valid)
      return false;
   const unsigned uniform_base = s->info.agx3_indexed_sampler_valid
      ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS : 0;

   const unsigned nr_vbos = DIV_ROUND_UP(
      BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);
   size_t count = 0;
   if (texture_pointers) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = 0,
         .size_halfs = uniform_base,
         .address = texture_pointers,
      };
   }
   if (nr_vbos) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_VBO_BASE(0),
         .size_halfs = 4 * nr_vbos,
         .address = root_ptr + hk_root_descriptor_offset(draw.attrib_base),
      };
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_VBO_CLAMP(nr_vbos, 0),
         .size_halfs = 2 * nr_vbos,
         .address = root_ptr + hk_root_descriptor_offset(draw.attrib_clamps),
      };
   }
   if (cmd->state.gfx.draw_params) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_FIRST_VERTEX(nr_vbos),
         .size_halfs = 4,
         .address = cmd->state.gfx.draw_params,
      };
   }
   if (cmd->state.gfx.draw_id_ptr) {
      /* A uniform range is loaded in 32-bit dwords and an odd size_halfs is
       * rejected outright, so publish the containing dword. See the same
       * range in hk_cmd_buffer.c. */
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_DRAW_ID(nr_vbos),
         .size_halfs = 2,
         .address = cmd->state.gfx.draw_id_ptr,
      };
   }
   if (linked->sw_indexing) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_VERTEX_PARAMS(nr_vbos),
         .size_halfs = 4,
         .address = root_ptr + hk_root_descriptor_offset(draw.vertex_params),
      };
   }

   const unsigned root_uniform =
      uniform_base + AGX_ABI_VUNI_COUNT_VK(nr_vbos);
   if (s->info.agx3_uses_root || s->info.set_count) {
      if (count >= HK_G17P_COMPUTE_MAX_RANGES ||
          !hk_agx3_g17p_root_range(root_uniform, s->info.set_count, root_ptr,
                                   &ranges[count]))
         return false;
      count++;
   }

   if (s->b.info.rodata.size_16) {
      const struct agx_rodata *rodata = &s->b.info.rodata;
      if (count >= HK_G17P_COMPUTE_MAX_RANGES || !s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(
             rodata->base_uniform, rodata->size_16, hk_shader_code_va(s),
             rodata->offset, s->b.info.binary_size, &ranges[count]))
         return false;
      count++;
   }

   *range_count = count;
   return true;
}

static bool
hk_g17p_compute_uniform_ranges(
   struct hk_shader *s, uint64_t root_ptr, uint64_t texture_pointers,
   struct agx3_ioto_uniform_range ranges[3], size_t *range_count)
{
   if (!s || !ranges || !range_count ||
       (!!texture_pointers != (s->info.agx3_txf_texture_valid ||
                               s->info.agx3_storage_image_valid ||
                               s->info.agx3_sampled_storage_valid ||
                               s->info.agx3_indexed_storage_valid ||
                               s->info.agx3_indexed_sampler_valid)))
      return false;

   /* A shader that reads neither the root descriptor nor any descriptor set
    * needs no preamble loads at all: agx3_uses_root records whether the
    * compiler emitted load_root_agx, and the program generator composes a
    * no-resource program when range_count == 0. */
   /* Uniform DMA is never enabled for compute (see hk_shader.c). */
   if (s->b.info.agx3_uniform_dma_count)
      return false;

   const struct agx_rodata *rodata_probe = &s->b.info.rodata;
   if (!texture_pointers && !s->info.agx3_uses_root && s->info.set_count == 0 &&
       rodata_probe->size_16 == 0) {
      *range_count = 0;
      return true;
   }

   const unsigned root_uniform = (s->info.agx3_storage_image_valid ||
                                  s->info.agx3_sampled_storage_valid ||
                                  s->info.agx3_indexed_storage_valid)
                                    ? AGX_G17P_STORAGE_ROOT_HALFS
                                 : texture_pointers
                                    ? AGX_G17P_TXF_ROOT_HALFS
                                    : 0;
   if (!hk_agx3_g17p_root_range(root_uniform, s->info.set_count, root_ptr, &ranges[0]))
      return false;

   size_t count = 1;
   if (texture_pointers) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = 0, .size_halfs = root_uniform,
         .address = texture_pointers,
      };
   }
   const struct agx_rodata *rodata = &s->b.info.rodata;
   if (rodata->size_16 != 0) {
      if (!s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(
             rodata->base_uniform, rodata->size_16, hk_shader_code_va(s),
             rodata->offset, s->b.info.binary_size, &ranges[count]))
         return false;
      count++;
   }

   *range_count = count;
   return true;
}

/* The launch description of a linked compute-stage program. */
static bool
hk_g17p_linked_program_desc(struct hk_shader *s,
                            struct hk_linked_shader *linked,
                            enum agx_ioto_g17p_compute_ldshdr_f1 kind,
                            const struct agx3_ioto_uniform_range *ranges,
                            size_t range_count,
                            struct agx3_g17p_compute_program_desc *desc)
{
   struct agx3_cdm_direct_template_sources launch_sources;
   if (!agx3_cdm_direct_template_sources_compute(
          s->b.info.uses_resource_info_query, s->b.info.uses_ray_traversal,
          s->b.info.ray_traversal_depth_nonzero, &launch_sources))
      return false;

   *desc = (struct agx3_g17p_compute_program_desc){
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size,
      .scratch_size =
         MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size),
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = s->b.info.agx3_staging_known,
      .compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B =
         s->b.info.local_size ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u))
                              : 0,
      .launch_sources = launch_sources,
      .ldshdr_f1 = kind,
   };
   return true;
}

/* Emit the loader of a launch of desc's program into the command buffer.
 * head is the loader list of the program: its linked shader's, or the
 * device's for a precompiled kernel. */
static bool
hk_g17p_build_compute_program_raw(
   struct hk_cmd_buffer *cmd, void **head,
   const struct agx3_g17p_compute_program_desc *desc,
   uint64_t *program_va_out, struct hk_g17p_compute_program_ref *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_g17p_loader *l = hk_g17p_loader_get(dev, head, desc);
   if (!l) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   return hk_g17p_loader_emit(cmd, l, desc->uniform_ranges, program_va_out,
                              out);
}

static bool
hk_g17p_build_compute_program(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                              struct hk_linked_shader *linked,
                              uint64_t root_ptr, uint64_t texture_pointers,
                              bool internal_graphics,
                              enum agx_ioto_g17p_compute_ldshdr_f1 kind,
                              const char *trace,
                              struct agx3_ioto_uniform_range
                                 ranges[HK_G17P_COMPUTE_MAX_RANGES],
                              size_t *range_count_out,
                              uint64_t *program_va_out,
                              struct hk_g17p_compute_program_ref *out)
{
   size_t range_count;
   const bool ranges_ok = internal_graphics
      ? hk_g17p_internal_graphics_uniform_ranges(
           cmd, s, linked, root_ptr, texture_pointers, ranges, &range_count)
      : hk_g17p_compute_uniform_ranges(s, root_ptr, texture_pointers, ranges,
                                        &range_count);
   if (!ranges_ok) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   struct agx3_g17p_compute_program_desc desc;
   if (!hk_g17p_linked_program_desc(s, linked, kind, ranges, range_count,
                                    &desc)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   /* The recorded Ioto program dereferences these executable/constant BOs
    * after vkQueueSubmit returns. Their originating pipeline need not remain
    * alive after command recording, so the command buffer owns references. */
   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16 != 0)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   const bool ok = hk_g17p_build_compute_program_raw(
      cmd, &linked->g17p_compute_templates, &desc, program_va_out, out);
   if (ok)
      *range_count_out = range_count;
   return ok;
}

static void
hk_g17p_prewarm_linked_compute_program_kind(
   struct hk_device *dev, struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, bool internal_graphics,
   enum agx_ioto_g17p_compute_ldshdr_f1 kind)
{
   if (dev->dev.chip != AGX_CHIP_G17P ||
       !hk_g17p_compute_shader_supported(s, linked))
      return;

   /* Use ordinary full-width, aligned addresses so the cached template has
    * the same LDIMM encoding shape as command-buffer uploads. Only the range
    * layout is retained; every real address is relocated at lookup. */
   const uint64_t dummy_root = UINT64_C(0x5a89abcde0);
   const bool uses_texture_pointers =
      s->info.agx3_txf_texture_valid ||
      s->info.agx3_storage_image_valid ||
      s->info.agx3_sampled_storage_valid ||
      s->info.agx3_indexed_storage_valid ||
      s->info.agx3_indexed_sampler_valid;
   const uint64_t dummy_texture_pointers =
      uses_texture_pointers ? dummy_root + 0x2000 : 0;

   struct agx3_ioto_uniform_range
      ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t range_count;
   const bool vertex_graphics =
      internal_graphics && s->info.stage == MESA_SHADER_VERTEX;
   if (vertex_graphics && !cmd)
      return;

   const bool ranges_ok = vertex_graphics
      ? hk_g17p_internal_graphics_uniform_ranges(
           cmd, s, linked, dummy_root, dummy_texture_pointers, ranges,
           &range_count)
      : hk_g17p_compute_uniform_ranges(s, dummy_root,
                                        dummy_texture_pointers, ranges,
                                        &range_count);
   struct agx3_g17p_compute_program_desc desc;
   if (!ranges_ok ||
       !hk_g17p_linked_program_desc(s, linked, kind, ranges, range_count,
                                    &desc))
      return;

   hk_g17p_loader_get(dev, &linked->g17p_compute_templates, &desc);
}

void
hk_g17p_prewarm_linked_compute_shader(struct hk_device *dev,
                                       struct hk_shader *s,
                                       struct hk_linked_shader *linked)
{
   if (!s || s->info.stage == MESA_SHADER_VERTEX)
      return;

   const enum agx_ioto_g17p_compute_ldshdr_f1 kinds[] = {
      AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
      AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1,
      AGX3_G17P_GRID_HELPER_LDSHDR_F1,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(kinds); ++i)
      hk_g17p_prewarm_linked_compute_program_kind(
         dev, NULL, s, linked, s->info.stage != MESA_SHADER_COMPUTE, kinds[i]);
}

/*
 * The helper that publishes an indirect grid's launch geometry. An
 * indirect-global grid holds threadgroup counts, which the grid helper
 * multiplies by the local size; an indirect-local grid already holds the
 * geometry, written by an earlier kernel, which the copy helper publishes.
 */
static struct hk_shader *
hk_g17p_indirect_helper(struct hk_device *dev, struct agx_grid grid,
                        uint64_t sparse_map_addr)
{
   struct hk_api_shader *helper =
      grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL
         ? (sparse_map_addr ? dev->g17p_grid_helper_sparse
                            : dev->g17p_grid_helper)
      : grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL
         ? dev->g17p_geometry_copy_helper
         : NULL;

   return helper ? hk_only_variant(helper) : NULL;
}

static bool
hk_g17p_indirect_launch_supported(struct hk_device *dev, struct agx_grid grid,
                                  struct agx_workgroup local_size,
                                  uint64_t sparse_map_addr)
{
   /* Without a helper program there is nothing to publish the geometry, so
    * refuse rather than record a launch whose dimensions never arrive. */
   struct hk_shader *helper =
      hk_g17p_indirect_helper(dev, grid, sparse_map_addr);
   if (grid.ptr == 0 || (grid.ptr & 3) != 0 ||
       !hk_g17p_compute_shader_supported(helper,
                                         helper ? helper->only_linked : NULL))
      return false;

   /* The local size must be launchable at all: a zero component would make
    * the helper publish a zero global size, which is indistinguishable from a
    * geometry block it never wrote.  The product itself is the application's
    * responsibility -- the helper multiplies in wrapping 32-bit, exactly as
    * the AGX2 hardware indirect mode does, and Vulkan already bounds
    * groupCount by maxComputeWorkGroupCount.  An indirect-local grid brings
    * its own local size. */
   return grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL ||
          (local_size.x != 0 && local_size.y != 0 && local_size.z != 0);
}

/*
 * Append an indirect launch of a built main program: the helper publishes
 * the grid's launch geometry, and the main record consumes it.
 */
static __attribute__((hot)) bool
hk_g17p_append_indirect_launch(
   struct hk_cmd_buffer *cmd, struct agx_grid grid,
   struct agx_workgroup local_size, uint64_t sparse_map_addr,
   const struct hk_g17p_compute_program_ref *program,
   struct agx3_compute_dispatch_sink *sink)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_shader *helper_s =
      hk_g17p_indirect_helper(dev, grid, sparse_map_addr);

   /* The six-u32 block the helper publishes and the main record consumes.
    * It lives in the command buffer's own pool, so it is allocated per
    * dispatch and cannot be shared between two launches in flight. */
   const struct agx_ptr geometry =
      hk_pool_alloc(cmd, AGX3_G17P_INDIRECT_GEOMETRY_SIZE,
                    AGX3_G17P_INDIRECT_GEOMETRY_ALIGNMENT);
   if (!geometry.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   /* Zero it: an unwritten block must not read back as a launchable
    * geometry if the helper never ran. */
   memset(geometry.cpu, 0, AGX3_G17P_INDIRECT_GEOMETRY_SIZE);

   /* The helper gets its own root.  It shares the caller's descriptor
    * state -- it touches none of it -- but it needs the grid address, the
    * geometry address and the local size, and the caller's root must keep
    * describing the caller's dispatch. */
   struct hk_root_descriptor_table helper_root =
      cmd->state.cs.descriptors.root;
   helper_root.cs.group_count_addr = grid.ptr;
   helper_root.cs.grid_helper_geometry_addr = geometry.gpu;
   /* Authoritative here rather than whatever the copied root carries: an
    * internal or precompiled launch must never inherit an application
    * dispatch's residency bitmap. */
   helper_root.cs.grid_helper_sparse_map_addr = sparse_map_addr;
   helper_root.cs.grid_helper_local_size[0] = local_size.x;
   helper_root.cs.grid_helper_local_size[1] = local_size.y;
   helper_root.cs.grid_helper_local_size[2] = local_size.z;

   const struct agx_ptr helper_root_ptr =
      hk_pool_alloc(cmd, sizeof(helper_root), 8);
   if (!helper_root_ptr.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   helper_root.root_desc_addr = helper_root_ptr.gpu;
   memcpy(helper_root_ptr.cpu, &helper_root, sizeof(helper_root));

   struct agx3_ioto_uniform_range
      helper_ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t helper_range_count;
   uint64_t helper_program_va;
   struct hk_g17p_compute_program_ref helper_program;
   if (!hk_g17p_build_compute_program(
          cmd, helper_s, helper_s->only_linked, helper_root_ptr.gpu, 0, false,
          AGX3_G17P_GRID_HELPER_LDSHDR_F1, "grid-helper", helper_ranges,
          &helper_range_count, &helper_program_va, &helper_program))
      return false;

   const struct agx3_g17p_native_indirect_dispatch dispatch = {
      .helper_program = &helper_program.launch,
      .geometry_va = geometry.gpu,
   };
   const size_t start = sink->length;
   if (!hk_agx3_g17p_native_indirect_compute_dispatch_append(
          &program->launch, &dispatch, sink)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   return true;
}

static bool
hk_g17p_get_precomp_program(struct hk_cmd_buffer *cmd,
                             struct agx_precompiled_shader *prog,
                             enum libagx_program idx, const void *data,
                             size_t data_size, bool indirect,
                             struct hk_g17p_compute_program_ref *program)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   size_t uniform_data_size;
   if (!hk_g17p_precompiled_uniform_data_size(prog, data_size,
                                               &uniform_data_size)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   const size_t printf_offset_B = prog->info.printf_uniform
      ? (size_t)(prog->info.printf_uniform - AGX_ABI_AGX3_PRECOMP_ARG_HALFS) * 2
      : 0;
   uint32_t uploaded_size;
   uint16_t uniform_size_halfs;
   if (!hk_agx3_g17p_precompiled_data_layout(
          uniform_data_size, &uploaded_size, &uniform_size_halfs)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   /* G17P Ioto resource loads operate on whole dwords. Packed argument
    * structs may end in a 16-bit member, so zero the unused padding half. */
   struct agx_ptr uploaded = hk_pool_alloc(cmd, uploaded_size, 4);
   if (!uploaded.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   memcpy(uploaded.cpu, data, data_size);
   memset((uint8_t *)uploaded.cpu + data_size, 0, uploaded_size - data_size);
   if (prog->info.printf_uniform) {
      memcpy((uint8_t *)uploaded.cpu + printf_offset_B,
             &dev->dev.printf_buffer_address, sizeof(uint64_t));
   }

   struct agx3_ioto_uniform_range ranges[2] = {{
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = uniform_size_halfs,
      .address = uploaded.gpu,
   }};
   unsigned range_count = 1;
   if (prog->info.rodata.size_16) {
      ranges[range_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = prog->info.rodata.base_uniform,
         .size_halfs = prog->info.rodata.size_16,
         .address = prog->ptr + prog->rodata_offset,
      };
   }

   struct agx3_cdm_direct_template_sources launch_sources;
   if (!agx3_cdm_direct_template_sources_compute(false, false, false,
                                                  &launch_sources)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   const struct agx3_g17p_compute_program_desc desc = {
      .shader_va = prog->ptr + prog->entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = prog->info.main_size,
      .scratch_size = prog->info.agx3_tps_size,
      .nr_gprs = prog->info.nr_gprs,
      .compiler_d_valid = true,
      .compiler_d = (uint32_t)prog->info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B =
         prog->info.local_size
            ? MAX2(256u, ALIGN_POT(prog->info.local_size, 64u))
            : 0,
      .launch_sources = launch_sources,
      .ldshdr_f1 = indirect ? AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1
                            : AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
   };

   uint64_t program_va;
   if (!hk_g17p_build_compute_program_raw(
          cmd, &dev->g17p_compute_program_cache.templates[idx], &desc,
          &program_va, program))
      return false;

   return true;
}

__attribute__((hot)) void
hk_dispatch_precomp_g17p(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                         enum agx_barrier barrier, enum libagx_program idx,
                         const void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if ((unsigned)idx >= LIBAGX_NUM_PROGRAMS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   struct agx_precompiled_shader *prog =
      agx_get_precompiled(&dev->bg_eot, idx);
   if (!prog) {
      mesa_loge("no G17P precompiled program %u", (unsigned)idx);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (dev->dev.chip != AGX_CHIP_G17P || !prog->bo ||
       !prog->info.main_size || !prog->info.nr_gprs ||
       prog->info.nr_preamble_gprs ||
       (prog->info.rodata.size_16 && !prog->rodata_offset) ||
       (prog->info.printf_uniform &&
        prog->info.printf_uniform < AGX_ABI_AGX3_PRECOMP_ARG_HALFS) ||
       !prog->info.agx3_staging_known ||
       !data || !data_size ||
       prog->entry_offset > UINT64_MAX - prog->ptr ||
       prog->b.workgroup.x == 0 || prog->b.workgroup.y == 0 ||
       prog->b.workgroup.z == 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const bool indirect = agx_is_indirect(grid);
   const struct agx_workgroup local_size = {
      .x = prog->b.workgroup.x,
      .y = prog->b.workgroup.y,
      .z = prog->b.workgroup.z,
   };
   if (indirect &&
       !hk_g17p_indirect_launch_supported(dev, grid, local_size, 0)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (!indirect &&
       (grid.count[0] == 0 || grid.count[1] == 0 || grid.count[2] == 0))
      return;

   struct hk_cs **target = (barrier & AGX_POSTGFX)  ? &cmd->current_cs.post_gfx
                           : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                                    : &cmd->current_cs.cs;
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(cmd, target, true);
   if (!cs)
      return;

   struct hk_g17p_compute_program_ref program;
   if (!hk_g17p_get_precomp_program(cmd, prog, idx, data, data_size,
                                    indirect, &program))
      return;

   if (indirect) {
      hk_ensure_cs_has_space(cmd, cs, 0x2000);
      struct agx3_compute_dispatch_sink sink = {
         .data = (uint8_t *)cs->current,
         .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
      };
      if (!hk_g17p_append_indirect_launch(cmd, grid, local_size, 0, &program,
                                          &sink))
         return;

      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      /* The indirect pair ends in the deferred launch's own weak ordering
       * barrier (agx3_g17p_native_indirect_compute_dispatch_append passes
       * flags 0).  Record it exactly as the direct path does, so a following
       * hk_cdm_cache_flush() strengthens that record in place instead of
       * appending a second barrier after it: two adjacent barriers with no
       * launch between them is a shape Apple's CDM emitter never produces and
       * the G17P stream oracle rejects. */
      cs->weak_barrier_end = cs->current;
      cs->stats.cmds++;
      return;
   }

   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {prog->b.workgroup.x, prog->b.workgroup.y,
                     prog->b.workgroup.z},
      .dimensions = grid.count[2] != 1 || prog->b.workgroup.z != 1
                       ? 3
                    : grid.count[1] != 1 || prog->b.workgroup.y != 1 ? 2 : 1,
   };

   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   /* Internal helpers communicate through memory with their consumer. Match
    * the AGX2 flush-after-launch contract when the caller requests the common
    * all-memory barrier; HAL200 encodes Apple's witnessed strong value 5 in
    * the four-byte tail of this dispatch. */
   const uint8_t barrier_flags = (barrier & AGX_BARRIER_ALL) ? 0x5 : 0;
   if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
          &program.launch, &direct, barrier_flags, &sink)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   if (barrier_flags == 0x5) {
      cs->strong_flush_end = cs->current;
      cs->weak_barrier_end = NULL;
   } else {
      cs->weak_barrier_end = cs->current;
   }
   cs->stats.cmds++;
}

__attribute__((hot)) void
hk_dispatch_g17p_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (s && !linked && s->info.stage == MESA_SHADER_VERTEX)
      linked = cmd->state.gfx.linked[MESA_SHADER_VERTEX];
   static_assert(HK_MAX_SETS == HK_AGX3_G17P_MAX_ROOT_SETS,
                 "G17P root range must cover every Honeykrisp set");

   if (dev->dev.chip != AGX_CHIP_G17P || cs->type != HK_CS_CDM ||
       !hk_g17p_compute_shader_supported(s, linked)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const bool internal_graphics = s->info.stage != MESA_SHADER_COMPUTE;

   /* Only an application compute dispatch can name a sparse argument buffer;
    * an internal graphics kernel's indirect grid is a driver record. */
   const uint64_t sparse_map_addr =
      internal_graphics
         ? 0
         : cmd->state.cs.descriptors.root.cs.grid_helper_sparse_map_addr;

   const bool indirect = agx_is_indirect(grid);
   if (indirect) {
      if (!hk_g17p_indirect_launch_supported(dev, grid, local_size,
                                             sparse_map_addr)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   } else if (grid.count[0] == 0 || grid.count[1] == 0 ||
              grid.count[2] == 0) {
      return;
   }

   if (!internal_graphics && s->data_size != 0) {
      const uint64_t constant_data = hk_pool_upload(
         cmd, s->data_ptr, s->data_size, HK_MIN_UBO_ALIGNMENT);
      if (!constant_data) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }

      cmd->state.cs.descriptors.root.cs.constant_data_addr = constant_data;
   } else if (!internal_graphics) {
      cmd->state.cs.descriptors.root.cs.constant_data_addr = 0;
   }

   const uint64_t root_ptr = internal_graphics
      ? cmd->state.gfx.root
      : hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   if (!root_ptr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   uint64_t texture_pointers = 0;
   /* Poly geometry kernels use graphics descriptor roots but execute through
    * CDM. Their indexed samples consume the same device-global texture and
    * sampler heap pair as compute. Other internal-graphics resource profiles
    * still need their own root contracts. */
   if (internal_graphics &&
       (s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
        s->info.agx3_sampled_storage_valid ||
        s->info.agx3_indexed_storage_valid)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
       s->info.agx3_sampled_storage_valid ||
       s->info.agx3_indexed_storage_valid ||
       s->info.agx3_indexed_sampler_valid) {
      const struct hk_descriptor_state *descriptors = internal_graphics
         ? &cmd->state.gfx.descriptors
         : &cmd->state.cs.descriptors;

      if (s->info.agx3_indexed_sampler_valid) {
         if (!dev->sampled_images.base_va ||
             !dev->samplers.table.bo || !dev->samplers.table.bo->va) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         uint64_t pointers[4] = {
            dev->sampled_images.base_va,
            dev->samplers.table.bo->va->addr,
         };
         unsigned pointer_count = 2;
         if (s->info.agx3_indexed_storage_valid) {
            const struct agx_g17p_indexed_storage_binding *binding =
               &s->info.agx3_indexed_storage;
            if (binding->pbe_set >= HK_MAX_SETS) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
            const uint64_t set_address =
               descriptors->root.sets[binding->pbe_set];
            const uint32_t set_size =
               descriptors->set_sizes[binding->pbe_set];
            if (!set_address || binding->pbe_offset_B > set_size ||
                set_size - binding->pbe_offset_B < 32) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
            const uint64_t write_control = hk_pool_upload(
               cmd, hk_g17p_native_write_control,
               sizeof(hk_g17p_native_write_control), 32);
            if (!write_control) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
               return;
            }
            const struct hk_agx3_g17p_indexed_storage_heap heap = {
               .texture_heap_va = pointers[0],
               .sampler_heap_va = pointers[1],
               .pbe_descriptor_set_va = set_address,
               .write_control_va = write_control,
               .pbe_offset_B = binding->pbe_offset_B,
            };
            if (!hk_agx3_g17p_indexed_storage_pointers(&heap, pointers)) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
            pointer_count = 4;
         }
         texture_pointers = hk_pool_upload(
            cmd, pointers, pointer_count * sizeof(pointers[0]), 8);
         if (!texture_pointers) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
      } else if (s->info.agx3_sampled_storage_valid) {
         const struct agx_g17p_sampled_storage_binding *binding =
            &s->info.agx3_sampled_storage;
         if (binding->texture_set >= HK_MAX_SETS ||
             binding->pbe_set >= HK_MAX_SETS) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         const uint64_t texture_set_address =
            descriptors->root.sets[binding->texture_set];
         const uint64_t pbe_set_address =
            descriptors->root.sets[binding->pbe_set];
         const uint32_t texture_set_size =
            descriptors->set_sizes[binding->texture_set];
         const uint32_t pbe_set_size =
            descriptors->set_sizes[binding->pbe_set];
         struct hk_descriptor_set *texture_set =
            descriptors->sets[binding->texture_set];
         if (!texture_set_address || !pbe_set_address || !texture_set ||
             !texture_set->mapped_ptr ||
             binding->texture_offset_B > texture_set_size ||
             texture_set_size - binding->texture_offset_B < 32 ||
             binding->sampler_index_offset_B > texture_set->size ||
             texture_set->size - binding->sampler_index_offset_B <
                sizeof(uint16_t) ||
             binding->pbe_offset_B > pbe_set_size ||
             pbe_set_size - binding->pbe_offset_B < 32 ||
             !dev->samplers.table.bo || !dev->samplers.table.bo->va) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }

         uint16_t sampler_index;
         memcpy(&sampler_index,
                (const uint8_t *)texture_set->mapped_ptr +
                   binding->sampler_index_offset_B,
                sizeof(sampler_index));
         sampler_index = hk_sampler_heap_index(dev->dev.chip == AGX_CHIP_G17P,
                                                sampler_index);
         const uint64_t write_control = hk_pool_upload(
            cmd, hk_g17p_native_write_control,
            sizeof(hk_g17p_native_write_control), 32);
         if (!write_control) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         const struct hk_agx3_g17p_sampled_storage_heap heap = {
            .sampled = {
               .descriptor_set_va = texture_set_address,
               .sampler_heap_va = dev->samplers.table.bo->va->addr,
               .texture_offset_B = binding->texture_offset_B,
               .sampler_index = sampler_index,
               .sampler_count = dev->samplers.table.alloc,
               .sampler_element_size_B =
                  agx_chip_sampler_heap_element_size(dev->dev.chip),
            },
            .pbe_descriptor_set_va = pbe_set_address,
            .write_control_va = write_control,
            .pbe_offset_B = binding->pbe_offset_B,
         };
         uint64_t pointers[4] = {0};
         if (!hk_agx3_g17p_sampled_storage_pointers(&heap, pointers)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         /* See hk_g17p_texture_state_pointer(). */
         pointers[0] = hk_g17p_texture_state_pointer(
            cmd, pointers[0],
            (const uint8_t *)texture_set->mapped_ptr +
               binding->texture_offset_B,
            texture_set->size > binding->texture_offset_B
               ? texture_set->size - binding->texture_offset_B
               : 0);
         if (!pointers[0]) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }

         texture_pointers = hk_pool_upload(cmd, pointers, sizeof(pointers), 8);
         if (!texture_pointers) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
      } else {
      const uint64_t set_address = descriptors->root.sets[0];
      const uint32_t set_size = descriptors->set_sizes[0];
      const uint32_t offset = s->info.agx3_storage_image_valid
         ? s->info.agx3_storage_image.texture_offset_B
         : s->info.agx3_txf_texture.texture_offset_B;
      if (!set_address || offset > set_size ||
          set_size - offset <
             (s->info.agx3_storage_image_valid ? 64 : 32) ||
          !dev->rodata.bo ||
          !dev->rodata.bo->va) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      uint64_t pointers[4] = {0};
      if (s->info.agx3_combined_sampler_valid) {
         struct hk_descriptor_set *set = descriptors->sets[0];
         const struct agx_g17p_combined_sampler_binding *binding =
            &s->info.agx3_combined_sampler;
         if (!set || !set->mapped_ptr ||
             binding->sampler_index_offset_B > set->size ||
             set->size - binding->sampler_index_offset_B < sizeof(uint16_t)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }

         uint16_t sampler_index;
         memcpy(&sampler_index,
                (const uint8_t *)set->mapped_ptr +
                   binding->sampler_index_offset_B,
                sizeof(sampler_index));
         sampler_index = hk_sampler_heap_index(dev->dev.chip == AGX_CHIP_G17P,
                                                sampler_index);
         if (!dev->samplers.table.bo || !dev->samplers.table.bo->va) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         const struct hk_agx3_g17p_combined_sampler_heap heap = {
            .descriptor_set_va = set_address,
            .sampler_heap_va = dev->samplers.table.bo->va->addr,
            .texture_offset_B = binding->texture_offset_B,
            .sampler_index = sampler_index,
            .sampler_count = dev->samplers.table.alloc,
            .sampler_element_size_B =
               agx_chip_sampler_heap_element_size(dev->dev.chip),
         };
         if (!hk_agx3_g17p_combined_sampler_pointers(&heap, pointers)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         /* See hk_g17p_texture_state_pointer(). */
         pointers[0] = hk_g17p_texture_state_pointer(
            cmd, pointers[0],
            (const uint8_t *)set->mapped_ptr + binding->texture_offset_B,
            set->size > binding->texture_offset_B
               ? set->size - binding->texture_offset_B
               : 0);
         if (!pointers[0]) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
      } else if (s->info.agx3_storage_image_valid) {
         /* Exact access controls from native G17P Tier-2 argument buffers.
          * A write-only resource is a PBE pointer followed by write-control;
          * read_write instead starts with texture/PBE and points at the
          * paired read/write controls in its third slot. */
         static const uint8_t native_read_write_control[32] = {
            0x68, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x03, 0x1b,
            0x08, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
         };
         const bool write_only = s->info.agx3_storage_image.write_only;
         const uint64_t access_control =
            hk_pool_upload(cmd, write_only ? hk_g17p_native_write_control
                                           : native_read_write_control,
                           sizeof(native_read_write_control), 32);
         if (!access_control) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }

         if (write_only) {
            pointers[0] =
               set_address + s->info.agx3_storage_image.pbe_offset_B;
            pointers[1] = access_control;
         } else {
            pointers[0] = set_address +
                          s->info.agx3_storage_image.texture_offset_B;
            pointers[1] =
               set_address + s->info.agx3_storage_image.pbe_offset_B;
            pointers[2] = access_control;
            /* The native read_write ISEL clamps each unsigned coordinate
             * against uniform half12. The consumed vector word is 0xffff. */
            pointers[3] = UINT64_C(0xffff);
         }
      } else {
         /* Native G17P compute read() uses table pointers in uniform
          * halves0..7, with ordinary buffer arguments beginning at half8. */
         pointers[0] = set_address + offset;
         pointers[1] = dev->rodata.bo->va->addr;

         /* Unlike the indexed ABI, direct txf publishes the descriptor-set
          * texture word itself.  G17P ignores the low five pointer bits, so
          * snapshot an unaligned record just as the combined-sampler paths do.
          * The shader selector admits such a snapshot only when sampled-image
          * update-after-bind is disabled; an aligned live set pointer is safe
          * with either feature state. */
         if (pointers[0] & (HK_G17P_TEXTURE_STATE_ALIGN - 1)) {
            struct hk_descriptor_set *set = descriptors->sets[0];
            const void *set_map = set ? set->mapped_ptr : NULL;
            uint32_t mapped_size = set ? set->size : 0;
            if (!set && descriptors->push[0]) {
               set_map = descriptors->push[0]->data;
               mapped_size = sizeof(descriptors->push[0]->data);
            }

            if (dev->vk.enabled_features
                   .descriptorBindingSampledImageUpdateAfterBind ||
                !set_map || offset > mapped_size) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }

            pointers[0] = hk_g17p_texture_state_pointer(
               cmd, pointers[0], (const uint8_t *)set_map + offset,
               mapped_size - offset);
            if (!pointers[0]) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
               return;
            }
         }
      }
      const size_t pointer_count =
         s->info.agx3_storage_image_valid ? 4 : 2;
      texture_pointers =
         hk_pool_upload(cmd, pointers, pointer_count * sizeof(pointers[0]), 8);
      if (!texture_pointers) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      }
   }

   struct agx3_ioto_uniform_range
      ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t range_count;
   uint64_t program_va;
   struct hk_g17p_compute_program_ref program;
   if (!hk_g17p_build_compute_program(
          cmd, s, linked, root_ptr, texture_pointers, internal_graphics,
          indirect ? AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1
                   : AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
          "main", ranges, &range_count, &program_va, &program))
      return;

   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };

   if (indirect) {
      if (!hk_g17p_append_indirect_launch(cmd, grid, local_size,
                                          sparse_map_addr, &program, &sink))
         return;

      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      /* The indirect pair ends in the deferred launch's own weak ordering
       * barrier (agx3_g17p_native_indirect_compute_dispatch_append passes
       * flags 0).  Record it exactly as the direct path does, so a following
       * hk_cdm_cache_flush() strengthens that record in place instead of
       * appending a second barrier after it: two adjacent barriers with no
       * launch between them is a shape Apple's CDM emitter never produces and
       * the G17P stream oracle rejects. */
      cs->weak_barrier_end = cs->current;
      cs->stats.cmds++;
      return;
   }

   const uint8_t dimensions =
      grid.count[2] != 1 || local_size.z != 1
         ? 3
         : grid.count[1] != 1 || local_size.y != 1 ? 2 : 1;
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {local_size.x, local_size.y, local_size.z},
      .dimensions = dimensions,
   };

   /* Every launch already ends in a barrier record; the only open question is
    * its flags. This path passes 0, a barrier that orders the launches but
    * does not make the producer's writes visible to the consumer. Every other
    * compute path in the driver flushes: hk_dispatch_with_usc_launch() calls
    * hk_cdm_cache_flush() after each AGX2 launch, and hk_dispatch_precomp_g17p()
    * passes Apple's witnessed strong value 5 for AGX_BARRIER_ALL. So the
    * "flush after every launch" policy hk_cdm_cache_flush() documents is not
    * actually held on the one path every API dispatch and every vk_meta copy,
    * fill and buffer update on G17P goes through.
    *
    * A missing write->read dependency here is invisible until two dispatches
    * in one CDM stream are producer and consumer, which is exactly the shape
    * of the G17P meta copy paths: the compressed copies emit one dispatch per
    * block with nothing in between, and merge_control_streams() concatenates
    * adjacent CDM streams at hk_EndCommandBuffer, so independent copies share
    * a stream too.
    *
    * Whether this weak shape explains the Hyprland GMMU read fault that
    * ZINK_DEBUG=sync cures is unproven.
    */
   const uint8_t barrier_flags = 0;
   if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
          &program.launch, &direct, barrier_flags, &sink)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   if (barrier_flags == 0x5) {
      cs->strong_flush_end = cs->current;
      cs->weak_barrier_end = NULL;
   } else {
      cs->weak_barrier_end = cs->current;
   }
   cs->stats.cmds++;
}


void
hk_dispatch_g17g_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   const bool g18 = dev->dev.chip == AGX_CHIP_G18G;
   /* A G18 indirect grid holds workgroup counts the GPU writes. The groups
    * record reads that address itself and carries the local size, so no CPU
    * read of the counts is possible or needed. */
   const bool g18_groups =
      g18 && grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL && grid.ptr;
   if ((!g18 && dev->dev.chip != AGX_CHIP_G17G) || cs->type != HK_CS_CDM ||
       !hk_g17p_compute_shader_supported(s, linked) ||
       s->info.stage != MESA_SHADER_COMPUTE ||
       (!g18_groups && agx_is_indirect(grid)) ||
      (!g18 && s->b.info.local_size) || s->b.info.uses_ray_traversal ||
       (g18 && (s->b.info.scratch_size || linked->b.scratch_size ||
                s->b.info.agx3_spectpr_scratch_size ||
                s->b.info.nr_preamble_gprs)) ||
       s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
       s->info.agx3_sampled_storage_valid || s->info.agx3_indexed_storage_valid ||
       !local_size.x || !local_size.y || !local_size.z ||
       (uint64_t)local_size.x * local_size.y * local_size.z > 1024) {
      mesa_loge("AGX3 native compute: unsupported shader or indirect/shared-memory launch");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!g18_groups &&
       (!grid.count[0] || !grid.count[1] || !grid.count[2]))
      return;

   struct hk_descriptor_state *descriptors = &cmd->state.cs.descriptors;
   descriptors->root.cs.constant_data_addr = s->data_size
      ? hk_pool_upload(cmd, s->data_ptr, s->data_size, HK_MIN_UBO_ALIGNMENT) : 0;
   if (s->data_size && !descriptors->root.cs.constant_data_addr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   const uint64_t root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   uint64_t texture_pointers = 0;
   if (s->info.agx3_indexed_sampler_valid) {
      if (!dev->sampled_images.bo || !dev->sampled_images.bo->va ||
          !dev->samplers.table.bo || !dev->samplers.table.bo->va) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      const uint64_t pointers[] = {
         dev->sampled_images.bo->va->addr, dev->samplers.table.bo->va->addr,
      };
      texture_pointers = hk_pool_upload(cmd, pointers, sizeof(pointers), 8);
      hk_cmd_buffer_retain_bo(cmd, dev->sampled_images.bo);
      hk_cmd_buffer_retain_bo(cmd, dev->samplers.table.bo);
   }
   if (!root || (s->info.agx3_indexed_sampler_valid && !texture_pointers)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   struct agx3_ioto_uniform_range ranges[3];
   size_t range_count;
   if (!hk_g17p_compute_uniform_ranges(s, root, texture_pointers, ranges, &range_count)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   /* Pool the Ioto program: the command buffer's USC pool sub-allocates
    * (bump pointer, no kernel ioctl) instead of creating a BO per dispatch.
    * The per-dispatch agx_bo_create is the dominant per-op cost (~5ms of
    * ~10ms per op in the 200-op chain); the pool makes it a pointer bump. */
   struct agx_ptr program_t = hk_pool_usc_alloc(
      cmd, AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE,
      AGX_IOTO_PROGRAM_ALIGNMENT);
   if (!program_t.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
   if (!agx_va_in_usc_window(&dev->dev, program_t.gpu) ||
       !agx_va_in_usc_window(&dev->dev, shader_va) ||
       linked->b.size > AGX_USC_WINDOW_SIZE - (shader_va - dev->dev.shader_base)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (hk_g17p_launch_trace_enabled()) {
      for (size_t i = 0; i < range_count; ++i)
         fprintf(stderr, "M5_COMPUTE_UNIFORMS program=%" PRIx64
                 " start=%u count=%u address=%" PRIx64 "\n",
                program_t.gpu, ranges[i].start_halfs,
                 ranges[i].size_halfs, ranges[i].address);
   }

   const uint32_t threadgroup_bytes =
      s->b.info.local_size
         ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u))
         : 0;
   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = program_t.gpu, .shader_va = shader_va,
      .uniform_ranges = ranges, .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size, .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = s->b.info.agx3_staging_known,
      .compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B = threadgroup_bytes,
   };
   struct agx3_g17p_graphics_program program;
   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .program_va = program_t.gpu, .shader_va = shader_va,
   };
   struct agx3_compute_program launch;
   const bool generated = g18
      ? agx3_g18g_compute_program_generate(&desc, &program)
      : agx3_g17g_compute_program_generate(dev->dev.chip, &desc, &program);
   if (!generated ||
       !agx3_cdm_direct_template_sources_compute(s->b.info.uses_resource_info_query,
                                                 false, false, &launch_desc.launch_sources) ||
       !agx3_g17g_native_compute_program_bind(&launch_desc, &launch)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (g18) {
      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, program.length),
             program.bytes, program.length);
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = linked->b.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      const bool ok = agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at) &&
                      code.size <= sizeof(program.bytes);
      if (ok) {
         memcpy(program.bytes, code.data, code.size);
         program.length = code.size;
      }
      util_dynarray_fini(&code);
      if (!ok) {
         mesa_loge("G18G compute Ioto not re-encoded: %s at +0x%x",
                   why ? why : "too long", at);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   }
   memcpy(program_t.cpu, program.bytes, program.length);
   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   /* (rel28b: the native-path homogeneity seal is REVERTED — batching mixed
 * descriptors is where the 3.4x came from; only the precomp helper is
 * sealed away now, in hk_dispatch_precomp.) */
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {local_size.x, local_size.y, local_size.z},
      .dimensions = grid.count[2] != 1 || local_size.z != 1 ? 3
                  : grid.count[1] != 1 || local_size.y != 1 ? 2 : 1,
   };
   /* flags=5 (strong flush) between dependent launches: the weak 0x60000160
    * tail barrier does not give write visibility on G18G (hk_cdm_cache_flush
    * notes), and flag-free chained launches hung the CDM (rel24 run 1).
    * The flags=5 chaining is grounded on hardware (rel24b+), unlike the
    * standalone flush word in hk_cdm_cache_flush, whose only grounded G18G
    * encoding is the flag-free tail. */
   const uint32_t local[3] = {local_size.x, local_size.y, local_size.z};
   const bool recorded = g18_groups
      ? agx3_g17g_native_indirect_groups_compute_launch_append(
           &launch, grid.ptr, local, 5, &sink)
      : agx3_g17g_native_compute_dispatch_append(&launch, &direct, 5, &sink);
   if (!recorded) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (g18) {
      /* Dependent dispatches share one stream (the strong barrier between
       * launches orders them) and hk_EndCommandBuffer appends the final
       * terminate: N dispatches become 1 submit + 1 fence. The stream is
       * capped at HK_G18_BATCH launches so it stays under the kernel's
       * g18_compute_stream_max (64 KiB with the G18 admission patch); at
       * the cap the stream terminates and seals, and the next dispatch
       * rotates to a fresh stream (dispatch_grid's g18_dispatch_sealed
       * check). The default 8 is the validated ceiling for real-model
       * graphs: larger flat grids stall the firmware's multi-launch
       * completion accounting above 9 launches per stream
       * (G18_RECOVERY_PB restart loop -> G18_APP_JOB_FAILED EIO), while
       * small grids survive any batch. Raise the default only after that
       * stall is root-caused. The M6 bisection in
       * docs/asahi/g18g-batch-bisection.md disproves the
       * launches-per-stream framing: batch 4 and batch 8 wedge at the
       * identical submission ordinal=2557 (nodes=51 work=41026), while
       * batch 1 survives only because it is too slow to reach that
       * ordinal in the window. The defect is a fixed submission
       * ordinal, not a stream-size ceiling. */
      /* Clamped to 1400 so the stream stays under the kernel's 64 KiB
       * g18_compute_stream_max even with an oversized user value
       * (w7Q PR-10 smaller finding). */
      const uint32_t batch_limit =
         MIN2(debug_get_num_option("HK_G18_BATCH", 8), 1400);
      /* rel31 (w7C's plan rule + w7P's validator semantics): the kernel
       * sizes the stream's compute plan (pool/SMA/counters) from these
       * resource words alone, and last-wins under-sizes a stream whose
       * big launches precede a small last launch (job 131: 1024-thread
       * launches + the small helper last = small plan = stall). Every
       * scalar field takes the running max; local dims come from the
       * launch with the LARGEST x*y*z product (a per-axis max can exceed
       * the validator's 1024-thread bound, w7P check c). The footprints
       * (scratch, spectpr, local_bytes) are per-shader declarations
       * independent of the product, so they take the running max too:
       * a 1024-prod launch declaring 4 KiB followed by a 256-prod launch
       * declaring 32 KiB still plans for 32 KiB (w92 CHANGES fix).
       * local_bytes is in 4-byte elements at version 1 (the kernel scales
       * the field by four for legacy byte-offset shaders; hk_queue pins
       * version=1 at submit). Raw bytes were measured admission-rejected
       * EINVAL "invalid resource metadata" on 7.1.12-aurora-m6usb-ARCH:
       * element units admitted, bytes rejected (w7X isolate probes). */
      const uint32_t prod =
         local_size.x * local_size.y * local_size.z;
      const uint32_t prev_prod = cs->g18_compute_resources.local_size[0] *
                                 cs->g18_compute_resources.local_size[1] *
                                 cs->g18_compute_resources.local_size[2];
      const uint32_t regs = MAX2(cs->g18_compute_resources.registers_16,
                                 linked->b.nr_gprs);
      const uint32_t staging =
         MAX2(cs->g18_compute_resources.staging_16,
              s->b.info.agx3_staging_halfs);
      const uint32_t stride =
         MAX2(cs->g18_compute_resources.imageblock_stride,
              s->b.info.imageblock_stride);
      const uint32_t scratch =
         MAX2(cs->g18_compute_resources.scratch_bytes,
              s->b.info.scratch_size);
      const uint32_t spectpr =
         MAX2(cs->g18_compute_resources.spectpr_scratch_bytes,
              s->b.info.agx3_spectpr_scratch_size);
      const uint32_t local_b =
         MAX2(cs->g18_compute_resources.local_bytes,
              s->b.info.local_size / 4);
      const uint32_t c_regs =
         MAX2(cs->g18_compute_resources.constant_registers_16,
              s->b.info.has_preamble ? s->b.info.nr_preamble_gprs : 0);
      const uint32_t c_scratch =
         MAX2(cs->g18_compute_resources.constant_scratch_bytes,
              s->b.info.has_preamble ? s->b.info.preamble_scratch_size : 0);
      const uint32_t c_staging =
         MAX2(cs->g18_compute_resources.constant_staging_16,
              s->b.info.has_preamble ? s->b.info.agx3_preamble_staging_halfs
                                     : 0);
      /* Knowledge bit0 (main staging known) merges stream-wide AND: a
       * running-max field is only as known as its least-known launch.
       * Presence bit1 (constant program present) merges OR: one preamble-
       * bearing launch means the stream has one. Bit2 (constant staging
       * known) stays 0: it is only meaningful under bit1, the gate
       * refuses preamble shaders on G18G today, and a preamble stream
       * would conservatively declare its staging unknown — measured:
       * flags bit2 set without bit1 is admission-rejected EINVAL.
       * Scratch, spectpr and the constant_* words are declared even
       * though the gate refuses those shaders on G18G: they stay zero
       * either way, and a later gate change must not silently
       * under-declare the plan again. */
      const uint32_t prev_f =
         cs->stats.cmds == 0 ? 1u : cs->g18_compute_resources.flags;
      const uint32_t res_flags =
         (prev_f & (s->b.info.agx3_staging_known ? 1u : 0u)) |
         ((prev_f | (s->b.info.has_preamble ? 2u : 0u)) & 2u);
      if (prod >= prev_prod || cs->stats.cmds == 0) {
         cs->g18_compute_resources = (struct drm_asahi_g18_compute_resources){
            .version = 1,
            .flags = res_flags,
            .registers_16 = regs,
            .scratch_bytes = scratch,
            .spectpr_scratch_bytes = spectpr,
            .staging_16 = staging,
            .constant_registers_16 = c_regs,
            .constant_scratch_bytes = c_scratch,
            .constant_staging_16 = c_staging,
            .local_bytes = local_b,
            .imageblock_stride = stride,
            .local_size = {local_size.x, local_size.y, local_size.z},
         };
      } else {
         cs->g18_compute_resources.flags = res_flags;
         cs->g18_compute_resources.registers_16 = regs;
         cs->g18_compute_resources.scratch_bytes = scratch;
         cs->g18_compute_resources.spectpr_scratch_bytes = spectpr;
         cs->g18_compute_resources.staging_16 = staging;
         cs->g18_compute_resources.constant_registers_16 = c_regs;
         cs->g18_compute_resources.constant_scratch_bytes = c_scratch;
         cs->g18_compute_resources.constant_staging_16 = c_staging;
         cs->g18_compute_resources.local_bytes = local_b;
         cs->g18_compute_resources.imageblock_stride = stride;
      }
      /* Launch-count cap only (the rel30 code cap is retired: the gate
       * showed generation streams never approach the code boundary). */
      if (cs->stats.cmds + 1 >= batch_limit) {
         uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
         if (!agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate) ||
             sink.capacity - sink.length < sizeof(terminate)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         memcpy(sink.data + sink.length, terminate, sizeof(terminate));
         sink.length += sizeof(terminate);
         cs->g18_dispatch_sealed = true;
      }
   }
   if (hk_g17p_launch_trace_enabled()) {
      fprintf(stderr, "%s native compute recorded: program=%" PRIx64
              " bytes=%u shader=%" PRIx64 " size=%u ranges=%zu grid=%ux%ux%u local=%ux%ux%u\n",
              agx_chip_name(dev->dev.chip), program_t.gpu,
              program.length, shader_va, (unsigned)linked->b.size,
              range_count, grid.count[0], grid.count[1], grid.count[2],
              local_size.x, local_size.y, local_size.z);
      hk_g17p_trace_hexdump("AGX3-compute-ioto", program_t.gpu,
                            program.bytes, program.length);
      hk_g17p_trace_hexdump("AGX3-compute-stream", cs->addr, sink.data, sink.length);
   }
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   cs->stats.cmds++;
}

static void
dispatch_grid(struct hk_cmd_buffer *cmd, struct agx_grid grid, bool in_threads)
{
   hk_cmd_resolve_compute_border(cmd);
   struct hk_shader *s = hk_only_variant(cmd->state.cs.shader);
   if (agx_is_shader_empty(&s->b))
      return;

   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                        cmd->conditional_meta)) {
      const uint64_t patched = hk_apply_conditional_rendering(
         cmd, desc->root.cs.group_count_addr, 3, AGX_BARRIER_ALL);
      if (!patched)
         return;

      /* All API dispatch forms already publish their three group counts in
       * the root. Point both the shader-visible count and the command-stream
       * indirect launch at the predicated copy, so skipped commands also
       * contribute zero pipeline-stat invocations. */
      desc->root.cs.group_count_addr = patched;
      desc->root_dirty = true;
      grid = agx_grid_indirect(patched);
   }

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs)
      return;

   struct agx_workgroup local_size =
      agx_workgroup(s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
                    s->b.info.workgroup_size[2]);

   /* Internal compute work must not contribute to the application's active
    * pipeline query. This also honours hk_pipeline_stat_addr's !in_meta
    * contract in debug builds; graphics meta pauses its own counters. */
   if (!cmd->in_meta) {
      uint64_t stat = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);

      if (hk_stat_enabled(stat)) {
         perf_debug(cmd, "CS invocation statistic");
         uint64_t grid = cmd->state.cs.descriptors.root.cs.group_count_addr;

         libagx_increment_cs_invocations(cmd, agx_1d(1), AGX_BARRIER_ALL, grid,
                                         stat, agx_workgroup_threads(local_size));
      }
   }

   if (!agx_is_indirect(grid) && !in_threads) {
      grid.count[0] *= local_size.x;
      grid.count[1] *= local_size.y;
      grid.count[2] *= local_size.z;
   }

   if (cs->g18_dispatch_sealed) {
      cs = hk_cmd_buffer_get_cs(cmd, true);
      if (!cs)
         return;
   }
   hk_dispatch_with_local_size(cmd, cs, s, grid, local_size);
   cs->stats.calls++;
}

static void
dispatch(struct hk_cmd_buffer *cmd, struct agx_grid grid)
{
   dispatch_grid(cmd, grid, false);
}

/*
 * Launch an exact number of invocations, allowing a partial trailing
 * workgroup.  The common acceleration-structure build shaders have no bounds
 * guard of their own and rely on this; the AGX command stream takes a thread
 * count natively, so "unaligned" costs nothing here beyond skipping the
 * workgroup-to-thread multiply that the API entry points do.
 *
 * The group_count the root still advertises is rounded up, because that is
 * what gl_NumWorkGroups and the compute-invocation statistic mean.
 */
void
hk_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer, uint32_t invocations_x,
                          uint32_t invocations_y, uint32_t invocations_z)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;

   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   hk_cmd_resolve_compute_border(cmd);
   struct hk_shader *s = hk_only_variant(cmd->state.cs.shader);
   if (!s || agx_is_shader_empty(&s->b))
      return;

   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;

   VkDispatchIndirectCommand group_count = {
      .x = DIV_ROUND_UP(invocations_x, s->b.info.workgroup_size[0]),
      .y = DIV_ROUND_UP(invocations_y, s->b.info.workgroup_size[1]),
      .z = DIV_ROUND_UP(invocations_z, s->b.info.workgroup_size[2]),
   };
   desc->root.cs.group_count_addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);
   desc->root.cs.grid_helper_sparse_map_addr = 0;

   dispatch_grid(cmd, agx_3d(invocations_x, invocations_y, invocations_z),
                 true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                   uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY,
                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   desc->root.cs.base_group[0] = baseGroupX;
   desc->root.cs.base_group[1] = baseGroupY;
   desc->root.cs.base_group[2] = baseGroupZ;

   /* We don't want to key the shader to whether we're indirectly dispatching,
    * so treat everything as indirect.
    */
   VkDispatchIndirectCommand group_count = {
      .x = groupCountX,
      .y = groupCountY,
      .z = groupCountZ,
   };

   desc->root.cs.group_count_addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);
   desc->root.cs.grid_helper_sparse_map_addr = 0;

   dispatch(cmd, agx_3d(groupCountX, groupCountY, groupCountZ));
}

/*
 * Dispatch a ray-tracing megakernel.
 *
 * VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR has its own descriptor state, but the
 * megakernel executes on the ordinary compute path, so the ray-tracing state is
 * installed into the compute slots for the duration of one dispatch and put
 * back afterwards.  Anything the dispatch lazily allocates inside the
 * descriptor state (a pushed descriptor snapshot, the constant-data address)
 * is carried back rather than dropped, or it would leak.
 */
void
hk_cmd_dispatch_rays(struct hk_cmd_buffer *cmd, struct hk_api_shader *shader,
                     uint64_t record_addr, uint64_t group_count_addr,
                     struct agx_grid grid)
{
   struct hk_descriptor_state *rt = &cmd->state.rt.descriptors;

   if (rt->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, rt);

   const struct hk_compute_state saved = cmd->state.cs;

   cmd->state.cs.shader = shader;
   cmd->state.cs.descriptors = *rt;

   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;
   desc->root.cs.group_count_addr = group_count_addr;
   desc->root.cs.grid_helper_sparse_map_addr = 0;
   desc->root.cs.trace_rays_addr = record_addr;
   desc->root_dirty = true;

   dispatch(cmd, grid);

   /* Carry the state back before restoring, so a pushed descriptor set the
    * flush above allocated stays owned by the ray-tracing state. */
   *rt = cmd->state.cs.descriptors;
   rt->root.cs.trace_rays_addr = 0;

   cmd->state.cs = saved;
   cmd->state.cs.descriptors.root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;

   /* Arguments are normally read through the sparse read-only shadow, so that
    * a sparse resident buffer honours sparseResidencyNonResidentStrict: an
    * unbound page reads as zero there, and a zero grid launches nothing.
    *
    * On G17P that shadow cannot be read here.  A read through the shadow does
    * not reliably return data written through the primary mapping in the same
    * submission.  Measured by forcing hk_g17p_sparse_buffer_copy() to read
    * resident pages through the shadow as well, over five runs of
    * dEQP-VK.sparse_resources.buffer.ssbo.sparse_residency: buffer_size_2_10
    * and _2_16 failed 5/5, and _2_20 failed 1/5.  The same build passes 3/3
    * unforced, and an added strong CDM cache-flush record does not cure it.
    * The mechanism is not established; what is established is that the value
    * read back is not dependable.
    *
    * Indirect dispatch is where this was measured, not the only place it can
    * bite.  The storage-buffer lowering and the sparse buffer copy both read
    * resident pages through the primary mapping and consult the residency
    * bitmap, so neither is exposed.  hk_CmdDrawIndirect(),
    * hk_CmdDrawIndexedIndirect(), hk_CmdDrawIndirectCount() and conditional
    * rendering do still hand the shadow address to the hardware, which reads
    * the record from it, so the same unreliable read is latent on those paths.
    * They have not been probed: a draw whose indirect arguments come from an
    * unbound page is the same unbounded-work hazard this change exists to
    * remove, and is not something to demonstrate on a shared machine.
    *
    * So do what they do: name the primary mapping and hand the grid helper the
    * bitmap, which substitutes a zero grid for a non-resident page and keeps
    * the strictness promise.  A sparse buffer without residency has no bitmap;
    * every page an application may legally read from it is bound.
    */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* A residency bitmap is only useful with the helper that reads it. That
    * helper is built for devices that enabled sparseResidencyBuffer, which is
    * the only way to create a buffer carrying a bitmap; if it is somehow
    * absent, keep the old behaviour rather than refusing the dispatch. */
   const bool have_sparse_helper = dev->g17p_grid_helper_sparse != NULL;
   const bool use_primary =
      dev->dev.chip == AGX_CHIP_G17P && buffer->va &&
      (!buffer->sparse_map || have_sparse_helper);

   uint64_t dispatch_addr = hk_buffer_address(buffer, offset, !use_primary);
   assert(dispatch_addr != 0);

   desc->root.cs.group_count_addr = dispatch_addr;
   desc->root.cs.grid_helper_sparse_map_addr =
      (use_primary && buffer->sparse_map) ? buffer->sparse_map->va->addr : 0;
   dispatch(cmd, agx_grid_indirect(dispatch_addr));
}
