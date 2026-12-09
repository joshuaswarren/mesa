/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"

static struct {
   struct agx_bo bo;
   struct agx_va va;
} fake_bos[8];
static unsigned num_fake_bos;

__typeof__(agx_bo_create) __wrap_agx_bo_create;
__typeof__(agx_bo_unreference) __wrap_agx_bo_unreference;

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   assert(num_fake_bos < ARRAY_SIZE(fake_bos));
   unsigned i = num_fake_bos++;
   size = ALIGN_POT(size, 4096);
   void *map = aligned_alloc(4096, size);
   assert(map);
   memset(map, 0, size);
   fake_bos[i].va = (struct agx_va){
      .addr = dev->shader_base + (i + 1) * UINT64_C(0x100000),
      .size_B = size,
   };
   fake_bos[i].bo = (struct agx_bo){
      .dev = dev, .va = &fake_bos[i].va, .size = size, ._map = map,
      .flags = flags, .refcnt = 1,
   };
   return &fake_bos[i].bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (bo) {
      assert(bo->dev == dev && bo->refcnt > 0);
      if (--bo->refcnt == 0) {
         free(bo->_map);
         bo->_map = NULL;
      }
   }
}

struct fixture {
   struct hk_device dev;
   struct hk_physical_device physical;
   VkCommandPool pool;
   struct hk_cmd_buffer *cmd;
   struct hk_cs cs;
   struct hk_linked_shader linked;
   struct hk_shader shader;
   uint32_t stream[HK_M5_CDM_ROOT_SIZE / sizeof(uint32_t)];
};

static struct agx_bo *
create_upload(struct fixture *f, struct hk_uploader *uploader)
{
   struct agx_bo *bo = __wrap_agx_bo_create(
      &f->dev.dev, HK_CMD_BO_SIZE, 256, AGX_BO_WRITEBACK, "test upload");
   const VkAllocationCallbacks *alloc = &f->dev.vk.alloc;
   struct hk_cmd_bo *upload = vk_zalloc(alloc, sizeof(*upload), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(upload);
   upload->bo = bo;
   upload->map = uploader->map = bo->_map;
   upload->addr = uploader->base = bo->va->addr;
   upload->size = uploader->capacity = bo->size;
   uploader->offset = 0;
   uploader->cpu_cached = true;
   list_addtail(&upload->link, &uploader->bos);
   return bo;
}

static void
fixture_init(struct fixture *f)
{
   struct hk_device *dev = &f->dev;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.physical = &f->physical.vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = AGX_CHIP_G17S;
   dev->dev.params.num_clusters_total = 2;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   dev->dev.shader_base = UINT64_C(0x100000000);
   dev->m5_rt.enabled = true;
   dev->m5_rt.as_table_uniform = __wrap_agx_bo_create(
      &dev->dev, 4096, 4096, AGX_BO_WRITEBACK, "test m5 rt uniform");
   f->physical.vk.properties.maxComputeWorkGroupInvocations = 1024;
   assert(hk_CreateCommandPool(hk_device_to_handle(dev),
                               &(VkCommandPoolCreateInfo){
                                  .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                               }, NULL, &f->pool) == VK_SUCCESS);
   struct vk_command_buffer *cmd;
   assert(hk_cmd_buffer_ops.create((struct vk_command_pool *)(uintptr_t)f->pool,
                                   VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &cmd) == VK_SUCCESS);
   f->cmd = container_of(cmd, struct hk_cmd_buffer, vk);

   struct agx_bo *code = __wrap_agx_bo_create(
      &dev->dev, 256, 128, AGX_BO_EXEC, "test code");
   struct agx_bo *preamble = __wrap_agx_bo_create(
      &dev->dev, 256, 128, AGX_BO_EXEC, "test preamble");
   f->linked.b = (struct agx_linked_shader){.bo = code, .size = 256, .nr_gprs = 16};
   f->shader = (struct hk_shader){
      .only_linked = &f->linked, .bo = preamble, .code_ptr = preamble->_map,
      .code_size = 256, .info = {.stage = MESA_SHADER_COMPUTE,
                                 .agx3_uses_root = true, .set_count = 1},
      .root_descriptor_size = offsetof(struct hk_root_descriptor_table, cs) + 32,
      .b.info = {.stage = MESA_SHADER_COMPUTE, .binary_size = 256,
                 .agx3_staging_known = true, .agx3_preamble_staging_known = true,
                 .agx3_preamble_tps_inputs = true, .has_preamble = true,
                 .preamble_offset = 64, .preamble_size = 4,
                 .preamble_scratch_size = 32,
                 .rodata = {.base_uniform = 8, .size_16 = 2, .offset = 128}},
   };
   assert(agx3_cprog_inputs_init((uint64_t[AGX3_CPROG_INPUT_WORDS]){1u << 8},
                                 &f->shader.b.info.agx3_preamble_inputs));

   create_upload(f, &f->cmd->uploader.main);
   create_upload(f, &f->cmd->uploader.root);
   struct agx_bo *arena = __wrap_agx_bo_create(
      &f->dev.dev, HK_CMD_BO_SIZE, HK_IOTO_PROGRAM_ALIGNMENT,
      AGX_BO_EXEC | AGX_BO_LOW_VA, "test arena");
   util_dynarray_append(&f->cmd->large_bos, arena);
   f->cmd->ioto = (struct hk_ioto_arena){
      .bo = arena, .map = arena->_map, .base = arena->va->addr,
      .capacity = arena->size,
   };
   memset(f->stream, 0xcc, sizeof(f->stream));
   f->cs = (struct hk_cs){
      .cmd = f->cmd, .type = HK_CS_CDM, .start = f->stream,
      .current = f->stream, .end = f->stream + ARRAY_SIZE(f->stream),
   };
   f->cmd->current_cs.cs = &f->cs;
}

static void
fixture_fini(struct fixture *f)
{
   f->cmd->current_cs.cs = NULL;
   util_dynarray_fini(&f->cs.compute_resources);
   hk_g17p_linked_compute_cache_finish(&f->linked);
   hk_DestroyCommandPool(hk_device_to_handle(&f->dev), f->pool, NULL);
   __wrap_agx_bo_unreference(&f->dev.dev, f->dev.m5_rt.as_table_uniform);
   __wrap_agx_bo_unreference(&f->dev.dev, f->linked.b.bo);
   __wrap_agx_bo_unreference(&f->dev.dev, f->shader.bo);
   for (unsigned i = 0; i < num_fake_bos; ++i)
      assert(fake_bos[i].bo.refcnt == 0 && fake_bos[i].bo._map == NULL);
   num_fake_bos = 0;
}

static size_t
dispatch_delta_B(struct fixture *f, bool is_rt, uint32_t scratch_size,
                 uint64_t trace_rays_addr)
{
   f->shader.b.info.uses_ray_traversal = is_rt;
   f->shader.b.info.ray_traversal_depth_nonzero = is_rt;
   f->shader.b.info.scratch_size = scratch_size;
   f->linked.b.scratch_size = scratch_size;
   f->linked.b.agx3_spectpr_scratch_size = scratch_size;
   f->cmd->state.cs.descriptors.root.cs.trace_rays_addr = trace_rays_addr;
   uint8_t *before = (uint8_t *)f->cs.current;
   hk_dispatch_m5_native(f->cmd, &f->cs, &f->shader, agx_1d(1),
                         (struct agx_workgroup){32, 1, 1});
   assert(!vk_command_buffer_has_error(&f->cmd->vk));
   return (size_t)((uint8_t *)f->cs.current - before);
}

int
main(void)
{
   struct fixture f = {0};
   fixture_init(&f);

   const size_t full = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;
   const size_t elided = full - AGX3_CDM_BARRIER_SIZE;

   /* 1. non-RT -> non-RT, non-RT -> RT, RT -> non-RT, and RT -> RT elide weak barrier. */
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0) == elided);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0) == elided);

   /* 2. Explicit pipeline barrier prevents elision before next RT dispatch. */
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(f.cmd),
                          &(VkDependencyInfo){
                             .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                             .memoryBarrierCount = 1,
                             .pMemoryBarriers = &mb,
                          });
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, true, 0, 0) == full);

   /* 3. Ray-tracing pipeline dispatches (trace_rays_addr != 0) stay isolated. */
   assert(dispatch_delta_B(&f, true, 0, 0x1000) == full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, true, 0, 0) == full);

   /* 4. Large-scratch RT dispatch (> HK_M5_OVERLAP_MAX_SCRATCH_B) stays isolated. */
   assert(dispatch_delta_B(&f, true, HK_M5_OVERLAP_MAX_SCRATCH_B * 2, 0) == full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, false, 0, 0) == full);

   fixture_fini(&f);
   return 0;
}
