/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Exercise first-draw coverage and background-program selection with real
 * compiled shaders and host-backed GPU allocations.
 */
#include "../hk_cmd_draw.c"
#include "hk_instance.h"
#include "vk_alloc.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo bos[16];
static unsigned bo_count;
static enum agx_bg_eot_op background_op;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   CHECK(bo_count < ARRAY_SIZE(bos) && size < 0x100000);
   struct fake_bo *fake = &bos[bo_count++];
   fake->va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)bo_count * 0x100000,
      .size_B = size,
   };
   fake->bo = (struct agx_bo){
      .dev = dev,
      .va = &fake->va,
      .size = size,
      ._map = calloc(1, size),
      /* Keep a fixture reference so release never reaches the DRM backend. */
      .refcnt = 2,
   };
   CHECK(fake->bo._map);
   return &fake->bo;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return __wrap_agx_bo_create(&dev->dev, size, 0, 0, NULL);
}

struct agx_bg_eot_shader *__real_agx_get_bg_eot_shader_checked(
   struct agx_bg_eot_cache *cache, struct agx_bg_eot_key *key,
   enum agx_bg_eot_error *error);
struct agx_bg_eot_shader *__wrap_agx_get_bg_eot_shader_checked(
   struct agx_bg_eot_cache *cache, struct agx_bg_eot_key *key,
   enum agx_bg_eot_error *error);

struct agx_bg_eot_shader *
__wrap_agx_get_bg_eot_shader_checked(struct agx_bg_eot_cache *cache,
                                    struct agx_bg_eot_key *key,
                                    enum agx_bg_eot_error *error)
{
   background_op = key->op[0];
   return __real_agx_get_bg_eot_shader_checked(cache, key, error);
}

static struct hk_api_shader *
compile(struct hk_device *dev, nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   struct vk_shader_compile_info info = {
      .stage = b->shader->info.stage,
      .nir = b->shader,
      .next_stage_mask = b->shader->info.stage == MESA_SHADER_VERTEX
                         ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
      .robustness = &vk_robustness_disabled,
   };
   const struct vk_features features = {0};
   struct hk_api_shader *shader = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc,
                           &shader) == VK_SUCCESS);
   CHECK(shader);
   return shader;
}

static struct hk_api_shader *
fullscreen_vs(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen triangle");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
   nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                   nir_imm_float(&b, 1.0f)), 0xf);
   return compile(dev, &b);
}

enum kill_mode { OPAQUE, TERMINATE, DEMOTE };

static struct hk_api_shader *
color_fs(struct hk_device *dev, enum kill_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "color output");
   if (mode != OPAQUE) {
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *discard = nir_flt_imm(&b, x, 16.0f);
      if (mode == TERMINATE) {
         nir_push_if(&b, discard);
         nir_terminate(&b);
         nir_pop_if(&b, NULL);
      } else {
         nir_demote_if(&b, discard);
      }
   }
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .src_type = nir_type_float32);
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;
   hk_preprocess_nir_internal(dev->vk.physical, b.shader);
   return compile(dev, &b);
}

static void
check_draw(struct hk_cmd_buffer *cmd, enum kill_mode mode)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_rendering_state *render = &gfx->render;
   struct hk_cs stream = {.type = HK_CS_VDM};
   render->zls_first_cs = &stream;
   render->first_draw_seen = false;
   render->color_written = 0;
   struct hk_api_shader *fs = color_fs(dev, mode);
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs;
   CHECK(hk_bound_fs(cmd)->info.fs.may_kill == (mode != OPAQUE));

   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(render->color_att[0].iview),
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   stream.cr.bg.main = hk_build_bg_eot(cmd, &info, false, false, false, NULL);
   CHECK(stream.cr.bg.main.usc);
   CHECK(background_op == AGX_BG_LOAD);
   const uint64_t load_program = stream.cr.bg.main.usc;

   const struct agx_draw draw = {.b = agx_3d(3, 1, 1)};
   hk_g17p_note_first_draw(cmd, &stream, draw);
   CHECK(render->first_draw_seen);
   CHECK(render->color_covered == (mode == OPAQUE ? BITFIELD_BIT(0) : 0));
   render->color_written = BITFIELD_BIT(0);
   hk_g17p_elide_untouched_color(cmd, &stream);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(stream.cr.bg.main.usc);
   CHECK(background_op == (mode == OPAQUE ? AGX_BG_CLEAR : AGX_BG_LOAD));
   CHECK((stream.cr.bg.main.usc != load_program) == (mode == OPAQUE));
   hk_api_shader_destroy(&dev->vk, &fs->vk, &dev->vk.alloc);
}

static void
check_chip(enum agx_chip chip, unsigned clusters)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(instance && pdev && dev && cmd);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = clusters;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);
   dev->rodata.bo = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);

   cmd->vk.base.device = &dev->vk;
   struct agx_bo *ioto = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->ioto = (struct hk_ioto_arena){
      .bo = ioto, .map = ioto->_map, .base = ioto->va->addr, .capacity = ioto->size,
   };
   struct agx_bo *data = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->uploader.main = (struct hk_uploader){
      .map = data->_map, .base = data->va->addr, .capacity = data->size,
      .cpu_cached = true,
   };

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   struct hk_image image = {.vk.samples = VK_SAMPLE_COUNT_1_BIT};
   struct hk_image_view view = {.vk = {
      .image = &image.vk,
      .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
      .format = format,
   }};
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   gfx->render = (struct hk_rendering_state){
      .area.extent = {32, 32},
      .cr = {.width = 32, .height = 32, .layers = 1},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {.iview = &view, .vk_format = format,
                      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                      .store_op = VK_ATTACHMENT_STORE_OP_STORE},
      .tilebuffer = hk_tilebuffer_layout(dev, &format, sizeof(format), 1, 1,
                                         false, false, BITFIELD_BIT(0)),
   };
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->vp.viewport_count = dyn->vp.scissor_count = 1;
   dyn->vp.viewports[0] = (VkViewport){.width = 32, .height = 32, .maxDepth = 1};
   dyn->vp.scissors[0] = gfx->render.area;
   dyn->ms.rasterization_samples = dyn->ms.sample_mask = 1;
   dyn->cb.color_write_enables = BITFIELD_BIT(0);
   dyn->cb.attachments[0].write_mask = 0xf;
   gfx->fast_link_fs.app_color_written = BITFIELD_BIT(0);

   struct hk_api_shader *vs = fullscreen_vs(dev);
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_square);
   check_draw(cmd, OPAQUE);
   check_draw(cmd, TERMINATE);
   check_draw(cmd, DEMOTE);

   hk_api_shader_destroy(&dev->vk, &vs->vk, &dev->vk.alloc);
   hk_cmd_buffer_release_bos(cmd, &dev->dev);
   util_dynarray_fini(&cmd->large_bos);
   free(cmd->retained_set);
   agx_bg_eot_cleanup(&dev->bg_eot);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(cmd);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_chip(AGX_CHIP_G15S, 2);
   check_chip(AGX_CHIP_G16G, 1);
   glsl_type_singleton_decref();
   return 0;
}
