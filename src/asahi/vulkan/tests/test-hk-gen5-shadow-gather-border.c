/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_native_descriptor.h"
#include "hk_native_sampler.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_shader.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/compiler/agx_nir_texture.h"
#include "asahi/genxml/agx_pack.h"
#include "asahi/lib/agx_chip.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "vk_pipeline.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

enum desc_family {
   DESC_COMBINED_SET = 0,
   DESC_SEPARATE_SET = 1,
   DESC_COMBINED_BUFFER = 2,
   DESC_SEPARATE_PUSH = 3,
};

static bool
ref_compare(enum agx_compare_func func, float ref, float depth, bool is_fixed)
{
   if (is_fixed) {
      ref = CLAMP(ref, 0.0f, 1.0f);
      depth = CLAMP(depth, 0.0f, 1.0f);
   }
   switch (func) {
   case AGX_COMPARE_FUNC_NEVER:
      return false;
   case AGX_COMPARE_FUNC_LESS:
      return ref < depth;
   case AGX_COMPARE_FUNC_EQUAL:
      return ref == depth;
   case AGX_COMPARE_FUNC_LEQUAL:
      return ref <= depth;
   case AGX_COMPARE_FUNC_GREATER:
      return ref > depth;
   case AGX_COMPARE_FUNC_NOT_EQUAL:
      return ref != depth;
   case AGX_COMPARE_FUNC_GEQUAL:
      return ref >= depth;
   case AGX_COMPARE_FUNC_ALWAYS:
      return true;
   }
   abort();
}

static struct hk_descriptor_set_layout *
make_layout(enum agx_chip chip, enum desc_family family,
            unsigned generation_override)
{
   const unsigned gen = generation_override
                           ? generation_override
                           : agx_chip_descriptor_generation(chip);
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(gen);
   CHECK(native.stride);

   const bool separate =
      family == DESC_SEPARATE_SET || family == DESC_SEPARATE_PUSH;
   const uint32_t bindings = separate ? 2 : 1;
   const uint32_t stride = family == DESC_COMBINED_BUFFER ? 128 : native.stride;

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + bindings * sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = gen;
   layout->native_sampler_indices = agx_chip_agx3_path(chip);
   if (family == DESC_COMBINED_BUFFER)
      layout->vk.flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
   if (family == DESC_SEPARATE_PUSH)
      layout->vk.flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;

   layout->binding_count = bindings;
   if (!separate) {
      layout->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .array_size = 1,
         .stride = stride,
         .offset = 0,
      };
   } else {
      layout->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .array_size = 1,
         .stride = stride,
         .offset = 0,
      };
      layout->binding[1] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_SAMPLER,
         .array_size = 1,
         .stride = stride,
         .offset = stride,
      };
   }
   layout->non_variable_descriptor_buffer_size = bindings * stride;
   return layout;
}

static nir_shader *
build_shadow_gather(enum desc_family family, float ref, unsigned dest_bits)
{
   const bool separate =
      family == DESC_SEPARATE_SET || family == DESC_SEPARATE_PUSH;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "gen5 shadow gather border");

   nir_deref_instr *tex_deref;
   nir_deref_instr *samp_deref;
   if (!separate) {
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_uniform,
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, true, false, GLSL_TYPE_FLOAT),
         "combined");
      var->data.descriptor_set = 0;
      var->data.binding = 0;
      tex_deref = nir_build_deref_var(&b, var);
      samp_deref = tex_deref;
   } else {
      nir_variable *tex_var = nir_variable_create(
         b.shader, nir_var_uniform,
         glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "tex");
      tex_var->data.descriptor_set = 0;
      tex_var->data.binding = 0;
      nir_variable *samp_var = nir_variable_create(
         b.shader, nir_var_uniform, glsl_bare_shadow_sampler_type(), "samp");
      samp_var->data.descriptor_set = 0;
      samp_var->data.binding = 1;
      tex_deref = nir_build_deref_var(&b, tex_var);
      samp_deref = nir_build_deref_var(&b, samp_var);
   }

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_tg4;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->is_shadow = true;
   tex->dest_type = dest_bits == 16 ? nir_type_float16 : nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &samp_deref->def);
   tex->src[2] =
      nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, -0.05f, 0.5f));
   tex->src[3] =
      nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, ref));
   nir_def_init(&tex->instr, &tex->def, 4, dest_bits);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *out = dest_bits == 16 ? nir_f2f32(&b, &tex->def) : &tex->def;
   nir_store_global(&b, out, nir_imm_int64(&b, 0x200000), .align_mul = 16);
   return b.shader;
}

static void
optimize(nir_shader *s)
{
   bool progress;
   do {
      progress = nir_opt_constant_folding(s);
      progress |= nir_opt_copy_prop(s);
      progress |= nir_opt_dead_cf(s);
      progress |= nir_opt_dce(s);
      progress |= nir_opt_algebraic(s);
   } while (progress);
}

/* Where the model places the memory the lowered shader reads. */
#define SET_ADDR  0x10000000ull
#define ROOT_ADDR 0x30000000ull
#define HEAP_ADDR 0x40000000ull

#define SET_SIZE     256
#define HEAP_ENTRIES 16

/* Heap entries of the API sampler, its clamp-to-0 twin, and the unbiased pair
 * a sampler with a LOD bias also has (hk_CreateSampler()). Every other entry
 * holds a decoy. */
enum {
   HEAP_API = 3,
   HEAP_CLAMP_0 = 4,
   HEAP_UNBIASED = 5,
   HEAP_UNBIASED_CLAMP_0 = 6,
};

struct memory {
   uint8_t set[SET_SIZE];
   struct hk_native_sampler_descriptor heap[HEAP_ENTRIES];
   unsigned heap_loads;
};
static_assert(sizeof(struct hk_native_sampler_descriptor) ==
                 HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE,
              "a sampler heap entry is one native sampler descriptor");

struct gather_case {
   enum agx_chip chip;
   enum desc_family family;
   enum agx_texture_type tex_type;
   enum agx_compare_func func;
   float ref;
   float border;
   bool custom;
   float lod_bias;
   unsigned dest_bits;
   /* Lanes that fall on the border; the others are interior. */
   unsigned border_lanes;
   bool interior_edges;
};

static struct hk_native_sampler_descriptor
pack_sampler(const struct gather_case *c, enum agx_compare_func func,
             enum agx_border_colour border, float lod_bias)
{
   const struct hk_native_sampler_state state = {
      .minimum_lod = 0.0f,
      .maximum_lod = 15.0f,
      .lod_bias = lod_bias,
      .maximum_anisotropy = 1,
      .magnify = AGX_FILTER_NEAREST,
      .minify = AGX_FILTER_NEAREST,
      .mip_filter = AGX_MIP_FILTER_NEAREST,
      .wrap_s = AGX_WRAP_CLAMP_TO_BORDER,
      .wrap_t = AGX_WRAP_CLAMP_TO_BORDER,
      .wrap_r = AGX_WRAP_CLAMP_TO_BORDER,
      .compare_func = func,
      .border_colour = border,
      .reduction_mode = HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE,
      .compare_enable = true,
   };
   struct hk_native_sampler_descriptor out = {0};
   CHECK(hk_pack_native_sampler(c->chip, &out, &state));
   return out;
}

/* Fill the sampler heap as hk_CreateSampler() does and write the descriptors
 * with the driver's own vkGetDescriptorEXT, so the shader is checked against
 * the bytes it will read. */
static void
fill_memory(struct memory *mem, const struct gather_case *c,
            const struct hk_descriptor_set_layout *layout)
{
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(layout->descriptor_generation);

   memset(mem, 0, sizeof(*mem));
   const enum agx_compare_func decoy = (enum agx_compare_func)(c->func ^ 1);
   for (unsigned i = 0; i < HEAP_ENTRIES; ++i) {
      mem->heap[i] = pack_sampler(c, decoy, AGX_BORDER_COLOUR_OPAQUE_WHITE,
                                  -c->lod_bias);
   }
   mem->heap[HEAP_API] = pack_sampler(
      c, c->func, AGX_BORDER_COLOUR_OPAQUE_WHITE, c->lod_bias);
   mem->heap[HEAP_CLAMP_0] = pack_sampler(
      c, c->func, AGX_BORDER_COLOUR_TRANSPARENT_BLACK, c->lod_bias);
   mem->heap[HEAP_UNBIASED] =
      pack_sampler(c, c->func, AGX_BORDER_COLOUR_OPAQUE_WHITE, 0.0f);
   mem->heap[HEAP_UNBIASED_CLAMP_0] =
      pack_sampler(c, c->func, AGX_BORDER_COLOUR_TRANSPARENT_BLACK, 0.0f);

   struct hk_rc_sampler rc[HEAP_ENTRIES] = {0};
   for (unsigned i = 0; i < HEAP_ENTRIES; ++i) {
      rc[i].index = i;
      memcpy(&rc[i].key, mem->heap[i].opaque, sizeof(rc[i].key));
   }

   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_sampler *sampler = calloc(1, sizeof(*sampler));
   struct hk_image *image = calloc(1, sizeof(*image));
   struct hk_image_view *view = calloc(1, sizeof(*view));
   CHECK(pdev && dev && sampler && image && view);

   pdev->dev.chip = c->chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->dev.chip = c->chip;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   vk_object_base_init(&dev->vk, &sampler->vk.base, VK_OBJECT_TYPE_SAMPLER);
   sampler->plane_count = c->custom ? 2 : 1;
   sampler->planes[0].hw = &rc[HEAP_API];
   sampler->mip_lod_bias = c->lod_bias;
   if (c->custom) {
      sampler->planes[1].hw = &rc[HEAP_CLAMP_0];
      sampler->has_border = true;
      sampler->custom_border.float32[0] = c->border;
   }
   if (c->lod_bias != 0.0f) {
      sampler->planes[0].unbiased = &rc[HEAP_UNBIASED];
      if (c->custom)
         sampler->planes[1].unbiased = &rc[HEAP_UNBIASED_CLAMP_0];
   }

   image->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   vk_object_base_init(&dev->vk, &view->vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view->vk.image = &image->vk;
   view->vk.format = c->tex_type == AGX_TEXTURE_TYPE_FLOAT
                        ? VK_FORMAT_D32_SFLOAT
                        : VK_FORMAT_D16_UNORM;
   view->plane_count = 1;
   struct agx_texture_gen10_packed packed = {0};
   agx_pack(&packed, TEXTURE_GEN10, cfg) {
      cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
      cfg.layout = AGX_LAYOUT_TWIDDLED;
      cfg.type = c->tex_type;
      cfg.width = 4;
      cfg.height = 4;
      cfg.first_level = 0;
      cfg.last_level = 0;
   }
   static_assert(sizeof(packed) <= sizeof(view->planes[0].sampled),
                 "the native texture descriptor holds a Gen10 texture");
   memcpy(&view->planes[0].sampled, &packed, sizeof(packed));

   const VkSampler sampler_handle = hk_sampler_to_handle(sampler);
   const VkDescriptorImageInfo info = {
      .sampler = sampler_handle,
      .imageView = hk_image_view_to_handle(view),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   for (unsigned b = 0; b < layout->binding_count; ++b) {
      VkDescriptorGetInfoEXT get = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = layout->binding[b].type,
      };
      if (get.type == VK_DESCRIPTOR_TYPE_SAMPLER)
         get.data.pSampler = &sampler_handle;
      else if (get.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
         get.data.pSampledImage = &info;
      else
         get.data.pCombinedImageSampler = &info;

      uint8_t desc[128];
      hk_GetDescriptorEXT(hk_device_to_handle(dev), &get, sizeof(desc), desc);
      CHECK(layout->binding[b].offset + native.stride <= sizeof(mem->set));
      memcpy(mem->set + layout->binding[b].offset, desc, native.stride);
   }

   free(view);
   free(image);
   free(sampler);
   free(dev);
   free(pdev);
}

/* Replace a load from a constant address by what the memory holds there. */
static nir_def *
load_memory(nir_builder *b, struct memory *mem, uint64_t addr,
            const nir_def *def)
{
   CHECK(def->num_components == 1);
   const unsigned size = def->bit_size / 8;

   if (addr == ROOT_ADDR + hk_root_descriptor_offset(sampler_heap_address)) {
      CHECK(def->bit_size == 64);
      return nir_imm_int64(b, HEAP_ADDR);
   }

   const uint8_t *src;
   if (addr >= SET_ADDR && addr + size <= SET_ADDR + sizeof(mem->set)) {
      src = mem->set + (addr - SET_ADDR);
   } else {
      CHECK(addr >= HEAP_ADDR && addr + size <= HEAP_ADDR + sizeof(mem->heap));
      src = (const uint8_t *)mem->heap + (addr - HEAP_ADDR);
      ++mem->heap_loads;
   }

   uint64_t value = 0;
   memcpy(&value, src, size);
   return nir_imm_intN_t(b, value, def->bit_size);
}

static bool
resolve_load(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct memory *mem = data;
   nir_def *val = NULL;

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
      val = nir_imm_int64(b, ROOT_ADDR);
      break;
   case nir_intrinsic_load_descriptor_set_agx:
      CHECK(nir_intrinsic_desc_set(intr) == 0);
      val = nir_imm_int64(b, SET_ADDR);
      break;
   case nir_intrinsic_load_global_constant:
      /* Only a sampler with a custom border has a heap entry to read. */
      CHECK(!nir_src_is_const(intr->src[0]) ||
            nir_src_as_uint(intr->src[0]) < HEAP_ADDR ||
            !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE));
      if (nir_src_is_const(intr->src[0])) {
         val = load_memory(b, mem, nir_src_as_uint(intr->src[0]), &intr->def);
      }
      break;
   case nir_intrinsic_load_global_constant_offset:
      if (nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1])) {
         val = load_memory(b, mem,
                           nir_src_as_uint(intr->src[0]) +
                              nir_src_as_uint(intr->src[1]),
                           &intr->def);
      }
      break;
   default:
      break;
   }

   if (!val)
      return false;
   nir_def_replace(&intr->def, val);
   return true;
}

static void
evaluate_case(const struct gather_case *c)
{
   struct hk_descriptor_set_layout *layout = make_layout(c->chip, c->family, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   nir_shader *s = build_shadow_gather(c->family, c->ref, c->dest_bits);
   CHECK(hk_nir_lower_descriptors(s, &vk_robustness_disabled, 1, layouts, false,
                                  false, 0, false, false, false, false, false,
                                  false, true));
   nir_validate_shader(s, "after hk_nir_lower_descriptors");

   struct memory mem;
   fill_memory(&mem, c, layout);

   unsigned shadow_taps = 0, raw_one_taps = 0, raw_zero_taps = 0;
   const float ord_vals[4] = {0.25f, 0.75f, 0.5f, 0.125f};

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            CHECK(tex->op == nir_texop_tg4);
            nir_def *val;
            if (tex->is_shadow) {
               ++shadow_taps;
               if (c->dest_bits == 16) {
                  val = nir_vec4(&b, nir_imm_float16(&b, ord_vals[0]),
                                 nir_imm_float16(&b, ord_vals[1]),
                                 nir_imm_float16(&b, ord_vals[2]),
                                 nir_imm_float16(&b, ord_vals[3]));
               } else {
                  val = nir_imm_vec4(&b, ord_vals[0], ord_vals[1], ord_vals[2],
                                     ord_vals[3]);
               }
            } else {
               CHECK(nir_tex_instr_src_index(tex, nir_tex_src_comparator) < 0);
               const bool is_zero =
                  !!(tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0);
               raw_zero_taps += is_zero;
               raw_one_taps += !is_zero;
               /* Interior lanes: NaN (0x7fc12345) and 0.4, or 0.0 and 1.0. */
               nir_def *lanes[4];
               for (unsigned i = 0; i < 4; ++i) {
                  if (c->border_lanes & (1 << i))
                     lanes[i] = nir_imm_float(&b, is_zero ? 0.0f : 1.0f);
                  else if (c->interior_edges)
                     lanes[i] = nir_imm_float(&b, i & 1 ? 1.0f : 0.0f);
                  else if (i & 1)
                     lanes[i] = nir_imm_float(&b, 0.4f);
                  else
                     lanes[i] = nir_imm_int(&b, 0x7fc12345);
               }
               val = nir_vec(&b, lanes, 4);
            }
            nir_def_replace(&tex->def, val);
         }
      }
   }
   CHECK(shadow_taps == 1 && raw_one_taps == 1 && raw_zero_taps == 1);

   /* A heap address depends on loads from the descriptor and the root. */
   do {
      optimize(s);
   } while (nir_shader_intrinsics_pass(s, resolve_load,
                                       nir_metadata_control_flow, &mem));
   nir_validate_shader(s, "evaluated gen5 shadow gather border");

   const bool is_fixed = c->tex_type != AGX_TEXTURE_TYPE_FLOAT;
   const float expected_border =
      ref_compare(c->func, c->ref, c->border, is_fixed) ? 1.0f : 0.0f;

   unsigned stores = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            for (unsigned i = 0; i < 4; ++i) {
               /* Interior lanes preserve the ordinary compare result. */
               const bool border = c->custom && (c->border_lanes & (1 << i));
               const float expected = border ? expected_border : ord_vals[i];
               const float got = nir_src_comp_as_float(intr->src[0], i);
               if (got != expected) {
                  fprintf(stderr,
                          "chip %u family %u type %u func %u ref %g border %g "
                          "bias %g bits %u lanes 0x%x: lane %u got %g want %g\n",
                          c->chip, c->family, c->tex_type, c->func, c->ref,
                          c->border, c->lod_bias, c->dest_bits, c->border_lanes,
                          i, got, expected);
                  abort();
               }
            }
            ++stores;
         }
      }
   }
   CHECK(stores == 1);
   /* The compare func is needed, once, if any lane takes the border. */
   CHECK(mem.heap_loads == (c->custom && c->border_lanes ? 1 : 0));

   ralloc_free(s);
   free(layout);
}

static void
check_opt_out(enum agx_chip chip, unsigned generation_override,
              bool gen5_shadow_gather_border)
{
   struct hk_descriptor_set_layout *layout =
      make_layout(chip, DESC_COMBINED_SET, generation_override);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   nir_shader *s = build_shadow_gather(DESC_COMBINED_SET, 0.5f, 32);

   CHECK(hk_nir_lower_descriptors(s, &vk_robustness_disabled, 1, layouts, false,
                                  false, 0, false, false, false, false, false,
                                  false, gen5_shadow_gather_border));
   nir_validate_shader(s, "opt-out shadow gather");

   unsigned tex_count = 0, if_count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev && prev->type == nir_cf_node_if)
            ++if_count;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               ++tex_count;
         }
      }
   }
   CHECK(tex_count == 1 && if_count == 0);

   ralloc_free(s);
   free(layout);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   /* Negative controls: disabled flag or non-Gen10 descriptors stay unlowered. */
   check_opt_out(AGX_CHIP_G17S, 0, false);
   check_opt_out(AGX_CHIP_G18G, 0, false);
   check_opt_out(AGX_CHIP_G17P, 9, true);

   const enum agx_chip chips[] = {
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   const enum desc_family families[] = {
      DESC_COMBINED_SET,
      DESC_SEPARATE_SET,
      DESC_COMBINED_BUFFER,
      DESC_SEPARATE_PUSH,
   };
   const enum agx_compare_func funcs[] = {
      AGX_COMPARE_FUNC_NEVER,
      AGX_COMPARE_FUNC_LESS,
      AGX_COMPARE_FUNC_EQUAL,
      AGX_COMPARE_FUNC_LEQUAL,
      AGX_COMPARE_FUNC_GREATER,
      AGX_COMPARE_FUNC_NOT_EQUAL,
      AGX_COMPARE_FUNC_GEQUAL,
      AGX_COMPARE_FUNC_ALWAYS,
   };

   const unsigned gather_lanes[] = {0x9, 0xc, 0x6, 0xf, 0x0};
   /* As floats, 0.3 and -0.7 put other values than LEQUAL (0) where a sampler
    * word has its compare func, unlike 0.0. */
   const float biases[] = {0.0f, 0.3f, -0.7f};

   unsigned cases = 0;

   /* 1. D16_UNORM, border 0.875: each compare op at references below, on and
    * above the border, on every descriptor family, with and without a LOD
    * bias, and lanes 0 and 3 of the gather on the border. */
   const float exact_refs[] = {0.0f, 0.875f, 1.0f};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned fam = 0; fam < ARRAY_SIZE(families); ++fam) {
         for (unsigned f = 0; f < ARRAY_SIZE(funcs); ++f) {
            for (unsigned r = 0; r < ARRAY_SIZE(exact_refs); ++r) {
               for (unsigned l = 0; l < ARRAY_SIZE(biases); ++l) {
                  evaluate_case(&(struct gather_case){
                     .chip = chips[c],
                     .family = families[fam],
                     .tex_type = AGX_TEXTURE_TYPE_UNORM,
                     .func = funcs[f],
                     .ref = exact_refs[r],
                     .border = 0.875f,
                     .custom = true,
                     .lod_bias = biases[l],
                     .dest_bits = 32,
                     .border_lanes = 0x9,
                  });
                  ++cases;
               }
            }
         }
      }
   }

   /* 2. Fixed-point depth (D16_UNORM -> AGX_TEXTURE_TYPE_UNORM) with Dref and
    * border inside and outside [0, 1] across all 8 compare ops and both M5 and
    * G18G chip families. */
   const float fixed_refs[] = {-0.5f, 0.0f, 0.5f, 1.0f, 1.25f, 1.5f};
   const float fixed_borders[] = {-0.25f, 0.0f, 0.25f, 0.75f, 1.0f, 1.5f};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned f = 0; f < ARRAY_SIZE(funcs); ++f) {
         for (unsigned r = 0; r < ARRAY_SIZE(fixed_refs); ++r) {
            for (unsigned b = 0; b < ARRAY_SIZE(fixed_borders); ++b) {
               evaluate_case(&(struct gather_case){
                  .chip = chips[c],
                  .family = families[(c + r + b) % ARRAY_SIZE(families)],
                  .tex_type = AGX_TEXTURE_TYPE_UNORM,
                  .func = funcs[f],
                  .ref = fixed_refs[r],
                  .border = fixed_borders[b],
                  .custom = true,
                  .lod_bias = biases[(f + r) % ARRAY_SIZE(biases)],
                  .dest_bits = 32,
                  .border_lanes = gather_lanes[b % ARRAY_SIZE(gather_lanes)],
               });
               ++cases;
            }
         }
      }
   }

   /* 3. Floating-point depth (D32_SFLOAT -> AGX_TEXTURE_TYPE_FLOAT) with
    * unclamped Dref/border, border NaN/Inf, interior NaN, and all 4 Vulkan
    * descriptor families on both G17S (M5) and G18G. */
   const float fp_refs[] = {-0.5f, 0.5f, 1.25f, 1.5f};
   const float fp_borders[] = {-0.25f, 0.25f, 1.25f, 1.5f, INFINITY, -INFINITY, NAN};
   for (unsigned f = 0; f < ARRAY_SIZE(funcs); ++f) {
      for (unsigned r = 0; r < ARRAY_SIZE(fp_refs); ++r) {
         for (unsigned b = 0; b < ARRAY_SIZE(fp_borders); ++b) {
            struct gather_case c = {
               .chip = AGX_CHIP_G17S,
               .family = families[(r + b) % ARRAY_SIZE(families)],
               .tex_type = AGX_TEXTURE_TYPE_FLOAT,
               .func = funcs[f],
               .ref = fp_refs[r],
               .border = fp_borders[b],
               .custom = true,
               .lod_bias = biases[(f + b) % ARRAY_SIZE(biases)],
               .dest_bits = 32,
               .border_lanes = 0xc,
            };
            evaluate_case(&c);
            c.chip = AGX_CHIP_G18G;
            c.family = families[(r + b + 1) % ARRAY_SIZE(families)];
            evaluate_case(&c);
            cases += 2;
         }
      }
   }

   /* 4. Mixed interior 0.0/1.0 edge values, non-custom border bypass, and
    * 16-bit (RelaxedPrecision) destination across all descriptor families. */
   for (unsigned fam = 0; fam < ARRAY_SIZE(families); ++fam) {
      const struct gather_case mixed[] = {
         {AGX_CHIP_G17S, families[fam], AGX_TEXTURE_TYPE_UNORM,
          AGX_COMPARE_FUNC_LEQUAL, 1.5f, 0.25f, true, 0.3f, 32, 0xc, true},
         {AGX_CHIP_G18G, families[fam], AGX_TEXTURE_TYPE_FLOAT,
          AGX_COMPARE_FUNC_EQUAL, 1.25f, 1.25f, true, 0.3f, 16, 0xc, true},
         {AGX_CHIP_G17S, families[fam], AGX_TEXTURE_TYPE_UNORM,
          AGX_COMPARE_FUNC_LESS, 0.5f, 0.75f, false, 0.3f, 32, 0xc, false},
         {AGX_CHIP_G18G, families[fam], AGX_TEXTURE_TYPE_FLOAT,
          AGX_COMPARE_FUNC_GREATER, 0.5f, 0.25f, false, 0.3f, 16, 0xc, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(mixed); ++i) {
         evaluate_case(&mixed[i]);
         ++cases;
      }
   }

   printf("PASS: %u Gen5/Gen10 custom-border shadow gather cases (M5 + G18G, "
          "combined/separate/descriptor-buffer/push)\n", cases);
   glsl_type_singleton_decref();
   return 0;
}
