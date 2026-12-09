/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */
#include "agx_state.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"

/*
 * gl_PointSize lowering. This runs late on a vertex shader. By this time, I/O
 * has been lowered, and transform feedback has been written. Point size will
 * thus only get consumed by the rasterizer, so we can clamp/replace. We do
 * this instead of the mesa/st lowerings to avoid the variant. I wouldn't mind
 * ripping this out some day...
 */

struct lower_psiz_state {
   bool lowered_any;
};

static bool
is_psiz_component0_store(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_output &&
          nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PSIZ &&
          nir_intrinsic_component(intr) == 0 &&
          (nir_intrinsic_write_mask(intr) & 1u) != 0;
}

static bool
pass(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_psiz_state *state = data;

   if (!is_psiz_component0_store(intr))
      return false;

   nir_def *src = intr->src[0].ssa;
   const unsigned bit_size = src->bit_size;
   if (bit_size != 16 && bit_size != 32 && bit_size != 64)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *scalar = src->num_components > 1 ? nir_channel(b, src, 0) : src;
   nir_def *size32 = bit_size == 32 ? scalar : nir_f2f32(b, scalar);

   /* The size we write must be clamped */
   nir_def *size = nir_fmax(b, size32, nir_imm_float(b, 1.0f));

   /* Override it if the API requires */
   nir_def *fixed_size = nir_load_fixed_point_size_agx(b);
   size = nir_bcsel(b, nir_fgt_imm(b, fixed_size, 0.0), fixed_size, size);

   if (bit_size != 32)
      size = nir_f2fN(b, size, bit_size);

   nir_def *out =
      src->num_components > 1 ? nir_vector_insert_imm(b, src, size, 0) : size;
   nir_src_rewrite(&intr->src[0], out);
   state->lowered_any = true;
   return true;
}

static nir_function_impl *
find_entrypoint(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_entrypoint)
         return impl;
   }
   return NULL;
}

static bool
cf_list_has_return(const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         const nir_instr *last =
            nir_block_last_instr(nir_cf_node_as_block(node));
         if (last && last->type == nir_instr_type_jump &&
             nir_instr_as_jump(last)->type == nir_jump_return)
            return true;
         break;
      }
      case nir_cf_node_if: {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_return(&nif->then_list) ||
             cf_list_has_return(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         const nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_has_return(&loop->body) ||
             cf_list_has_return(&loop->continue_list))
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static bool
entry_has_unconditional_psiz(nir_function_impl *entry)
{
   foreach_list_typed(nir_cf_node, node, node, &entry->body) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                is_psiz_component0_store(nir_instr_as_intrinsic(instr)))
               return true;
            if (instr->type == nir_instr_type_jump)
               return false;
         }
      } else if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_return(&nif->then_list) ||
             cf_list_has_return(&nif->else_list))
            return false;
      } else if (node->type == nir_cf_node_loop) {
         const nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_has_return(&loop->body) ||
             cf_list_has_return(&loop->continue_list))
            return false;
      }
   }
   return false;
}

static void
emit_fixed_point_size_store(nir_builder *b)
{
   nir_store_output(
      b, nir_load_fixed_point_size_agx(b), nir_imm_int(b, 0),
      .io_semantics.location = VARYING_SLOT_PSIZ, .io_semantics.num_slots = 1,
      .write_mask = nir_component_mask(1), .src_type = nir_type_float32);
}

bool
agx_nir_lower_point_size(nir_shader *nir, bool insert_write)
{
   if (!nir)
      return false;

   /* Lower existing point size writes */
   struct lower_psiz_state state = {0};
   nir_shader_intrinsics_pass(nir, pass, nir_metadata_control_flow, &state);
   if (state.lowered_any)
      nir->info.outputs_written |= VARYING_BIT_PSIZ;

   if (!insert_write)
      return state.lowered_any;

   nir_function_impl *entry = find_entrypoint(nir);
   if (!entry)
      return state.lowered_any;

   if (state.lowered_any) {
      if (entry_has_unconditional_psiz(entry))
         return true;

      /* Existing writes are conditional or preceded by an early return:
       * initialize gl_PointSize to the fixed API point size at entry so
       * untaken paths still export it when GL_PROGRAM_POINT_SIZE is off.
       */
      nir_block *last_block = nir_impl_last_block(entry);
      if (cf_list_has_return(&entry->body) ||
          !nir_block_ends_in_jump(last_block)) {
         nir_builder b = nir_builder_at(nir_before_impl(entry));
         emit_fixed_point_size_store(&b);
         nir->info.outputs_written |= VARYING_BIT_PSIZ;
         return nir_progress(true, entry, nir_metadata_control_flow);
      }
      return true;
   }

   /* If there's no existing point size write, insert one on every returning
    * path. This assumes there was a fixed point size set in the API. If not,
    * GL allows undefined behaviour, which we implement by writing garbage.
    */
   nir_builder b = nir_builder_create(entry);
   bool inserted = false;

   nir_foreach_block(block, entry) {
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_return) {
         b.cursor = nir_before_instr(last);
         emit_fixed_point_size_store(&b);
         inserted = true;
      }
   }

   nir_block *last_block = nir_impl_last_block(entry);
   if (!nir_block_ends_in_jump(last_block)) {
      b.cursor = nir_after_block(last_block);
      emit_fixed_point_size_store(&b);
      inserted = true;
   }

   if (!inserted)
      return false;

   nir->info.outputs_written |= VARYING_BIT_PSIZ;
   return nir_progress(true, entry, nir_metadata_control_flow);
}
