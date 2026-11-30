/* SPDX-License-Identifier: MIT */

#include "hk_nir_opt_ordered_tile_reduction.h"
#include "nir_builder.h"
#include "nir_control_flow.h"

enum {
   TILE_SIDE = 16,
   TILE_THREADS = TILE_SIDE * TILE_SIDE,
   SUBGROUP_WIDTH = 32,
   CHANNELS = 3,
   STAGES = 8,
   FIRST_STAGES = 3,
};

static const nir_op reduction_ops[CHANNELS] = {
   nir_op_umin,
   nir_op_umax,
   nir_op_iadd,
};

struct tile_reduction {
   nir_function_impl *impl;
   nir_variable *pairs, *sums;
   nir_intrinsic_instr *barriers[STAGES + 1];
   nir_intrinsic_instr *stores[STAGES][CHANNELS];
   nir_if *output;
};

static bool
plain_alu(const nir_alu_instr *alu)
{
   return !alu->no_signed_wrap && !alu->no_unsigned_wrap;
}

/* The opcodes eval_local() can evaluate. All of them are per-component. */
static bool
eval_alu_supported(nir_op op)
{
   switch (op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
      return true;
   default:
      return false;
   }
}

/* Evaluate only wrapping, integer expressions in the logical local IDs.
 * Both the recursion and the number of evaluated instructions are bounded.
 */
static bool
eval_local(nir_scalar scalar, unsigned id, unsigned depth, unsigned *budget,
           uint32_t *value)
{
   if (!depth || !*budget)
      return false;

   --*budget;
   const nir_def *def = scalar.def;
   if (def->bit_size != 32 && def->bit_size != 1)
      return false;

   if (nir_scalar_is_const(scalar)) {
      *value = nir_scalar_as_uint(scalar);
      return true;
   }

   if (nir_def_is_intrinsic(def)) {
      switch (nir_def_as_intrinsic(def)->intrinsic) {
      case nir_intrinsic_load_local_invocation_id:
         *value = scalar.comp == 0   ? id % TILE_SIDE
                  : scalar.comp == 1 ? id / TILE_SIDE
                                     : 0;
         return true;
      case nir_intrinsic_load_local_invocation_index:
         *value = id;
         return true;
      case nir_intrinsic_load_workgroup_size:
         *value = scalar.comp < 2 ? TILE_SIDE : 1;
         return true;
      default:
         return false;
      }
   }

   if (!nir_def_is_alu(def))
      return false;

   const nir_alu_instr *alu = nir_def_as_alu(def);
   if (!plain_alu(alu))
      return false;

   if (nir_op_is_vec(alu->op))
      return eval_local(nir_scalar_chase_alu_src(scalar, scalar.comp), id,
                        depth - 1, budget, value);

   /* Only per-component opcodes have sources that can be chased one scalar
    * at a time. Reject everything else, such as the ball_iequal2 a vector
    * all() guard lowers to, before walking its sources.
    */
   if (!eval_alu_supported(alu->op))
      return false;

   const unsigned inputs = nir_op_infos[alu->op].num_inputs;
   uint32_t x, y = 0;

   if (inputs < 1 || inputs > 2 ||
       !eval_local(nir_scalar_chase_alu_src(scalar, 0), id, depth - 1, budget,
                   &x) ||
       (inputs == 2 && !eval_local(nir_scalar_chase_alu_src(scalar, 1), id,
                                   depth - 1, budget, &y)))
      return false;

   switch (alu->op) {
   case nir_op_mov:
      *value = x;
      return true;
   case nir_op_iadd:
      *value = x + y;
      return true;
   case nir_op_isub:
      *value = x - y;
      return true;
   case nir_op_imul:
      *value = x * y;
      return true;
   case nir_op_ishl:
      *value = x << (y & 31);
      return def->bit_size == 32;
   case nir_op_ushr:
      *value = x >> (y & 31);
      return def->bit_size == 32;
   case nir_op_iand:
      *value = x & y;
      return true;
   case nir_op_ior:
      *value = x | y;
      return true;
   case nir_op_ixor:
      *value = x ^ y;
      return true;
   case nir_op_ieq:
      *value = x == y;
      return true;
   case nir_op_ine:
      *value = x != y;
      return true;
   case nir_op_ult:
      *value = x < y;
      return true;
   case nir_op_uge:
      *value = x >= y;
      return true;
   default:
      return false;
   }
}

static bool
eval(nir_def *def, unsigned id, uint32_t *value)
{
   unsigned budget = 64;
   return eval_local(nir_get_scalar(def, 0), id, 16, &budget, value);
}

static bool
match_guard(nir_if *nif, unsigned count, nir_if *previous)
{
   nir_def *guard = nif->condition.ssa;
   nir_def *then_guard = NULL, *else_guard = NULL;

   /* Some front ends express the final one-lane test as a phi from the
    * preceding two-lane phase. Evaluate only that immediate, structured phi.
    */
   if (nir_def_is_phi(guard)) {
      if (!previous || nir_def_block(guard) !=
                          nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node)))
         return false;

      nir_phi_instr *phi = nir_def_as_phi(guard);
      nir_foreach_phi_src(src, phi)
      {
         if (src->pred == nir_if_last_then_block(previous))
            then_guard = src->src.ssa;
         else if (src->pred == nir_if_last_else_block(previous))
            else_guard = src->src.ssa;
         else
            return false;
      }
      if (!then_guard || !else_guard)
         return false;
   }

   for (unsigned id = 0; id < TILE_THREADS; id++) {
      uint32_t value;
      nir_def *expr = guard;
      if (then_guard) {
         if (!eval(previous->condition.ssa, id, &value))
            return false;
         expr = value ? then_guard : else_guard;
      }
      if (!eval(expr, id, &value) || value != (id < count))
         return false;
   }

   return true;
}

/* The candidate uses two plain shared arrays: an interleaved pair and a
 * scalar, with a distinct location for every (channel, logical invocation).
 */
static bool
find_arrays(nir_shader *nir, struct tile_reduction *tile)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared)
   {
      if (!glsl_type_is_array(var->type) ||
          glsl_get_array_element(var->type) != glsl_uint_type() ||
          var->data.access || var->constant_initializer ||
          var->pointer_initializer)
         return false;

      const unsigned len = glsl_get_length(var->type);
      if (len == 2 * TILE_THREADS && !tile->pairs)
         tile->pairs = var;
      else if (len == TILE_THREADS && !tile->sums)
         tile->sums = var;
      else
         return false;
   }
   return tile->pairs && tile->sums;
}

static nir_deref_instr *
access_deref(nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_deref &&
       intr->intrinsic != nir_intrinsic_store_deref)
      return NULL;

   return nir_src_as_deref(intr->src[0]);
}

static bool
match_address(const struct tile_reduction *tile, nir_intrinsic_instr *intr,
              unsigned channel, unsigned count, unsigned delta)
{
   nir_deref_instr *deref = access_deref(intr);
   if (!deref || deref->deref_type != nir_deref_type_array ||
       deref->modes != nir_var_mem_shared || nir_intrinsic_access(intr) != 0 ||
       intr->num_components != 1 ||
       (intr->intrinsic == nir_intrinsic_store_deref &&
        (nir_intrinsic_write_mask(intr) != 1 ||
         intr->src[1].ssa->bit_size != 32)) ||
       (intr->intrinsic == nir_intrinsic_load_deref &&
        intr->def.bit_size != 32))
      return false;

   const bool paired = channel < 2;
   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   if (!parent || parent->deref_type != nir_deref_type_var ||
       parent->var != (paired ? tile->pairs : tile->sums))
      return false;

   for (unsigned id = 0; id < count; id++) {
      uint32_t index;
      const unsigned expected =
         paired ? 2 * (id + delta) + channel : id + delta;
      if (!eval(deref->arr.index.ssa, id, &index) || index != expected)
         return false;
   }

   return true;
}

/* Restrict effects outside the tree to per-invocation reads and the guarded
 * image stores. In particular, no pre-existing subgroup operations, atomics,
 * derivatives, pointer escapes from shared memory, calls or jumps survive.
 */
static bool
ordinary_instr(nir_instr *instr, bool output)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
      return true;

   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      if (!nir_deref_mode_may_be(deref, nir_var_mem_shared))
         return true;
      if (deref->modes != nir_var_mem_shared ||
          (deref->deref_type != nir_deref_type_var &&
           deref->deref_type != nir_deref_type_array))
         return false;

      nir_foreach_use_including_if(use, &deref->def)
      {
         if (nir_src_is_if(use))
            return false;
         nir_instr *user = nir_src_use_instr(use);
         if (user->type == nir_instr_type_deref) {
            nir_deref_instr *child = nir_instr_as_deref(user);
            if (child->modes != nir_var_mem_shared || use != &child->parent)
               return false;
         } else if (user->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
            if (!access_deref(intr) || use != &intr->src[0])
               return false;
         } else {
            return false;
         }
      }
      return true;
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      return !output && tex->op == nir_texop_txf && !tex->is_sparse;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_workgroup_size:
         return intr->def.bit_size == 32;
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_base_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_load_vulkan_descriptor:
         return true;
      case nir_intrinsic_load_deref: {
         nir_deref_instr *deref = access_deref(intr);
         return deref &&
                (deref->modes == nir_var_mem_ubo ||
                 deref->modes == nir_var_mem_push_const) &&
                !(nir_intrinsic_access(intr) &
                  (ACCESS_VOLATILE | ACCESS_COHERENT));
      }
      case nir_intrinsic_image_deref_store:
         return output && !(nir_intrinsic_access(intr) &
                            (ACCESS_VOLATILE | ACCESS_COHERENT));
      default:
         return false;
      }
   }

   default:
      return false;
   }
}

/* Reconstruct the final private value on every path through the input
 * region. On validation, any non-null definition denotes an initialized
 * channel. Repeat with a builder to replace the stores with SSA joins.
 */
static bool
input_values(const struct tile_reduction *tile, struct exec_list *region,
             nir_intrinsic_instr *stop, nir_def *values[CHANNELS],
             unsigned depth, nir_builder *b)
{
   if (!depth)
      return false;

   foreach_list_typed(nir_cf_node, node, node, region)
   {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_def *left[CHANNELS], *right[CHANNELS];
         memcpy(left, values, sizeof(left));
         memcpy(right, values, sizeof(right));
         if (!input_values(tile, &nif->then_list, NULL, left, depth - 1, b) ||
             !input_values(tile, &nif->else_list, NULL, right, depth - 1, b))
            return false;

         if (b)
            b->cursor = nir_after_cf_node(node);
         for (unsigned c = 0; c < CHANNELS; c++) {
            if ((left[c] == NULL) != (right[c] == NULL))
               return false;
            values[c] = b && left[c] != right[c]
                           ? nir_if_phi(b, left[c], right[c])
                           : left[c];
         }
         continue;
      }

      if (node->type != nir_cf_node_block)
         return false;

      nir_foreach_instr_safe(instr, nir_cf_node_as_block(node))
      {
         if (stop && instr == &stop->instr)
            return true;

         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_deref_instr *deref = access_deref(intr);
            if (intr->intrinsic == nir_intrinsic_store_deref && deref &&
                deref->modes == nir_var_mem_shared) {
               unsigned c;
               for (c = 0; c < CHANNELS; c++) {
                  if (match_address(tile, intr, c, TILE_THREADS, 0))
                     break;
               }
               if (c == CHANNELS)
                  return false;
               values[c] = intr->src[1].ssa;
               if (b)
                  nir_instr_remove_v(instr);
               continue;
            }
         }

         if (!ordinary_instr(instr, false))
            return false;
      }
   }

   return !stop;
}

static bool
single_block(struct exec_list *region)
{
   return exec_list_get_head(region) == exec_list_get_tail(region);
}

static bool
def_used_once(nir_def *def)
{
   return list_is_singular(&def->uses);
}

static bool
match_phase(const struct tile_reduction *tile, nir_if *nif, unsigned span,
            nir_intrinsic_instr *stores[CHANNELS])
{
   if (!match_guard(nif, span, NULL) || !single_block(&nif->then_list) ||
       !single_block(&nif->else_list))
      return false;

   nir_block *block = nir_if_last_then_block(nif);
   unsigned loads = 0;
   nir_foreach_instr(instr, nir_if_last_else_block(nif))
   {
      if (instr->type != nir_instr_type_load_const)
         return false;
   }
   nir_foreach_instr(instr, block)
   {
      if (instr->type != nir_instr_type_intrinsic) {
         if (!ordinary_instr(instr, false) || instr->type == nir_instr_type_tex)
            return false;
         continue;
      }

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_deref) {
         loads++;
         continue;
      }
      if (intr->intrinsic != nir_intrinsic_store_deref)
         return false;

      unsigned c;
      for (c = 0; c < CHANNELS; c++) {
         if (match_address(tile, intr, c, span, 0))
            break;
      }
      if (c == CHANNELS || stores[c])
         return false;

      nir_def *result = intr->src[1].ssa;
      if (!nir_def_is_alu(result) || nir_def_block(result) != block ||
          !def_used_once(result))
         return false;

      nir_alu_instr *alu = nir_def_as_alu(result);
      if (alu->op != reduction_ops[c] || !plain_alu(alu))
         return false;

      for (unsigned rhs = 0; rhs < 2; rhs++) {
         nir_def *operand = alu->src[rhs].src.ssa;
         if (alu->src[rhs].swizzle[0] != 0 || !nir_def_is_intrinsic(operand) ||
             nir_def_block(operand) != block || !def_used_once(operand))
            return false;
         nir_intrinsic_instr *load = nir_def_as_intrinsic(operand);
         if (load->intrinsic != nir_intrinsic_load_deref ||
             !match_address(tile, load, c, span, rhs ? span : 0))
            return false;
      }

      stores[c] = intr;
   }

   return loads == 2 * CHANNELS && stores[0] && stores[1] && stores[2];
}

static int
output_channel(const struct tile_reduction *tile, nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return -1;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return -1;

   for (unsigned c = 0; c < CHANNELS; c++) {
      if (match_address(tile, intr, c, 1, 0))
         return c;
   }
   return -1;
}

static bool
match_output(const struct tile_reduction *tile, nir_if *previous)
{
   nir_if *nif = tile->output;
   if (!match_guard(nif, 1, previous) || !single_block(&nif->then_list) ||
       !single_block(&nif->else_list) ||
       !exec_list_is_empty(&nir_if_last_else_block(nif)->instr_list))
      return false;

   unsigned reads = 0, writes = 0;
   nir_foreach_instr(instr, nir_if_last_then_block(nif))
   {
      int c = output_channel(tile, instr);
      if (c >= 0)
         reads |= 1u << c;
      else if (!ordinary_instr(instr, true))
         return false;
      else if (instr->type == nir_instr_type_intrinsic &&
               nir_instr_as_intrinsic(instr)->intrinsic ==
                  nir_intrinsic_image_deref_store)
         writes++;
   }

   /* Output remains in logical invocation zero with the original image
    * coordinates, descriptors, write order and downstream FP operations.
    */
   return reads == BITFIELD_MASK(CHANNELS) && writes > 0;
}

static bool
match(struct tile_reduction *tile)
{
   nir_intrinsic_instr *barriers[STAGES + 1];
   unsigned nbarriers = 0, ninstr = 0, nblocks = 0;
   nir_foreach_block(block, tile->impl)
   {
      if (++nblocks > 96)
         return false;
      nir_foreach_instr(instr, block)
      {
         if (++ninstr > 768)
            return false;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_barrier) {
            if (nbarriers == STAGES + 1)
               return false;
            barriers[nbarriers++] = nir_instr_as_intrinsic(instr);
         }
      }
   }
   if (nbarriers != STAGES + 1)
      return false;

   nir_if *previous = NULL;
   for (unsigned i = 0; i <= STAGES; i++) {
      nir_intrinsic_instr *barrier = barriers[i];
      nir_block *block = barrier->instr.block;
      if (block->cf_node.parent != &tile->impl->cf_node ||
          nir_intrinsic_execution_scope(barrier) != SCOPE_WORKGROUP ||
          nir_intrinsic_memory_scope(barrier) != SCOPE_WORKGROUP ||
          nir_intrinsic_memory_semantics(barrier) != NIR_MEMORY_ACQ_REL ||
          nir_intrinsic_memory_modes(barrier) != nir_var_mem_shared)
         return false;

      /* The first block can contain the end of the input region. Everything
       * between subsequent phases, including their predicates, is pure.
       */
      bool check_pure = i != 0;
      nir_foreach_instr(instr, block)
      {
         if (instr == &barrier->instr) {
            check_pure = true;
            continue;
         }
         if (!check_pure)
            continue;
         if (instr->type != nir_instr_type_load_const &&
             instr->type != nir_instr_type_alu &&
             instr->type != nir_instr_type_phi)
            return false;
      }

      nir_cf_node *node = nir_cf_node_next(&block->cf_node);
      if (!node || node->type != nir_cf_node_if)
         return false;

      nir_if *nif = nir_cf_node_as_if(node);
      node = nir_cf_node_next(node);
      if (!node || node->type != nir_cf_node_block)
         return false;

      if (i < STAGES && node != &barriers[i + 1]->instr.block->cf_node)
         return false;

      tile->barriers[i] = barrier;
      if (i == STAGES) {
         /* No code can execute after the guarded output region. */
         for (; node; node = nir_cf_node_next(node)) {
            if (node->type != nir_cf_node_block ||
                !exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list))
               return false;
         }
         tile->output = nif;
         break;
      }

      if (!match_phase(tile, nif, TILE_THREADS >> (i + 1), tile->stores[i]))
         return false;
      previous = nif;
   }

   nir_def *values[CHANNELS] = {0};
   return match_output(tile, previous) &&
          input_values(tile, &tile->impl->body, barriers[0], values, 8, NULL) &&
          values[0] && values[1] && values[2];
}

static void
remap_local_ids(nir_builder *b, nir_def *logical, nir_def *local)
{
   nir_foreach_block(block, b->impl)
   {
      nir_foreach_instr_safe(instr, block)
      {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b->cursor = nir_before_instr(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_local_invocation_id:
            nir_def_replace(&intr->def, local);
            break;
         case nir_intrinsic_load_local_invocation_index:
            nir_def_replace(&intr->def, logical);
            break;
         case nir_intrinsic_load_workgroup_size:
            nir_def_replace(&intr->def,
                            nir_imm_ivec3(b, TILE_SIDE, TILE_SIDE, 1));
            break;
         case nir_intrinsic_load_global_invocation_id: {
            nir_def *group = nir_iadd(b, nir_load_workgroup_id(b),
                                      nir_load_base_workgroup_id(b, 32));
            nir_def *size = nir_imm_ivec3(b, TILE_SIDE, TILE_SIDE, 1);
            nir_def_replace(&intr->def,
                            nir_iadd(b, nir_imul(b, group, size), local));
            break;
         }
         default:
            break;
         }
      }
   }
}

static void
shuffle_step(nir_builder *b, nir_def *values[CHANNELS], unsigned distance)
{
   for (unsigned c = 0; c < CHANNELS; c++) {
      nir_def *other = nir_shuffle_xor(b, values[c], nir_imm_int(b, distance));

      /* The original tree always uses the lower logical lane as src0.
       * After this step only lanes with this bit clear can feed the root.
       */
      values[c] = nir_build_alu2(b, reduction_ops[c], values[c], other);
   }
}

static void
emit_reduction(nir_shader *nir, const struct tile_reduction *tile)
{
   nir_builder b = nir_builder_at(nir_before_impl(tile->impl));
   nir_def *values[CHANNELS] = {0};
   ASSERTED bool valid =
      input_values(tile, &tile->impl->body, tile->barriers[0], values, 8, &b);
   assert(valid);

   b.cursor = nir_before_impl(tile->impl);
   nir_def *group = nir_load_subgroup_id(&b);
   nir_def *lane = nir_load_subgroup_invocation(&b);

   /* Keep four adjacent x coordinates per input stripe. Each successive
    * XOR (16, 8, 4) flips logical index bit 7, 6, 5, respectively.
    */
   nir_def *residue =
      nir_ior(&b, nir_ishl_imm(&b, group, 2), nir_iand_imm(&b, lane, 3));
   nir_def *logical =
      nir_ior(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 2), 5), residue);
   nir_def *local = nir_vec3(&b, nir_iand_imm(&b, logical, TILE_SIDE - 1),
                             nir_ushr_imm(&b, logical, 4), nir_imm_int(&b, 0));

   b.cursor = nir_before_instr(&tile->barriers[0]->instr);
   for (unsigned i = 0; i < FIRST_STAGES; i++)
      shuffle_step(&b, values, (SUBGROUP_WIDTH / 2) >> i);

   const struct glsl_type *word3 = glsl_vector_type(GLSL_TYPE_UINT, CHANNELS);
   nir_variable *partials = nir_variable_create(
      nir, nir_var_mem_shared, glsl_array_type(word3, SUBGROUP_WIDTH, 0),
      "reduction_partials");

   nir_push_if(&b, nir_ult_imm(&b, lane, 4));
   nir_deref_instr *dst =
      nir_build_deref_array(&b, nir_build_deref_var(&b, partials), residue);
   nir_store_deref(&b, dst, nir_vec(&b, values, CHANNELS),
                   BITFIELD_MASK(CHANNELS));
   nir_pop_if(&b, NULL);

   /* Reuse the first full-workgroup ACQ_REL barrier. Each residue has
    * exactly one writer and all 32 residues are ready when subgroup zero
    * loads them. Its XORs (16, 8, 4, 2, 1) finish the same ordered tree.
    */
   b.cursor = nir_before_cf_node(&tile->output->cf_node);
   nir_if *subgroup_zero = nir_push_if(&b, nir_ieq_imm(&b, group, 0));
   nir_deref_instr *src =
      nir_build_deref_array(&b, nir_build_deref_var(&b, partials), lane);
   nir_def *packed = nir_load_deref(&b, src);
   for (unsigned c = 0; c < CHANNELS; c++)
      values[c] = nir_channel(&b, packed, c);
   for (unsigned i = FIRST_STAGES; i < STAGES; i++)
      shuffle_step(&b, values, (SUBGROUP_WIDTH / 2) >> (i - FIRST_STAGES));

   nir_def *writer = nir_ieq_imm(&b, lane, 0);
   nir_foreach_instr_safe(instr, nir_if_last_then_block(tile->output))
   {
      int c = output_channel(tile, instr);
      if (c >= 0)
         nir_def_replace(nir_instr_def(instr), values[c]);
   }

   nir_cf_list output;
   nir_cf_extract(&output, nir_before_cf_node(&tile->output->cf_node),
                  nir_after_cf_node(&tile->output->cf_node));
   nir_src_rewrite(&tile->output->condition, writer);
   nir_cf_reinsert(&output,
                   nir_after_block(nir_if_last_then_block(subgroup_zero)));

   for (unsigned i = 0; i < STAGES; i++) {
      for (unsigned c = 0; c < CHANNELS; c++) {
         nir_intrinsic_instr *store = tile->stores[i][c];
         nir_alu_instr *alu = nir_def_as_alu(store->src[1].ssa);
         nir_instr *low = nir_def_instr(alu->src[0].src.ssa);
         nir_instr *high = nir_def_instr(alu->src[1].src.ssa);
         nir_instr_remove_v(&store->instr);
         nir_instr_remove_v(&alu->instr);
         nir_instr_remove_v(low);
         nir_instr_remove_v(high);
      }
      nir_instr_remove_v(&tile->barriers[i + 1]->instr);
   }

   /* The actual launch is 32x8x1, giving every hardware subgroup 32 lanes.
    * Shader-visible IDs and size have already been translated to 16x16x1.
    */
   remap_local_ids(&b, logical, local);
   nir->info.workgroup_size[0] = SUBGROUP_WIDTH;
   nir->info.workgroup_size[1] = TILE_THREADS / SUBGROUP_WIDTH;
}

bool
hk_nir_opt_ordered_tile_reduction(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal ||
       nir->info.workgroup_size_variable ||
       nir->info.shared_memory_explicit_layout ||
       nir->info.zero_initialize_shared_memory || nir->info.derivative_group ||
       nir->info.workgroup_size[0] != TILE_SIDE ||
       nir->info.workgroup_size[1] != TILE_SIDE ||
       nir->info.workgroup_size[2] != 1 ||
       nir->info.api_subgroup_size != SUBGROUP_WIDTH ||
       nir->info.min_subgroup_size != SUBGROUP_WIDTH ||
       nir->info.max_subgroup_size != SUBGROUP_WIDTH)
      return false;

   if (exec_list_get_head(&nir->functions) !=
       exec_list_get_tail(&nir->functions))
      return false;

   struct tile_reduction tile = {.impl = nir_shader_get_entrypoint(nir)};
   if (!tile.impl || !tile.impl->structured || tile.impl->preamble ||
       !find_arrays(nir, &tile) || !match(&tile))
      return false;

   emit_reduction(nir, &tile);
   nir_progress(true, tile.impl, nir_metadata_none);
   nir_opt_dce(nir);
   nir_opt_dead_cf(nir);
   nir_remove_dead_variables(nir, nir_var_mem_shared, NULL);
   nir_shader_gather_info(nir, tile.impl);
   return true;
}
