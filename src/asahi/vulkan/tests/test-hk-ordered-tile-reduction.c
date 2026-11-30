/* SPDX-License-Identifier: MIT */

#include "hk_nir_opt_ordered_tile_reduction.h"
#include "nir_builder.h"
#include "nir_constant_expressions.h"
#include "nir_serialize.h"
#include "util/blob.h"

enum variant {
   GOOD,
   MISSING_INPUT,
   CROSS_LANE_INPUT_STORE,
   CROSS_LANE_INPUT_LOAD,
   WRONG_STAGE_GUARD,
   WRONG_STAGE_PARTNER,
   REVERSED_OPERANDS,
   WRONG_OPERATOR,
   EXTRA_TREE_LOAD,
   EXTRA_BARRIER_MODE,
   MISSING_BARRIER,
   EXTRA_OUTPUT_WRITER,
   SUBGROUP_OBSERVATION,
   VOLATILE_SHARED,
   EXPLICIT_LAYOUT,
   ZERO_INITIALIZED,
   VECTOR_STAGE_GUARD,
   WRONG_SUBGROUP_SIZE,
};

static nir_deref_instr *
slot(nir_builder *b, nir_variable *arrays[2], unsigned c, nir_def *id)
{
   if (c < 2)
      id = nir_iadd_imm(b, nir_ishl_imm(b, id, 1), c);

   return nir_build_deref_array(b, nir_build_deref_var(b, arrays[c == 2]), id);
}

static void
barrier(nir_builder *b, nir_variable_mode modes)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = modes);
}

static nir_shader *
fixture(enum variant v)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "ordered 256-invocation reduction");
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   nir->info.workgroup_size[0] = nir->info.workgroup_size[1] = 16;
   nir->info.workgroup_size[2] = 1;
   nir->info.min_subgroup_size = nir->info.max_subgroup_size =
      v == WRONG_SUBGROUP_SIZE ? 16 : 32;
   nir->info.api_subgroup_size = v == WRONG_SUBGROUP_SIZE ? 16 : 32;
   nir->info.shared_memory_explicit_layout = v == EXPLICIT_LAYOUT;
   nir->info.zero_initialize_shared_memory = v == ZERO_INITIALIZED;

   nir_variable *arrays[2] = {
      nir_variable_create(nir, nir_var_mem_shared,
                          glsl_array_type(glsl_uint_type(), 512, 0), "pair"),
      nir_variable_create(nir, nir_var_mem_shared,
                          glsl_array_type(glsl_uint_type(), 256, 0), "sum"),
   };

   nir_def *logical = nir_load_local_invocation_index(&b);
   nir_def *local = nir_load_local_invocation_id(&b);
   nir_def *global = nir_load_global_invocation_id(&b, 32);
   nir_def *size = nir_load_workgroup_size(&b);
   nir_def *width = nir_channel(&b, size, 0);
   nir_def *word = nir_ixor(&b, nir_channel(&b, global, 0), width);
   nir_def *group = nir_load_workgroup_id(&b);
   nir_def *seed = nir_channel(&b, group, 2);
   nir_def *raw = nir_ieq_imm(&b, nir_channel(&b, group, 0), 0);
   word = nir_bcsel(&b, raw, seed, nir_iadd(&b, word, seed));
   if (v == SUBGROUP_OBSERVATION)
      word = nir_iadd(&b, word, nir_load_subgroup_invocation(&b));
   if (v == CROSS_LANE_INPUT_LOAD) {
      nir_def *adjacent = nir_ixor(&b, logical, nir_imm_int(&b, 1));
      word =
         nir_ixor(&b, word, nir_load_deref(&b, slot(&b, arrays, 2, adjacent)));
   }

   nir_push_if(&b, nir_ult_imm(&b, nir_channel(&b, local, 0), 13));
   for (unsigned c = 0; c < 3; c++) {
      nir_def *id = c == 1 && v == CROSS_LANE_INPUT_STORE
                       ? nir_ixor(&b, logical, nir_imm_int(&b, 1))
                       : logical;
      nir_deref_instr *dst = slot(&b, arrays, c, id);
      nir_store_deref_with_access(&b, dst, word, 1,
                                  v == VOLATILE_SHARED ? ACCESS_VOLATILE : 0);
   }

   /* Exercise a nested overwrite of a previously initialized channel. */
   nir_push_if(&b, nir_ieq_imm(&b, nir_channel(&b, global, 1), 17));
   nir_store_deref(&b, slot(&b, arrays, 2, logical), logical, 1);
   nir_pop_if(&b, NULL);
   nir_push_else(&b, NULL);
   for (unsigned c = 0; c < (v == MISSING_INPUT ? 2 : 3); c++)
      nir_store_deref(&b, slot(&b, arrays, c, logical),
                      c < 2 ? seed : nir_imm_int(&b, c), 1);
   nir_pop_if(&b, NULL);
   barrier(&b, nir_var_mem_shared);

   static const nir_op ops[3] = {nir_op_umin, nir_op_umax, nir_op_iadd};
   for (unsigned span = 128; span; span >>= 1) {
      unsigned limit = v == WRONG_STAGE_GUARD && span == 8 ? 9 : span;
      nir_def *guard = nir_ult_imm(&b, logical, limit);
      /* The same stage guard written as a vector all(), which lowers to
       * ball_iequal2: the pass must decline it without walking the vector
       * sources one scalar at a time.
       */
      if (v == VECTOR_STAGE_GUARD && span == 8)
         guard = nir_ball_iequal(&b,
                                 nir_vec2(&b, nir_ushr_imm(&b, logical, 3),
                                          nir_imm_int(&b, 0)),
                                 nir_imm_ivec2(&b, 0, 0));
      nir_push_if(&b, guard);
      for (unsigned c = 0; c < 3; c++) {
         unsigned distance = v == WRONG_STAGE_PARTNER && span == 8 ? 16 : span;
         nir_def *high_id = nir_iadd_imm(&b, logical, distance);
         nir_def *low = nir_load_deref(&b, slot(&b, arrays, c, logical));
         nir_def *high = nir_load_deref(&b, slot(&b, arrays, c, high_id));
         if (v == EXTRA_TREE_LOAD && span == 4 && c == 0)
            nir_load_deref(&b, slot(&b, arrays, c, logical));
         nir_op op = v == WRONG_OPERATOR && span == 4 ? nir_op_ixor : ops[c];
         nir_def *result = v == REVERSED_OPERANDS && span == 2
                              ? nir_build_alu2(&b, op, high, low)
                              : nir_build_alu2(&b, op, low, high);
         nir_store_deref(&b, slot(&b, arrays, c, logical), result, 1);
      }
      nir_pop_if(&b, NULL);

      if (v != MISSING_BARRIER || span != 4)
         barrier(&b, v == EXTRA_BARRIER_MODE && span == 8
                        ? nir_var_mem_shared | nir_var_image
                        : nir_var_mem_shared);
   }

   nir_push_if(&b, nir_ult_imm(&b, logical, v == EXTRA_OUTPUT_WRITER ? 2 : 1));
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *a = nir_load_deref(&b, slot(&b, arrays, 0, zero));
   nir_def *d = nir_load_deref(&b, slot(&b, arrays, 1, zero));
   nir_def *sum = nir_load_deref(&b, slot(&b, arrays, 2, zero));
   nir_def *coord = nir_vec4(&b, nir_channel(&b, global, 0),
                             nir_channel(&b, global, 1), zero, zero);
   /* Treat the matched words as float data only downstream of the tree. */
   b.fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
   nir_def *first = nir_fadd(&b, a, nir_imm_float(&b, -0.0f));
   nir_def *second = nir_fadd(&b, d, first);
   nir_def *out = nir_vec4(&b, first, second, sum, zero);
   const struct glsl_type *image_type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
   nir_variable *image =
      nir_variable_create(nir, nir_var_image, image_type, "output");
   nir_image_deref_store(&b, &nir_build_deref_var(&b, image)->def, coord, zero,
                         out, zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
                         .src_type = nir_type_float32);
   nir_pop_if(&b, NULL);
   return nir;
}

static bool
check_lowered(nir_shader *nir)
{
   unsigned shuffle[32] = {0};
   unsigned barriers = 0, loads = 0, stores = 0, floats = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir))
   {
      nir_foreach_instr(instr, block)
      {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fadd) {
               if (alu->fp_math_ctrl !=
                   (nir_fp_exact | nir_fp_preserve_sz_inf_nan))
                  return false;
               floats++;
            }
         }

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_barrier:
            barriers++;
            break;
         case nir_intrinsic_shuffle_xor: {
            if (!nir_src_is_const(intr->src[1]))
               return false;
            unsigned distance = nir_src_as_uint(intr->src[1]);
            if (distance >= ARRAY_SIZE(shuffle))
               return false;
            shuffle[distance]++;
            break;
         }
         case nir_intrinsic_load_local_invocation_id:
         case nir_intrinsic_load_local_invocation_index:
         case nir_intrinsic_load_global_invocation_id:
         case nir_intrinsic_load_workgroup_size:
            return false;
         case nir_intrinsic_load_deref:
         case nir_intrinsic_store_deref: {
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (deref && deref->modes == nir_var_mem_shared) {
               if (intr->num_components != 3)
                  return false;
               if (intr->intrinsic == nir_intrinsic_load_deref)
                  loads++;
               else
                  stores++;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   return nir->info.workgroup_size[0] == 32 &&
          nir->info.workgroup_size[1] == 8 &&
          nir->info.workgroup_size[2] == 1 && floats == 2 && barriers == 1 &&
          loads == 1 && stores == 1 && shuffle[16] == 6 && shuffle[8] == 6 &&
          shuffle[4] == 6 && shuffle[2] == 3 && shuffle[1] == 3;
}

/* Evaluate the fixture's structured NIR in lockstep. Shared loads must have
 * a writer and a shuffle must find its source in the current execution mask.
 */
enum { LANES = 256 };

struct result {
   uint32_t coord[2], word[4];
   unsigned writers;
};

struct interpreter {
   nir_shader *nir;
   const uint32_t *group, *base;
   nir_variable *array[2];
   nir_const_value (*ssa)[LANES][4];
   nir_block *pred[LANES];
   uint32_t shared[2][512][3];
   bool written[2][512];
   struct result *out;
};

static void
interpret_instr(struct interpreter *vm, nir_instr *instr,
                const bool active[LANES], unsigned l)
{
   nir_def *def = nir_instr_def(instr);
   nir_const_value *dest = def ? vm->ssa[def->index][l] : NULL;
   switch (instr->type) {
   case nir_instr_type_load_const:
      memcpy(dest, nir_instr_as_load_const(instr)->value,
             def->num_components * sizeof(*dest));
      return;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_const_value vals[NIR_MAX_VEC_COMPONENTS][4];
      nir_const_value *args[NIR_MAX_VEC_COMPONENTS];
      for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; s++) {
         nir_def *src = alu->src[s].src.ssa;
         args[s] = vals[s];
         for (unsigned i = 0; i < nir_ssa_alu_instr_src_components(alu, s); i++)
            vals[s][i] = vm->ssa[src->index][l][alu->src[s].swizzle[i]];
      }
      nir_component_mask_t poison = 0;
      nir_eval_const_opcode(alu->op, dest, &poison, def->num_components,
                            def->bit_size, args,
                            vm->nir->info.float_controls_execution_mode);
      if (poison)
         abort();
      return;
   }
   case nir_instr_type_phi: {
      nir_foreach_phi_src(src, nir_instr_as_phi(instr))
      {
         if (src->pred == vm->pred[l]) {
            memcpy(dest, vm->ssa[src->src.ssa->index][l],
                   def->num_components * sizeof(*dest));
            return;
         }
      }
      abort();
   }
   case nir_instr_type_deref:
      return;
   case nir_instr_type_intrinsic:
      break;
   default:
      abort();
   }

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   uint32_t local[] = {l % vm->nir->info.workgroup_size[0],
                       l / vm->nir->info.workgroup_size[0], 0};
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
      return;
   case nir_intrinsic_load_local_invocation_index:
      dest[0].u32 = l;
      return;
   case nir_intrinsic_load_subgroup_invocation:
      dest[0].u32 = l % 32;
      return;
   case nir_intrinsic_load_subgroup_id:
      dest[0].u32 = l / 32;
      return;
   case nir_intrinsic_load_workgroup_size:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_base_workgroup_id:
      for (unsigned i = 0; i < 3; i++) {
         uint32_t size = vm->nir->info.workgroup_size[i];
         switch (intr->intrinsic) {
         case nir_intrinsic_load_workgroup_size:
            dest[i].u32 = size;
            break;
         case nir_intrinsic_load_local_invocation_id:
            dest[i].u32 = local[i];
            break;
         case nir_intrinsic_load_global_invocation_id:
            dest[i].u32 = (vm->group[i] + vm->base[i]) * size + local[i];
            break;
         case nir_intrinsic_load_workgroup_id:
            dest[i].u32 = vm->group[i];
            break;
         case nir_intrinsic_load_base_workgroup_id:
            dest[i].u32 = vm->base[i];
            break;
         default:
            abort();
         }
      }
      return;
   case nir_intrinsic_shuffle_xor: {
      unsigned partner = l ^ vm->ssa[intr->src[1].ssa->index][l][0].u32;
      if (partner / 32 != l / 32 || !active[partner])
         abort();
      dest[0] = vm->ssa[intr->src[0].ssa->index][partner][0];
      return;
   }
   case nir_intrinsic_store_deref:
   case nir_intrinsic_load_deref: {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      unsigned a = nir_deref_instr_get_variable(deref) == vm->array[1];
      if (nir_deref_instr_get_variable(deref) != vm->array[a])
         abort();
      unsigned idx = vm->ssa[deref->arr.index.ssa->index][l][0].u32;
      if (idx >= glsl_get_length(vm->array[a]->type))
         abort();
      if (intr->intrinsic == nir_intrinsic_store_deref) {
         nir_const_value *value = vm->ssa[intr->src[1].ssa->index][l];
         for (unsigned c = 0; c < intr->num_components; c++)
            vm->shared[a][idx][c] = value[c].u32;
         vm->written[a][idx] = true;
      } else {
         if (!vm->written[a][idx])
            abort();
         for (unsigned c = 0; c < intr->num_components; c++)
            dest[c].u32 = vm->shared[a][idx][c];
      }
      return;
   }
   case nir_intrinsic_image_deref_store: {
      nir_const_value *coord = vm->ssa[intr->src[1].ssa->index][l];
      nir_const_value *value = vm->ssa[intr->src[3].ssa->index][l];
      vm->out->writers++;
      for (unsigned c = 0; c < 2; c++)
         vm->out->coord[c] = coord[c].u32;
      for (unsigned c = 0; c < 4; c++)
         vm->out->word[c] = value[c].u32;
      return;
   }
   default:
      abort();
   }
}

static void
interpret_list(struct interpreter *vm, struct exec_list *list,
               const bool active[LANES])
{
   foreach_list_typed(nir_cf_node, node, node, list)
   {
      if (node->type == nir_cf_node_if) {
         nir_if *branch = nir_cf_node_as_if(node);
         bool left[LANES], right[LANES];
         for (unsigned l = 0; l < LANES; l++) {
            bool test = vm->ssa[branch->condition.ssa->index][l][0].b;
            left[l] = active[l] && test;
            right[l] = active[l] && !test;
         }
         interpret_list(vm, &branch->then_list, left);
         interpret_list(vm, &branch->else_list, right);
         continue;
      }

      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block)
      {
         for (unsigned l = 0; l < LANES; l++) {
            if (active[l])
               interpret_instr(vm, instr, active, l);
         }
      }
      for (unsigned l = 0; l < LANES; l++) {
         if (active[l])
            vm->pred[l] = block;
      }
   }
}

static struct result
interpret(nir_shader *nir, const uint32_t group[3], const uint32_t base[3])
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);

   struct result out = {0};
   struct interpreter vm = {
      .nir = nir, .group = group, .base = base, .out = &out};
   unsigned n = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) vm.array[n++] =
      var;

   vm.ssa = calloc(impl->ssa_alloc, sizeof(*vm.ssa));
   if (!vm.ssa)
      abort();
   bool active[LANES];
   memset(active, 1, sizeof(active));
   interpret_list(&vm, &impl->body, active);
   free(vm.ssa);
   return out;
}

static bool
compare_outputs(nir_shader *before, nir_shader *after)
{
   static const uint32_t words[] = {
      0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x3f800000,
      0xbf800000, 0x7f800000, 0xff800000, 0x7fc12345, 0x7fa12345,
      0xffc12345, 0x7f7fffff, UINT32_MAX,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(words); i++) {
      for (unsigned j = 0; j < 4; j++) {
         const uint32_t group[] = {j & 1 ? UINT32_MAX - 17 : 0, j / 2,
                                   words[i]};
         const uint32_t base[] = {j, 1, 0};
         struct result stock = interpret(before, group, base);
         struct result lowered = interpret(after, group, base);
         if (stock.writers != 1 || lowered.writers != 1 ||
             memcmp(stock.coord, lowered.coord, sizeof(stock.coord)) ||
             memcmp(stock.word, lowered.word, sizeof(stock.word)))
            return false;
      }
   }
   return true;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   bool ok = true;

   for (enum variant v = GOOD; v <= WRONG_SUBGROUP_SIZE; v++) {
      nir_shader *nir = fixture(v);
      nir_validate_shader(nir, "before tile reduction");
      struct blob before, after;
      blob_init(&before);
      blob_init(&after);
      if (v != GOOD)
         nir_serialize(&before, nir, false);

      nir_shader *stock = v == GOOD ? nir_shader_clone(nir, nir) : NULL;
      bool changed = hk_nir_opt_ordered_tile_reduction(nir);
      nir_validate_shader(nir, "after tile reduction");
      bool pass = changed == (v == GOOD);
      if (v == GOOD)
         pass &= changed && check_lowered(nir) && compare_outputs(stock, nir);
      else {
         nir_serialize(&after, nir, false);
         pass &= before.size == after.size &&
                 memcmp(before.data, after.data, before.size) == 0;
      }

      printf("%s tile reduction case %u\n", pass ? "PASS" : "FAIL", v);
      ok &= pass;
      blob_finish(&before);
      blob_finish(&after);
      ralloc_free(nir);
   }

   glsl_type_singleton_decref();
   return ok ? 0 : 1;
}
