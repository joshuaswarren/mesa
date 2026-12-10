/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/* Bottom-up local scheduler to reduce register pressure */

#include <stdio.h>
#include <string.h>
#include "util/bitset.h"
#include "util/dag.h"
#include "agx_debug.h"
#include "util/sparse_bitset.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx3_fixed_dependencies.h"
#include "agx_opcodes.h"

struct sched_use_entry {
   struct sched_node *node;
   int32_t next;
   uint8_t size16;
};

struct sched_ctx {
   /* Dependency graph */
   struct dag *dag;

   /* Dense live set for the current block */
   BITSET_WORD *live;

   /* Incremental pressure delta tables indexed by SSA value */
   struct sched_node **def_node;
   uint8_t *def_size;
   int32_t *use_head;
   struct util_dynarray *use_pool;
   unsigned touched_start;
   unsigned touched_end;
};

struct sched_node {
   struct dag_node dag;

   /* Instruction this node represents */
   agx_instr *instr;

   /* Original position within the block (ILP scheduler only) */
   unsigned index;

   /* Cached pressure delta for the current live set */
   int32_t delta;

   /* Whether this node roots a net live-in-shrinking chain */
   bool defers_live_in;
};

static void
add_dep(struct sched_node *a, struct sched_node *b)
{
   assert(a != b && "no self-dependencies");

   if (a && b)
      dag_add_edge(&a->dag, &b->dag, 0);
}

static void
serialize(struct sched_node *a, struct sched_node **b)
{
   add_dep(a, *b);
   *b = a;
}

static bool
native_uniform_write(const agx_instr *I)
{
   return I->op == AGX_OPCODE_UNIFORM_FADD_AGX3 ||
          I->op == AGX_OPCODE_UNIFORM_FMUL_AGX3 ||
          I->op == AGX_OPCODE_UNIFORM_FFMA_AGX3;
}

static void
add_fixed_dependency(void *data, uint32_t before, uint32_t after)
{
   struct sched_node **nodes = data;
   /* The pressure scheduler walks dependents before their dependencies. */
   add_dep(nodes[after], nodes[before]);
}

static bool
uniform_access(struct util_dynarray *accesses, unsigned instruction,
               unsigned first, unsigned count, bool write)
{
   if (!count || first >= AGX_NUM_UNIFORMS ||
       count > AGX_NUM_UNIFORMS - first)
      return false;
   struct agx3_fixed_access access = {
      .instruction = instruction, .first = first, .count = count, .write = write,
   };
   util_dynarray_append(accesses, access);
   return true;
}

static bool
add_uniform_dependencies(struct util_dynarray *nodes, void *memctx)
{
   struct util_dynarray accesses;
   util_dynarray_init(&accesses, memctx);
   unsigned instruction = 0;
   util_dynarray_foreach(nodes, struct sched_node *, node) {
      const agx_instr *I = (*node)->instr;
      agx_foreach_src(I, s) {
         const agx_index src = I->src[s];
         if (src.type == AGX_INDEX_UNIFORM &&
             !uniform_access(&accesses, instruction, src.value,
                              agx_index_size_16(src), false))
            return false;
      }
      if (native_uniform_write(I)) {
         if (I->imm > AGX_NUM_UNIFORMS - 2 ||
             !uniform_access(&accesses, instruction, I->imm, 2, true))
            return false;
      } else if (I->op == AGX_OPCODE_UNIFORM_STORE) {
         if (I->nr_srcs != 2 || I->src[1].type != AGX_INDEX_IMMEDIATE)
            return false;
         const unsigned stride = agx_size_align_16(I->src[0].size);
         const unsigned base = I->src[1].value;
         if (base >= AGX_NUM_UNIFORMS || I->mask > 15)
            return false;
         for (unsigned c = 0; c < 4; ++c) {
            if ((I->mask & (1u << c)) &&
                !uniform_access(&accesses, instruction, base + c * stride,
                                  stride, true))
               return false;
         }
      }
      ++instruction;
   }
   return agx3_fixed_dependencies(accesses.data,
      util_dynarray_num_elements(&accesses, struct agx3_fixed_access),
      AGX_NUM_UNIFORMS, add_fixed_dependency, nodes->data);
}

struct sched_dag_state {
   struct sched_node **last_write;
   unsigned start;
   unsigned end;

   /* Allocations of the last ilp_schedule_block() call */
   void *scratch;
};

enum sched_mem_space {
   SCHED_MEM_DEVICE = 0,
   SCHED_MEM_LOCAL = 1,
   SCHED_MEM_STACK = 2,
   SCHED_MEM_NUM = 3,
};

static enum sched_mem_space
instr_mem_space(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
   case AGX_OPCODE_LOCAL_ATOMIC:
      return SCHED_MEM_LOCAL;
   case AGX_OPCODE_STACK_ADJUST:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE:
      return SCHED_MEM_STACK;
   default:
      return SCHED_MEM_DEVICE;
   }
}

static struct dag *
create_dag(agx_context *ctx, agx_block *block, void *memctx, bool native_uniforms,
           struct util_dynarray *all_nodes, struct sched_dag_state *state,
           bool reorder_loads, bool reorder_indep_loads)
{
   struct dag *dag = dag_create(ctx);
   struct util_dynarray nodes;
   util_dynarray_init(&nodes, memctx);

   if (!state->last_write) {
      state->last_write = calloc(ctx->alloc, sizeof(*state->last_write));
   } else if (state->start < state->end) {
      memset(state->last_write + state->start, 0,
             (state->end - state->start) * sizeof(*state->last_write));
   }
   state->start = ctx->alloc;
   state->end = 0;
   struct sched_node **last_write = state->last_write;
   struct sched_node *coverage = NULL;
   struct sched_node *preload = NULL;

   /* Last memory load/store per disjoint address space (device, threadgroup
    * local, private stack).  Global device memory, on-chip local memory, and
    * per-thread stack cannot alias each other, so a local_store must not
    * serialize an independent device_load (and vice versa).  Barriers
    * serialize all spaces. */
   struct sched_node *memory_load[SCHED_MEM_NUM] = {NULL};
   struct sched_node *memory_store[SCHED_MEM_NUM] = {NULL};
   struct util_dynarray pending_loads[SCHED_MEM_NUM];
   if (reorder_indep_loads) {
      for (unsigned sp = 0; sp < SCHED_MEM_NUM; ++sp)
         util_dynarray_init(&pending_loads[sp], memctx);
   }

   /* Last unified-vertex-store write, to keep UVS writeout in program order.
    *
    * AGX3's UVSW is not a plain indexed write.  agx3_pack_binary.c copies
    * each value into the staging file first and then emits the UVSW against
    * it, and outside Apple's batched protocols the staging half and the
    * scoreboard slot a store uses are picked from the store's position in
    * the emission order (`next_uvs_slot` round-robin, `staging_half =
    * 2 * (stage_slot - 1)`).  That fallback is what an unlinked vertex
    * shader takes, because a run-time output index disqualifies every
    * batched form.  Permuting the stores therefore permutes which of them
    * share a staging generation, and the packer's slot bookkeeping does not
    * model those generations, so the resulting hazards are invisible to it:
    * on G17P this rendered a random subset of a tessellated+geometry draw's
    * primitives per run.  st_vary carries no schedule class, so nothing else
    * stops the reorder.  The stores sit at the end of the shader and each
    * one already depends on its own value, so ordering them among themselves
    * costs the scheduler essentially nothing (measured: identical
    * instruction, GPR and spill counts; 10 bytes smaller code on the shader
    * that exposed the bug).  AGX2 addresses the UVS directly and is left
    * alone.
    */
   struct sched_node *vary_store = NULL;
   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   const bool order_vary_stores =
      agx_encoding_is_agx3(enc);

   agx_foreach_instr_in_block(block, I) {
      /* Don't touch control flow */
      if (instr_after_logical_end(I))
         break;

      struct sched_node *node = rzalloc(memctx, struct sched_node);
      node->instr = I;
      dag_init_node(dag, &node->dag);
      if (native_uniforms)
         util_dynarray_append(&nodes, node);
      if (all_nodes) {
         node->index = util_dynarray_num_elements(all_nodes,
                                                  struct sched_node *);
         util_dynarray_append(all_nodes, node);
      }

      /* Reads depend on writes, no other hazards in SSA */
      agx_foreach_ssa_src(I, s) {
         add_dep(node, last_write[I->src[s].value]);
      }

      agx_foreach_ssa_dest(I, d) {
         assert(I->dest[d].value < ctx->alloc);
         const unsigned dest = I->dest[d].value;
         last_write[dest] = node;
         state->start = MIN2(state->start, dest);
         state->end = MAX2(state->end, dest + 1);
      }

      /* Classify the instruction and add dependencies according to the class */
      enum agx_schedule_class dep = agx_opcodes_info[I->op].schedule_class;
      assert(dep != AGX_SCHEDULE_CLASS_INVALID && "invalid instruction seen");

      /* No store of the shader can write a reorderable load's memory
       * (memory_can_reorder), so the copy schedule may drop its memory-order
       * edges, exactly like texture_load's. Other schedules keep them: the
       * bottom-up pressure order would otherwise sink such loads next to
       * their uses, shortening the latency they already hide. */
      if (reorder_loads && I->op == AGX_OPCODE_IMAGE_LOAD &&
          I->memory_can_reorder)
         dep = AGX_SCHEDULE_CLASS_NONE;

      bool barrier = dep == AGX_SCHEDULE_CLASS_BARRIER;
      bool discards =
         I->op == AGX_OPCODE_SAMPLE_MASK || I->op == AGX_OPCODE_ZS_EMIT ||
         I->op == AGX_OPCODE_SAMPLE_MASK_AGX3 ||
         I->op == AGX_OPCODE_ZS_EMIT_AGX3;

      if (barrier) {
         for (unsigned sp = 0; sp < SCHED_MEM_NUM; ++sp) {
            if (reorder_indep_loads) {
               util_dynarray_foreach(&pending_loads[sp], struct sched_node *, l)
                  add_dep(node, *l);
               util_dynarray_clear(&pending_loads[sp]);
            }
            serialize(node, &memory_load[sp]);
            serialize(node, &memory_store[sp]);
         }
      } else {
         const enum sched_mem_space sp = instr_mem_space(I);

         /* Independent non-coherent device/local loads have no RAR hazard
          * with each other: order them after prior stores/atomics/barriers
          * while allowing outer loads in two-level indirect chains to issue
          * ahead of inner dependent loads. Stores, atomics, barriers, and
          * coherent loads still flush pending_loads to preserve WAR/RAW. */
         if (reorder_indep_loads && dep == AGX_SCHEDULE_CLASS_LOAD &&
             !I->coherent &&
             (I->op == AGX_OPCODE_DEVICE_LOAD ||
              I->op == AGX_OPCODE_LOCAL_LOAD)) {
            add_dep(node, memory_store[sp]);
            util_dynarray_append(&pending_loads[sp], node);
         } else {
            if (reorder_indep_loads &&
                (dep == AGX_SCHEDULE_CLASS_LOAD ||
                 dep == AGX_SCHEDULE_CLASS_STORE ||
                 dep == AGX_SCHEDULE_CLASS_ATOMIC)) {
               util_dynarray_foreach(&pending_loads[sp], struct sched_node *, l)
                  add_dep(node, *l);
               util_dynarray_clear(&pending_loads[sp]);
            }

            if (dep == AGX_SCHEDULE_CLASS_STORE)
               add_dep(node, memory_load[sp]);
            else if (dep == AGX_SCHEDULE_CLASS_ATOMIC)
               serialize(node, &memory_load[sp]);

            if (dep == AGX_SCHEDULE_CLASS_LOAD ||
                dep == AGX_SCHEDULE_CLASS_STORE ||
                dep == AGX_SCHEDULE_CLASS_ATOMIC)
               serialize(node, &memory_store[sp]);
         }
      }

      if (dep == AGX_SCHEDULE_CLASS_COVERAGE || barrier)
         serialize(node, &coverage);

      /* Make sure externally visible side effects happen before a discard */
      if (discards)
         add_dep(node, memory_store[SCHED_MEM_DEVICE]);

      if (order_vary_stores && I->op == AGX_OPCODE_ST_VARY)
         serialize(node, &vary_store);

      if (dep == AGX_SCHEDULE_CLASS_PRELOAD)
         serialize(node, &preload);
      else
         add_dep(node, preload);
   }

   if (native_uniforms && !add_uniform_dependencies(&nodes, memctx))
      return NULL;
   return dag;
}

/*
 * Calculate the change in register pressure from scheduling a given
 * instruction. Equivalently, calculate the difference in the number of live
 * registers before and after the instruction, given the live set after the
 * instruction. This calculation follows immediately from the dataflow
 * definition of liveness:
 *
 *      live_in = (live_out - KILL) + GEN
 */
static signed
calculate_pressure_delta_dense(const agx_instr *I, const BITSET_WORD *live)
{
   signed delta = 0;

   /* Destinations must be unique */
   agx_foreach_ssa_dest(I, d) {
      if (BITSET_TEST(live, I->dest[d].value))
         delta -= agx_index_size_16(I->dest[d]);
   }

   agx_foreach_ssa_src(I, src) {
      /* Filter duplicates */
      bool dupe = false;

      for (unsigned i = 0; i < src; ++i) {
         if (agx_is_equiv(I->src[i], I->src[src])) {
            dupe = true;
            break;
         }
      }

      if (!dupe && !BITSET_TEST(live, I->src[src].value))
         delta += agx_index_size_16(I->src[src]);
   }

   return delta;
}

static inline void
sched_liveness_update_dense(BITSET_WORD *live, const agx_instr *I)
{
   agx_foreach_ssa_dest(I, d)
      BITSET_CLEAR(live, I->dest[d].value);

   agx_foreach_ssa_src(I, s)
      BITSET_SET(live, I->src[s].value);
}

static inline void
sched_adjust_deltas(struct sched_ctx *s, unsigned v, int32_t sign)
{
   struct sched_node *def = s->def_node[v];
   if (def)
      def->delta += sign * (int32_t)s->def_size[v];

   const struct sched_use_entry *entries = s->use_pool->data;
   for (int32_t idx = s->use_head[v]; idx >= 0; idx = entries[idx].next)
      entries[idx].node->delta += sign * (int32_t)entries[idx].size16;
}

static inline void
sched_apply_instr(struct sched_ctx *s, const agx_instr *I)
{
   agx_foreach_ssa_dest(I, d) {
      const unsigned v = I->dest[d].value;
      if (BITSET_TEST(s->live, v)) {
         BITSET_CLEAR(s->live, v);
         sched_adjust_deltas(s, v, +1);
      }
   }

   agx_foreach_ssa_src(I, src) {
      const unsigned v = I->src[src].value;
      if (!BITSET_TEST(s->live, v)) {
         BITSET_SET(s->live, v);
         sched_adjust_deltas(s, v, -1);
      }
   }
}

/*
 * Choose the next instruction, bottom-up. For now we use a simple greedy
 * heuristic: choose the instruction that has the best effect on liveness, while
 * hoisting sample_mask.
 */
static struct sched_node *
choose_instr(struct sched_ctx *s, bool lifo_collect, bool defer_live_in)
{
   int32_t min_delta = INT32_MAX;
   struct sched_node *best = NULL;
   int32_t min_collect_delta = 1;
   struct sched_node *best_collect = NULL;
   int32_t min_load_delta = INT32_MAX;
   struct sched_node *best_load = NULL;
   bool have_non_deferred = false;

   if (defer_live_in) {
      list_for_each_entry(struct sched_node, n, &s->dag->heads, dag.link) {
         if (!n->defers_live_in &&
             n->instr->op != AGX_OPCODE_SAMPLE_MASK &&
             n->instr->op != AGX_OPCODE_SAMPLE_MASK_AGX3 &&
             n->instr->op != AGX_OPCODE_ZS_EMIT &&
             n->instr->op != AGX_OPCODE_ZS_EMIT_AGX3) {
            have_non_deferred = true;
            break;
         }
      }
   }

   list_for_each_entry(struct sched_node, n, &s->dag->heads, dag.link) {
      if (have_non_deferred && n->defers_live_in)
         continue;
      /* Heuristic: hoist sample_mask/zs_emit. This allows depth/stencil tests
       * to run earlier, and potentially to discard the entire quad invocation
       * earlier, reducing how much redundant fragment shader we run.
       *
       * Since we schedule backwards, we make that happen by only choosing
       * sample_mask when all other instructions have been exhausted.
       */
      if (n->instr->op == AGX_OPCODE_SAMPLE_MASK ||
          n->instr->op == AGX_OPCODE_SAMPLE_MASK_AGX3 ||
          n->instr->op == AGX_OPCODE_ZS_EMIT ||
          n->instr->op == AGX_OPCODE_ZS_EMIT_AGX3) {

         if (!best) {
            best = n;
            assert(min_delta == INT32_MAX);
         }

         continue;
      }

      /* Heuristic: sink wait_pix to increase parallelism. Since wait_pix does
       * not read or write registers, this has no effect on pressure.
       */
      if (n->instr->op == AGX_OPCODE_WAIT_PIX)
         return n;

      assert(n->delta == calculate_pressure_delta_dense(n->instr, s->live));
      int32_t delta = n->delta;

      if (lifo_collect && n->instr->op == AGX_OPCODE_COLLECT &&
          delta <= 0 && delta <= min_collect_delta) {
         best_collect = n;
         min_collect_delta = delta;
      }

      if (lifo_collect &&
          (n->instr->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           n->instr->op == AGX_OPCODE_TEXTURE_LOAD ||
           n->instr->op == AGX_OPCODE_IMAGE_LOAD) &&
          n->instr->nr_dests == 1 &&
          agx_index_size_16(n->instr->dest[0]) >= 4 &&
          delta <= min_load_delta) {
         best_load = n;
         min_load_delta = delta;
      }

      if (lifo_collect ? (delta <= min_delta) : (delta < min_delta)) {
         best = n;
         min_delta = delta;
      }
   }

   if (best_collect)
      return best_collect;
   if (best_load && min_delta > 0)
      return best_load;
   return best;
}

static unsigned agx_ilp_effective_register_budget(agx_context *ctx);
static signed ilp_block_ra_demand(agx_context *ctx, agx_block *block,
                                  const uint8_t *ra_size16, void *memctx);
static signed agx_prev_occupancy_tier_max(signed peak);

static agx_instr **
save_block_order(const agx_block *block, unsigned *out_count)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I)
      n++;
   *out_count = n;
   if (!n)
      return NULL;

   agx_instr **arr = malloc(n * sizeof(*arr));
   if (!arr) {
      *out_count = 0;
      return NULL;
   }
   unsigned i = 0;
   agx_foreach_instr_in_block(block, I)
      arr[i++] = I;
   return arr;
}

static void
restore_block_order(agx_block *block, agx_instr *const *arr, unsigned n)
{
   for (unsigned i = 0; i < n; ++i)
      agx_remove_instruction(arr[i]);
   for (unsigned i = 0; i < n; ++i)
      list_addtail(&arr[i]->link, &block->instructions);
}

static void
pressure_schedule_block(agx_context *ctx, agx_block *block, struct sched_ctx *s,
                        struct util_dynarray *all_nodes, bool break_peak_ties,
                        signed spill_budget, bool lifo_collect,
                        bool defer_live_in, signed *out_peak)
{
   const unsigned nr_dag =
      util_dynarray_num_elements(all_nodes, struct sched_node *);
   if (nr_dag <= 1) {
      if (out_peak)
         *out_peak = 0;
      return;
   }

   /* off by a constant, that's ok */
   signed pressure = 0;
   signed orig_max_pressure = 0;
   int64_t orig_excess = 0;
   signed live_out_halves = 0;

   memset(s->live, 0, BITSET_BYTES(ctx->alloc));
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(s->live, v);
      live_out_halves += s->def_size[v];
   }

   agx_foreach_instr_in_block_rev(block, I) {
      pressure += calculate_pressure_delta_dense(I, s->live);
      orig_max_pressure = MAX2(pressure, orig_max_pressure);
      if (break_peak_ties && live_out_halves + pressure > spill_budget)
         orig_excess += (int64_t)(live_out_halves + pressure - spill_budget);
      sched_liveness_update_dense(s->live, I);
   }

   memset(s->live, 0, BITSET_BYTES(ctx->alloc));
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
      BITSET_SET(s->live, v);

   /* Initialize per-node deltas and incremental def/use tables */
   if (s->touched_start < s->touched_end) {
      const unsigned span = s->touched_end - s->touched_start;
      memset(s->def_node + s->touched_start, 0, span * sizeof(*s->def_node));
      memset(s->use_head + s->touched_start, -1, span * sizeof(*s->use_head));
   }
   s->touched_start = ctx->alloc;
   s->touched_end = 0;
   util_dynarray_clear(s->use_pool);

   util_dynarray_foreach(all_nodes, struct sched_node *, np) {
      struct sched_node *node = *np;
      const agx_instr *I = node->instr;
      int32_t delta = 0;

      agx_foreach_ssa_dest(I, d) {
         const unsigned v = I->dest[d].value;
         const uint8_t sz = agx_index_size_16(I->dest[d]);
         s->def_node[v] = node;
         s->def_size[v] = sz;
         s->touched_start = MIN2(s->touched_start, v);
         s->touched_end = MAX2(s->touched_end, v + 1);
         if (BITSET_TEST(s->live, v))
            delta -= sz;
      }

      agx_foreach_ssa_src(I, src) {
         bool dupe = false;
         for (unsigned i = 0; i < src; ++i) {
            if (agx_is_equiv(I->src[i], I->src[src])) {
               dupe = true;
               break;
            }
         }
         if (dupe)
            continue;

         const unsigned v = I->src[src].value;
         const uint8_t sz = agx_index_size_16(I->src[src]);
         const int32_t entry_idx =
            util_dynarray_num_elements(s->use_pool, struct sched_use_entry);
         struct sched_use_entry entry = {
            .node = node,
            .next = s->use_head[v],
            .size16 = sz,
         };
         util_dynarray_append(s->use_pool, entry);
         s->use_head[v] = entry_idx;
         s->touched_start = MIN2(s->touched_start, v);
         s->touched_end = MAX2(s->touched_end, v + 1);
         if (!BITSET_TEST(s->live, v))
            delta += sz;
      }

      node->delta = delta;
   }

   /* off by a constant, that's ok */
   signed max_pressure = 0;
   int64_t sched_excess = 0;
   pressure = 0;

   if (defer_live_in) {
      /* Identify SSA values live-in to block and dead on exit (live-in kills).
       * A pure subtree whose descendants kill more live-in halves than its
       * output size shrinks pressure when placed at the top of the block
       * (scheduled last in bottom-up order). */
      BITSET_WORD *defined_in_dag = BITSET_CALLOC(ctx->alloc);
      BITSET_WORD *live_after_dag = BITSET_CALLOC(ctx->alloc);
      uint16_t *kill_in = calloc(nr_dag, sizeof(*kill_in));
      if (defined_in_dag && live_after_dag && kill_in) {
         U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
            BITSET_SET(live_after_dag, v);
         agx_foreach_instr_in_block_rev(block, I) {
            if (!instr_after_logical_end(I))
               break;
            sched_liveness_update_dense(live_after_dag, I);
         }
         util_dynarray_foreach(all_nodes, struct sched_node *, np) {
            const agx_instr *I = (*np)->instr;
            agx_foreach_ssa_dest(I, d)
               BITSET_SET(defined_in_dag, I->dest[d].value);
         }
         struct sched_node **nodes = all_nodes->data;
         for (unsigned u = 0; u < nr_dag; ++u) {
            struct sched_node *nu = nodes[u];
            const agx_instr *I = nu->instr;
            uint32_t kh = 0;
            bool pure_reduce = I->nr_dests == 1 && !agx_is_null(I->dest[0]) &&
                               I->op != AGX_OPCODE_DEVICE_LOAD &&
                               I->op != AGX_OPCODE_LOCAL_LOAD &&
                               I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
                               I->op != AGX_OPCODE_TEXTURE_LOAD &&
                               I->op != AGX_OPCODE_IMAGE_LOAD &&
                               I->op != AGX_OPCODE_PHI;
            if (pure_reduce) {
               agx_foreach_ssa_src(I, src) {
                  bool dupe = false;
                  for (unsigned i = 0; i < src; ++i) {
                     if (agx_is_equiv(I->src[i], I->src[src])) {
                        dupe = true;
                        break;
                     }
                  }
                  if (dupe)
                     continue;
                  const unsigned sv = I->src[src].value;
                  if (!BITSET_TEST(defined_in_dag, sv) &&
                      !BITSET_TEST(live_after_dag, sv) &&
                      s->def_size[sv] > 0) {
                     kh += s->def_size[sv];
                  }
               }
               util_dynarray_foreach(&nu->dag.edges, struct dag_edge, e) {
                  struct sched_node *nv = (struct sched_node *)e->child;
                  if (nv->index < nr_dag)
                     kh += kill_in[nv->index];
               }
               kill_in[u] = (uint16_t)MIN2(kh, 65535u);
               const unsigned dsz = agx_index_size_16(I->dest[0]);
               nu->defers_live_in = kill_in[u] > dsz;
            }
         }
      }
      free(defined_in_dag);
      free(live_after_dag);
      free(kill_in);
   }

   struct sched_node **schedule = malloc(nr_dag * sizeof(struct sched_node *));
   unsigned nr_ins = 0;

   while (!list_is_empty(&s->dag->heads)) {
      struct sched_node *node = choose_instr(s, lifo_collect, defer_live_in);
      assert(node->delta == calculate_pressure_delta_dense(node->instr, s->live));
      pressure += node->delta;
      max_pressure = MAX2(pressure, max_pressure);
      if (break_peak_ties && live_out_halves + pressure > spill_budget)
         sched_excess += (int64_t)(live_out_halves + pressure - spill_budget);
      dag_prune_head(s->dag, &node->dag);

      schedule[nr_ins++] = node;
      sched_apply_instr(s, node->instr);
   }

   if (out_peak)
      *out_peak = live_out_halves + MIN2(orig_max_pressure, max_pressure);

   /* Bail if it looks like it's worse. On AGX3B/AGX3C, break equal-peak ties
    * by lower integrated spill-budget excess so multi-barrier blocks that
    * still hit the same single peak still benefit from lower pressure in
    * other ranges. */
   const bool improved =
      defer_live_in ||
      max_pressure < orig_max_pressure ||
      (!lifo_collect && break_peak_ties && max_pressure == orig_max_pressure &&
       sched_excess < orig_excess);
   if (!improved) {
      free(schedule);
      return;
   }

   /* Apply the schedule */
   for (unsigned i = 0; i < nr_ins; ++i) {
      agx_remove_instruction(schedule[i]->instr);
      list_add(&schedule[i]->instr->link, &block->instructions);
   }

   free(schedule);
}

static int64_t
block_remat_excess(const agx_context *ctx, const agx_block *block,
                   const uint8_t *weight16, signed budget, BITSET_WORD *live)
{
   memset(live, 0, BITSET_BYTES(ctx->alloc));
   signed cur = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(live, v);
      cur += weight16[v];
   }
   int64_t excess = cur > budget ? (int64_t)(cur - budget) : 0;
   agx_foreach_instr_in_block_rev(block, I) {
      agx_foreach_ssa_dest(I, d) {
         const unsigned v = I->dest[d].value;
         if (BITSET_TEST(live, v)) {
            BITSET_CLEAR(live, v);
            cur -= weight16[v];
         }
      }
      agx_foreach_ssa_src(I, s) {
         const unsigned v = I->src[s].value;
         if (!BITSET_TEST(live, v)) {
            BITSET_SET(live, v);
            cur += weight16[v];
         }
      }
      if (cur > budget)
         excess += (int64_t)(cur - budget);
   }
   return excess;
}

void
agx_pressure_schedule(agx_context *ctx)
{
   agx_compute_liveness(ctx);
   void *memctx = ralloc_context(ctx);
   struct sched_dag_state dag_state = {0};

   bool native_uniforms = false;
   agx_foreach_instr_global(ctx, I) {
      native_uniforms |= native_uniform_write(I) ||
                         I->op == AGX_OPCODE_UNIFORM_STORE;
   }

   BITSET_DECLARE(stack_live, 4096);
   BITSET_WORD *live =
      ctx->alloc <= 4096 ? stack_live : BITSET_CALLOC(ctx->alloc);
   struct sched_node **def_node = calloc(ctx->alloc, sizeof(*def_node));
   uint8_t *def_size = calloc(ctx->alloc, sizeof(*def_size));
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         def_size[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   int32_t *use_head = malloc(ctx->alloc * sizeof(*use_head));
   memset(use_head, -1, ctx->alloc * sizeof(*use_head));
   struct util_dynarray use_pool = UTIL_DYNARRAY_INIT;
   struct util_dynarray all_nodes = UTIL_DYNARRAY_INIT;

   struct sched_ctx sctx = {
      .live = live,
      .def_node = def_node,
      .def_size = def_size,
      .use_head = use_head,
      .use_pool = &use_pool,
      .touched_start = ctx->alloc,
      .touched_end = 0,
   };

   const bool is_agx3 =
      ctx->key && agx_isa_is_agx3(ctx->key->dev.encoding);
   const signed spill_budget =
      is_agx3 ? (signed)agx_ilp_effective_register_budget(ctx) : 0;

   const unsigned nr_blocks = ctx->num_blocks;
   bool *block_has_matmad = is_agx3 && !ctx->is_preamble && nr_blocks
                               ? calloc(nr_blocks, sizeof(*block_has_matmad))
                               : NULL;
   uint8_t *ra_size16 = block_has_matmad ? calloc(ctx->alloc, sizeof(*ra_size16)) : NULL;
   uint8_t *remat_size16 = block_has_matmad ? calloc(ctx->alloc, sizeof(*remat_size16)) : NULL;
   if (ra_size16 && remat_size16) {
      agx_foreach_instr_global(ctx, I) {
         const bool is_remat =
            I->op == AGX_OPCODE_MOV_IMM ||
            (!native_uniforms && agx_can_rematerialize_uniform(ctx, I));
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            const uint8_t w =
               util_next_power_of_two(agx_index_size_16(I->dest[d]));
            ra_size16[v] = w;
            remat_size16[v] = is_remat ? 0 : w;
         }
      }
   }
   signed program_peak = 0;

   agx_foreach_block(ctx, block) {
      if (list_is_empty(&block->instructions) ||
          list_is_singular(&block->instructions))
         continue;

      bool has_matmad = false;
      if (is_agx3) {
         agx_foreach_instr_in_block(block, I) {
            if (I->op == AGX_OPCODE_MATMAD16_AGX3 ||
                I->op == AGX_OPCODE_MATMAD8_AGX3) {
               has_matmad = true;
               break;
            }
         }
      }
      if (block_has_matmad && block->index < nr_blocks)
         block_has_matmad[block->index] = has_matmad;

      util_dynarray_clear(&all_nodes);
      sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                            &dag_state, false, has_matmad);
      /* Preserve the original order if a complete dependency graph cannot be
       * built (invalid range or workspace allocation failure). */
      if (!sctx.dag)
         continue;

      signed block_peak = 0;
      pressure_schedule_block(ctx, block, &sctx, &all_nodes, is_agx3,
                              spill_budget, false, false, &block_peak);

      /* If an AGX3 block still exceeds the active register budget and would
       * spill, retry with LIFO collect/texture-sample draining and independent
       * non-coherent load reordering so pressure scheduling can shrink live
       * load ranges before RA. */
      if (is_agx3 && block_peak > spill_budget) {
         util_dynarray_clear(&all_nodes);
         sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                               &dag_state, false, has_matmad);
         if (sctx.dag)
            pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                    spill_budget, true, false, &block_peak);
      }
      if (is_agx3 && !has_matmad && block_peak > spill_budget) {
         util_dynarray_clear(&all_nodes);
         sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                               &dag_state, false, true);
         if (sctx.dag)
            pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                    spill_budget, false, false, &block_peak);
         if (block_peak > spill_budget) {
            util_dynarray_clear(&all_nodes);
            sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                                  &dag_state, false, true);
            if (sctx.dag)
               pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                       spill_budget, true, false, &block_peak);
         }
      }

      if (block_peak > spill_budget && ra_size16 && remat_size16) {
         unsigned nr_orig = 0;
         agx_instr **orig_order = save_block_order(block, &nr_orig);
         if (orig_order) {
            signed best_remat =
               ilp_block_ra_demand(ctx, block, remat_size16, memctx);
            int64_t best_excess =
               block_remat_excess(ctx, block, remat_size16, spill_budget, live);
            signed best_ra =
               ilp_block_ra_demand(ctx, block, ra_size16, memctx);
            agx_instr **best_order = NULL;
            unsigned best_nr = 0;

            for (unsigned pass = 0; pass < (has_matmad ? 1u : 2u); ++pass) {
               const bool reorder = pass == 1 || has_matmad;
               restore_block_order(block, orig_order, nr_orig);
               util_dynarray_clear(&all_nodes);
               sctx.dag = create_dag(ctx, block, memctx, native_uniforms,
                                     &all_nodes, &dag_state, false, reorder);
               if (!sctx.dag)
                  continue;
               signed tmp_peak = 0;
               pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                       spill_budget, false, true, &tmp_peak);
               const signed cand_remat =
                  ilp_block_ra_demand(ctx, block, remat_size16, memctx);
               const int64_t cand_excess =
                  block_remat_excess(ctx, block, remat_size16, spill_budget, live);
               const signed cand_ra =
                  ilp_block_ra_demand(ctx, block, ra_size16, memctx);
               if (cand_remat < best_remat ||
                   (cand_remat == best_remat &&
                    (cand_excess < best_excess ||
                     (cand_excess == best_excess && cand_ra < best_ra)))) {
                  free(best_order);
                  best_order = save_block_order(block, &best_nr);
                  best_remat = cand_remat;
                  best_excess = cand_excess;
                  best_ra = cand_ra;
               }
            }

            if (best_order) {
               restore_block_order(block, best_order, best_nr);
               free(best_order);
            } else {
               restore_block_order(block, orig_order, nr_orig);
            }
            free(orig_order);
         }
      }

      program_peak = MAX2(program_peak, block_peak);
   }

   /* Occupancy-cliff retry on AGX3: measure exact allocator-compatible demand
    * (including vector power-of-two rounding and rematerializable constants).
    * When the whole shader fits in its active budget but sits above a higher
    * occupancy tier, retry every bottleneck block above that tier. Commit
    * all-or-nothing only when EVERY bottleneck block drops to <= target_tier
    * in exact RA demand without raising non-rematerializable demand. */
   if (block_has_matmad && program_peak <= spill_budget) {
      signed *ra_peaks = calloc(nr_blocks, sizeof(*ra_peaks));
      signed *remat_peaks = calloc(nr_blocks, sizeof(*remat_peaks));

      if (ra_size16 && remat_size16 && ra_peaks && remat_peaks) {
         bool has_loop = false;
         signed prog_ra_peak = 0;
         signed prog_remat_peak = 0;
         agx_foreach_block(ctx, block) {
            has_loop |= block->loop_header;
            if (block->index >= nr_blocks)
               continue;
            ra_peaks[block->index] =
               ilp_block_ra_demand(ctx, block, ra_size16, memctx);
            remat_peaks[block->index] =
               ilp_block_ra_demand(ctx, block, remat_size16, memctx);
            prog_ra_peak = MAX2(prog_ra_peak, ra_peaks[block->index]);
            prog_remat_peak = MAX2(prog_remat_peak, remat_peaks[block->index]);
         }

         const bool remat_trial = ctx->occupancy_remat_cap > 0;
         const signed raw_target_tier =
            remat_trial && prog_ra_peak > (signed)ctx->occupancy_remat_cap
               ? (signed)ctx->occupancy_remat_cap
               : ((prog_ra_peak > 104 && prog_ra_peak <= spill_budget)
                     ? agx_prev_occupancy_tier_max(prog_ra_peak)
                     : 0);
         /* Leave 4 halves of RA/ILP headroom below the tier top so
          * agx_ilp_schedule keeps its strict step clamp armed instead of
          * falling back to uncapped dynamic growth. */
         const signed target_tier =
            remat_trial
               ? raw_target_tier
               : ((ctx->stage == MESA_SHADER_COMPUTE && raw_target_tier > 4)
                     ? raw_target_tier - 4
                     : raw_target_tier);

         /* Skip when RA's own remat-only occupancy pass already reaches
          * target_tier or better on a loop-free shader. */
         const signed remat_slack =
            4 + (signed)MAX2(2u, agx_reserved_registers(ctx));
         const bool ra_remat_already_reaches =
            !remat_trial && !has_loop && !ctx->key->is_helper &&
            prog_remat_peak + remat_slack <= target_tier;

         if (target_tier > 0 && !ra_remat_already_reaches) {
            struct saved_blk {
               agx_block *block;
               agx_instr **orig;
               unsigned nr_orig;
            };
            struct util_dynarray saved = UTIL_DYNARRAY_INIT;
            bool all_promoted = true;

            agx_foreach_block(ctx, block) {
               if (block->index >= nr_blocks ||
                   ra_peaks[block->index] <= target_tier)
                  continue;

               const bool has_matmad = block_has_matmad[block->index];
               /* Uncapped dynamic compute sample hoisting in agx_ilp_schedule()
                * rewrites texture-sample-only compute blocks immediately after
                * pressure scheduling; avoid perturbing their pre-ILP order. */
               if (ctx->stage == MESA_SHADER_COMPUTE) {
                  unsigned nr_tex = 0, nr_dev = 0;
                  agx_foreach_instr_in_block(block, I) {
                     if (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                         I->op == AGX_OPCODE_TEXTURE_LOAD ||
                         I->op == AGX_OPCODE_IMAGE_LOAD)
                        nr_tex++;
                     else if (I->op == AGX_OPCODE_DEVICE_LOAD ||
                              I->op == AGX_OPCODE_LOCAL_LOAD)
                        nr_dev++;
                  }
                  if (nr_tex >= 4 && nr_dev == 0) {
                     all_promoted = false;
                     break;
                  }
               }
               const signed orig_ra = ra_peaks[block->index];
               const signed orig_remat = remat_peaks[block->index];

               unsigned nr_orig = 0;
               agx_instr **orig_order = save_block_order(block, &nr_orig);
               if (!orig_order) {
                  all_promoted = false;
                  break;
               }

               agx_instr **best_order = NULL;
               unsigned best_nr = 0;
               signed best_ra = orig_ra;
               signed best_remat = orig_remat;

               const struct {
                  bool reorder_loads;
                  bool lifo_collect;
                  bool defer_live_in;
               } modes[5] = {
                  {has_matmad, true, false},
                  {has_matmad, false, true},
                  {true, false, false},
                  {true, true, false},
                  {true, false, true},
               };

               for (unsigned m = 0; m < 5; ++m) {
                  if (m >= 2 && has_matmad)
                     break;
                  restore_block_order(block, orig_order, nr_orig);
                  util_dynarray_clear(&all_nodes);
                  sctx.dag = create_dag(ctx, block, memctx, native_uniforms,
                                        &all_nodes, &dag_state, false,
                                        modes[m].reorder_loads);
                  if (!sctx.dag)
                     continue;

                  signed tmp_peak = 0;
                  pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                          target_tier, modes[m].lifo_collect,
                                          modes[m].defer_live_in, &tmp_peak);
                  const signed cand_ra =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  const signed cand_remat =
                     ilp_block_ra_demand(ctx, block, remat_size16, memctx);

                  const bool better =
                     remat_trial
                        ? (cand_ra <= orig_ra &&
                           (cand_remat < best_remat ||
                            (cand_remat == best_remat && cand_ra < best_ra)))
                        : (cand_ra <= target_tier &&
                           cand_remat <= orig_remat &&
                           (cand_ra < best_ra ||
                            (cand_ra == best_ra && cand_remat < best_remat)));
                  if (better) {
                     free(best_order);
                     best_order = save_block_order(block, &best_nr);
                     best_ra = cand_ra;
                     best_remat = cand_remat;
                  }
               }

               if (!best_order) {
                  restore_block_order(block, orig_order, nr_orig);
                  free(orig_order);
                  if (remat_trial)
                     continue;
                  all_promoted = false;
                  break;
               }

               restore_block_order(block, best_order, best_nr);
               free(best_order);
               struct saved_blk sb = {block, orig_order, nr_orig};
               util_dynarray_append(&saved, sb);
            }

            util_dynarray_foreach(&saved, struct saved_blk, sb) {
               if (!all_promoted)
                  restore_block_order(sb->block, sb->orig, sb->nr_orig);
               free(sb->orig);
            }
            util_dynarray_fini(&saved);
         }
      }

      free(ra_peaks);
      free(remat_peaks);
   }
   free(ra_size16);
   free(remat_size16);
   free(block_has_matmad);

   /* Clean up after liveness analysis */
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

   util_dynarray_fini(&all_nodes);
   util_dynarray_fini(&use_pool);
   free(use_head);
   free(def_size);
   free(def_node);
   if (live != stack_live)
      free(live);
   free(dag_state.last_write);
   ralloc_free(memctx);
}

/*
 * Latency list scheduling for G17P.
 *
 * Measured on Neo, Mesa's ALU-bound loops (compute128, heavy fragment) retire
 * exactly one instruction per lane per clock on 5 cores x 128 lanes, while
 * Apple's code for the same 13-instruction loop retires 1.13-1.20. Apple's
 * compiler interleaves the independent induction-variable chain (i + c, i++,
 * i == n) between the dependent xorshift steps; Mesa's pressure scheduler
 * leaves the dependent chain back to back. This pass is a latency-aware
 * top-down list scheduler over the same dependency DAG: at each step it
 * issues the ready instruction whose operands are available soonest, breaking
 * ties by the longest remaining critical path. It never adds or removes
 * instructions and keeps every ordering edge of create_dag(). A block whose
 * register pressure would rise by more than AGX_ILP_SLACK halves keeps its
 * original order.
 *
 * Latencies are a model, not measured G17P numbers: AGX_ILP_ALU_LATENCY for
 * ALU results, 4x that for memory, texture and tile loads.
 */
#define AGX_ILP_ALU_LATENCY 4
#define AGX_ILP_SLACK 2
/* Register pressure a G17P constant-program schedule may reach (of 192). */
#define AGX_ILP_CPROG_HALVES 128
/* A G17P fragment block with at least this many samples issues them ahead of
 * their consumers; hoisting the samples of a three-sample fragment program
 * was measured slower (Subnautica pass 74272). */
#define AGX_ILP_FS_MIN_SAMPLES 4
/* Register halves such a schedule may add to the block's pressure, and the
 * forward cap on the halves its own definitions hold. */
#define AGX_ILP_FS_SAMPLE_SLACK 16
#define AGX_ILP_FS_SAMPLE_HALVES 88
/* Samples a fragment block may issue ahead of the first unissued one. */
#define AGX_ILP_FS_HOIST_SAMPLES 6

/* Whether an AGX3B sample or texel fetch can allocate disjoint
 * staging banks in agx3_pack_binary.c and genuinely overlap in flight.
 * Non-relocatable forms (register-descriptor 2D_ARRAY samples, 3D or cube
 * samples, gradient/min-lod/dynamic-offset samples, and multisample or
 * register-LOD fetches) stay pinned to staging bank 0, where hoisting only
 * inflates GPR pressure and forces serializing result-wait barriers between
 * consecutive samples. */
static bool
ilp_agx3b_sample_relocatable(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE: {
      if (I->nr_srcs < 5 || I->query_lod || (I->offset && !I->offset_xyz))
         return false;

      const bool lod_ok =
         I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
         I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
         I->lod_mode == AGX_LOD_MODE_LOD_MIN;
      if (!lod_ok)
         return false;

      if (I->dim == AGX_DIM_2D)
         return true;

      if (I->dim == AGX_DIM_2D_ARRAY) {
         return (I->src[3].type == AGX_INDEX_UNIFORM ||
                 I->src[3].type == AGX_INDEX_IMMEDIATE) &&
                (I->src[4].type == AGX_INDEX_UNIFORM ||
                 I->src[4].type == AGX_INDEX_IMMEDIATE);
      }

      return false;
   }
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      if (I->nr_srcs < 2 ||
          (I->dim != AGX_DIM_2D && I->dim != AGX_DIM_2D_ARRAY &&
           I->dim != AGX_DIM_2D_MS && I->dim != AGX_DIM_2D_MS_ARRAY &&
           I->dim != AGX_DIM_3D))
         return false;

      return !(I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
               I->src[1].type != AGX_INDEX_IMMEDIATE);
   default:
      return false;
   }
}

/* Traversal pressure affects the amount of work in flight. Fragment
 * programs also retain their tuned policy: sample staging and constrained
 * operands can exhaust their low banks well before the full file fills. */
static bool
ilp_m5_compute(const agx_context *ctx)
{
   return ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          !ctx->key->dev.emit_agx3d && ctx->stage == MESA_SHADER_COMPUTE &&
          !ctx->is_preamble;
}

static bool
ilp_dynamic_caching(const agx_context *ctx)
{
   return agx_isa_is_agx3(ctx->key->dev.encoding) &&
          !ctx->key->dev.emit_agx3d && !ctx->is_preamble &&
          ctx->stage != MESA_SHADER_FRAGMENT && !ctx->key->is_helper && !(ctx->out && ctx->out->uses_ray_traversal);
}

/* A sample for the sample-issue schedule. AGX3 encodes a storage-image read as
 * the same native SMP as a texture fetch (Apple's texture.read), so it has
 * the same latency to hide and is batched the same way. */
static bool
ilp_is_sample(const agx_context *ctx, const agx_instr *I)
{
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       (ctx->stage == MESA_SHADER_FRAGMENT || ilp_dynamic_caching(ctx)))
      return ilp_agx3b_sample_relocatable(I);

   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD ||
          (agx_isa_is_agx3(ctx->key->dev.encoding) &&
           I->op == AGX_OPCODE_IMAGE_LOAD);
}

/* What the sample-issue schedule moves up: samples, and with `loads` device
 * and threadgroup local loads too (see agx_ilp_schedule). */
static bool
ilp_is_hoisted(const agx_context *ctx, const agx_instr *I, bool loads)
{
   return ilp_is_sample(ctx, I) ||
          (loads && (I->op == AGX_OPCODE_DEVICE_LOAD ||
                     I->op == AGX_OPCODE_LOCAL_LOAD));
}

static unsigned
ilp_latency(const agx_context *ctx, const agx_instr *I, unsigned alu,
            unsigned load, bool sfu_ilp, bool vertex_sfu_ilp)
{
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_LOCAL_ATOMIC:
      return load;
   case AGX_OPCODE_RSQRT:
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble)
         return MAX2(3 * alu, 5u);
      if ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
           !ctx->is_preamble &&
           ((vertex_sfu_ilp && ctx->stage == MESA_SHADER_VERTEX) ||
            ctx->stage == MESA_SHADER_COMPUTE)) ||
          (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
           !ctx->key->dev.emit_agx3d) ||
          sfu_ilp)
         return 3 * alu;
      return alu;
   case AGX_OPCODE_SRSQRT:
      return sfu_ilp ? 3 * alu : alu;
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_2:
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble)
         return MAX2(2 * alu, 4u);
      if ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
           !ctx->is_preamble &&
           ((vertex_sfu_ilp && ctx->stage == MESA_SHADER_VERTEX) ||
            ctx->stage == MESA_SHADER_COMPUTE)) ||
          (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
           !ctx->key->dev.emit_agx3d) ||
          sfu_ilp)
         return 2 * alu;
      return alu;
   case AGX_OPCODE_PERSP_RCP_AGX3:
   case AGX_OPCODE_SINC_AGX3:
      return sfu_ilp ? 2 * alu : alu;
   case AGX_OPCODE_SPLIT:
      return 0;
   default:
      return alu;
   }
}

static signed
ilp_max_pressure(struct sched_node **order, unsigned n,
                 const BITSET_WORD *live_end, BITSET_WORD *scratch,
                 size_t live_bytes)
{
   memcpy(scratch, live_end, live_bytes);
   signed pressure = 0, max_pressure = 0;
   for (unsigned i = n; i-- > 0;) {
      pressure += calculate_pressure_delta_dense(order[i]->instr, scratch);
      max_pressure = MAX2(pressure, max_pressure);
      sched_liveness_update_dense(scratch, order[i]->instr);
   }
   return max_pressure;
}

static signed
ilp_ra_reserved_halves(const agx_context *ctx)
{
   /* Round odd reservations (such as r0l for any_cf) up to a 32-bit alignment
    * boundary so 32-bit / vector allocations above it are accounted for. */
   return (signed)ALIGN_POT(agx_reserved_registers(ctx), 2);
}

/* Allocator-compatible register demand (in 16-bit halves) for an ordered
 * instruction slice, matching agx_calc_register_demand(): power-of-two vector
 * widths, reserved low registers, preload/export floors, and late-kill
 * sources overlapping destinations. */
static signed
ilp_order_ra_demand(const agx_context *ctx, struct sched_node **order,
                    unsigned n, const BITSET_WORD *live_end,
                    const uint8_t *ra_size16, BITSET_WORD *scratch,
                    size_t live_bytes)
{
   memcpy(scratch, live_end, live_bytes);
   signed live_after = ilp_ra_reserved_halves(ctx);
   unsigned v;
   BITSET_FOREACH_SET(v, scratch, ctx->alloc)
      live_after += ra_size16[v];

   signed max_demand = live_after;
   for (unsigned i = n; i-- > 0;) {
      const agx_instr *I = order[i]->instr;
      if (I->op == AGX_OPCODE_PHI)
         continue;

      signed killed_w = 0;
      agx_foreach_ssa_src(I, src) {
         bool dupe = false;
         for (unsigned k = 0; k < src; ++k) {
            if (agx_is_equiv(I->src[k], I->src[src])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !BITSET_TEST(scratch, I->src[src].value))
            killed_w += ra_size16[I->src[src].value];
      }

      signed read_dest_w = 0, unread_dest_w = 0;
      agx_foreach_ssa_dest(I, d) {
         const unsigned dv = I->dest[d].value;
         if (BITSET_TEST(scratch, dv))
            read_dest_w += ra_size16[dv];
         else
            unread_dest_w += ra_size16[dv];
      }

      signed demand_at_i = live_after + unread_dest_w + killed_w;
      if (I->op == AGX_OPCODE_PRELOAD) {
         signed floor = (signed)(I->src[0].value + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         signed floor = (signed)(I->imm + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      }
      max_demand = MAX2(max_demand, demand_at_i);

      live_after = live_after - read_dest_w + killed_w;
      sched_liveness_update_dense(scratch, I);
      max_demand = MAX2(max_demand, live_after);
   }
   return max_demand;
}

static signed
ilp_block_ra_demand(agx_context *ctx, agx_block *block,
                    const uint8_t *ra_size16, void *memctx)
{
   const unsigned live_words = BITSET_WORDS(ctx->alloc);
   BITSET_WORD live_stack[BITSET_WORDS(2048)];
   BITSET_WORD *live = live_words <= ARRAY_SIZE(live_stack)
                          ? live_stack
                          : ralloc_array(memctx, BITSET_WORD, live_words);
   if (!live)
      return 0;
   memset(live, 0, live_words * sizeof(BITSET_WORD));

   signed live_after = ilp_ra_reserved_halves(ctx);
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(live, v);
      live_after += ra_size16[v];
   }

   signed max_demand = live_after;
   agx_foreach_instr_in_block_rev(block, I) {
      if (I->op == AGX_OPCODE_PHI)
         continue;

      signed killed_w = 0;
      agx_foreach_ssa_src(I, src) {
         bool dupe = false;
         for (unsigned k = 0; k < src; ++k) {
            if (agx_is_equiv(I->src[k], I->src[src])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !BITSET_TEST(live, I->src[src].value))
            killed_w += ra_size16[I->src[src].value];
      }

      signed read_dest_w = 0, unread_dest_w = 0;
      agx_foreach_ssa_dest(I, d) {
         const unsigned dv = I->dest[d].value;
         if (BITSET_TEST(live, dv))
            read_dest_w += ra_size16[dv];
         else
            unread_dest_w += ra_size16[dv];
      }

      signed demand_at_i = live_after + unread_dest_w + killed_w;
      if (I->op == AGX_OPCODE_PRELOAD) {
         signed floor = (signed)(I->src[0].value + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         signed floor = (signed)(I->imm + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      }
      max_demand = MAX2(max_demand, demand_at_i);

      live_after = live_after - read_dest_w + killed_w;
      sched_liveness_update_dense(live, I);
      max_demand = MAX2(max_demand, live_after);
   }
   if (live != live_stack)
      ralloc_free(live);
   return max_demand;
}

static bool
ilp_tile_store_live_fits(const BITSET_WORD *live, unsigned alloc,
                         const uint8_t *tile_width,
                         const uint64_t *preload_mask, unsigned bank,
                         unsigned reserved, unsigned *peak_out)
{
   unsigned buckets[4] = {0};
   unsigned exact_halves = 0;
   unsigned extra_halves = 0;
   uint64_t busy = reserved >= 64 ? ~0ULL :
                   (reserved ? ((1ULL << reserved) - 1ULL) : 0ULL);
   unsigned v;
   BITSET_FOREACH_SET(v, live, alloc) {
      if (preload_mask)
         busy |= preload_mask[v];
      const unsigned w = tile_width[v];
      if (!w)
         continue;
      exact_halves += w;
      const unsigned aligned = util_next_power_of_two(w);
      if (aligned <= 8)
         buckets[util_logbase2(aligned)]++;
      else
         extra_halves += aligned;
   }
   if (exact_halves > *peak_out)
      *peak_out = exact_halves;
   if (exact_halves > bank || extra_halves > 0)
      return false;
   for (int b = 3; b >= 0; --b) {
      const unsigned align = 1u << b;
      const uint64_t mask = (1ULL << align) - 1ULL;
      for (unsigned k = 0; k < buckets[b]; ++k) {
         bool placed = false;
         for (unsigned pos = 0; pos + align <= bank; pos += align) {
            if ((busy & (mask << pos)) == 0) {
               busy |= mask << pos;
               placed = true;
               break;
            }
         }
         if (!placed)
            return false;
      }
   }
   return true;
}

static unsigned
ilp_tile_store_bank_demand(struct sched_node **order, unsigned n,
                           const BITSET_WORD *live_end, BITSET_WORD *scratch,
                           unsigned alloc, const uint8_t *tile_width,
                           const uint64_t *preload_mask,
                           unsigned bank, unsigned reserved, bool *overflows)
{
   memcpy(scratch, live_end, BITSET_WORDS(alloc) * sizeof(BITSET_WORD));
   unsigned peak = 0;
   bool ovf = !ilp_tile_store_live_fits(scratch, alloc, tile_width,
                                        preload_mask, bank, reserved, &peak);
   for (unsigned i = n; i-- > 0;) {
      sched_liveness_update_dense(scratch, order[i]->instr);
      ovf |= !ilp_tile_store_live_fits(scratch, alloc, tile_width,
                                       preload_mask, bank, reserved, &peak);
   }
   *overflows = ovf;
   return peak;
}

/* On AGX3, ST_TILE reads its payload from a bounded low-register bank
 * (agx3_tile_store_bank(), 16/32/64 halves) with natural power-of-two
 * alignment above agx_reserved_registers(). Reject any candidate schedule
 * whose simultaneously live ST_TILE payloads overflow that bank (when the
 * original order fits, or with higher peak demand than the original order). */
static bool
ilp_tile_store_bank_overflows(agx_context *ctx, struct sched_node **nodes,
                              struct sched_node **order, unsigned n,
                              const BITSET_WORD *live_end,
                              BITSET_WORD *scratch, void *memctx)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble)
      return false;

   /* A split channel takes its vector's register, and RA places the whole
    * vector of a stored channel in the bank (see low_gpr in agx_ra()): a
    * per-sample reload of an R32 target stores channel 0 of each eight-half
    * 2D_MS texel fetch. Count the vector while it is live, not only the
    * stored channel. */
   uint8_t *tile_width = NULL;
   agx_index *split_parent = NULL;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_SPLIT && I->src[0].type == AGX_INDEX_NORMAL &&
          I->src[0].value < ctx->alloc) {
         if (!split_parent) {
            split_parent =
               rzalloc_array(memctx, agx_index, MAX2(ctx->alloc, 1));
            if (!split_parent)
               return true;
         }
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value < ctx->alloc)
               split_parent[I->dest[d].value] = I->src[0];
         }
      }
      if (I->op != AGX_OPCODE_ST_TILE || I->src[0].type != AGX_INDEX_NORMAL ||
          I->src[0].value >= ctx->alloc)
         continue;
      if (!tile_width) {
         tile_width = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
         if (!tile_width) {
            ralloc_free(split_parent);
            return true;
         }
      }
      tile_width[I->src[0].value] = agx_index_size_16(I->src[0]);
      if (split_parent && split_parent[I->src[0].value].type ==
                             AGX_INDEX_NORMAL) {
         const agx_index vec = split_parent[I->src[0].value];
         tile_width[vec.value] =
            MAX2(tile_width[vec.value], agx_index_size_16(vec));
      }
   }
   ralloc_free(split_parent);
   if (!tile_width)
      return false;

   const unsigned bank = agx3_tile_store_bank(ctx);
   const unsigned reserved = agx_reserved_registers(ctx);
   uint64_t *preload_mask = NULL;
   if (bank <= 64) {
      agx_foreach_instr_global(ctx, I) {
         if (I->op != AGX_OPCODE_PRELOAD ||
             I->dest[0].type != AGX_INDEX_NORMAL ||
             I->dest[0].value >= ctx->alloc ||
             I->src[0].type != AGX_INDEX_REGISTER)
            continue;
         const unsigned start = I->src[0].value;
         const unsigned sz = agx_index_size_16(I->src[0]);
         if (start >= bank)
            continue;
         const unsigned end = MIN2(start + sz, bank);
         if (!preload_mask) {
            preload_mask = rzalloc_array(memctx, uint64_t, MAX2(ctx->alloc, 1));
            if (!preload_mask) {
               ralloc_free(tile_width);
               return true;
            }
         }
         preload_mask[I->dest[0].value] |=
            BITFIELD64_RANGE(start, end - start);
      }
   }
   bool before_ovf = false, after_ovf = false;
   const unsigned before_peak = ilp_tile_store_bank_demand(
      nodes, n, live_end, scratch, ctx->alloc, tile_width, preload_mask, bank,
      reserved, &before_ovf);
   const unsigned after_peak = ilp_tile_store_bank_demand(
      order, n, live_end, scratch, ctx->alloc, tile_width, preload_mask, bank,
      reserved, &after_ovf);
   ralloc_free(preload_mask);
   ralloc_free(tile_width);
   return after_ovf && (!before_ovf || after_peak > before_peak);
}

/*
 * Loop-exit compare placement.
 *
 * On Apple's own loop, moving the `icmp` next to its
 * `cndlt` keeps only 38% of Apple's advantage over Mesa, and Mesa's order
 * (counter work at the end) keeps 8%; Apple's order puts the counter's
 * update and compare `sll, xor, srl, c+i, i++, icmp, xor, iadd, iadd, xor,
 * x+=, cndlt` exactly five instructions ahead of the CND.
 *
 * Rule, applied to the order the ILP scheduler produced for a loop block
 * whose trailing control flow is an integer compare T:
 *  - the cone of T = the block's instructions T's sources depend on; it must
 *    be small (<= 3) and depend only on values from outside the block (the
 *    counter increment, not the loop's main chain);
 *  - readers = cone-independent instructions with no in-block dependency
 *    that read a value the cone also reads from outside the block (the old
 *    counter, e.g. c+i), kept just ahead of the cone so both uses of the old
 *    value end together;
 *  - everything else keeps its relative order, and the group [readers, cone]
 *    goes where `distance` of those instructions still follow it, or earlier
 *    if one of them uses a group result. The packer's early compare then
 *    emits T's compare right after the cone.
 * This is placement by dependency and distance, not a pattern: nothing
 * depends on the shift/xor opcodes. Pressure is checked by the caller. */
#define AGX_EXIT_COMPARE_DISTANCE 5

static bool
ilp_defines(const agx_instr *I, unsigned ssa)
{
   agx_foreach_ssa_dest(I, d) {
      if (I->dest[d].value == ssa)
         return true;
   }
   return false;
}

/* Whether a DAG edge from `user` to `producer` carries data. The others only
 * order the two (memory order, uniform-file access), and the later one may
 * issue on the next cycle. */
static bool
ilp_reads_result(const agx_instr *user, const agx_instr *producer)
{
   agx_foreach_ssa_src(user, s) {
      if (ilp_defines(producer, user->src[s].value))
         return true;
   }
   return false;
}

/* Values produced by a non-phi instruction of this block. Phis stay at the
 * top and their values count as loop inputs. */
static bool
ilp_block_value(struct sched_node **nodes, unsigned n, unsigned ssa)
{
   for (unsigned k = 0; k < n; ++k) {
      if (nodes[k]->instr->op != AGX_OPCODE_PHI &&
          ilp_defines(nodes[k]->instr, ssa))
         return true;
   }
   return false;
}

static bool
ilp_place_exit_compare(agx_block *block, struct sched_node **nodes,
                       struct sched_node **order, unsigned n,
                       const struct util_dynarray *dependents, void *memctx)
{
   const unsigned distance = AGX_EXIT_COMPARE_DISTANCE;

   agx_instr *T = agx_last_instr(block);
   if (!T || (T->op != AGX_OPCODE_IF_ICMP && T->op != AGX_OPCODE_WHILE_ICMP &&
              T->op != AGX_OPCODE_BREAK_IF_ICMP))
      return false;

   bool *cone = rzalloc_array(memctx, bool, n);
   bool *group = rzalloc_array(memctx, bool, n);
   if (!cone || !group)
      return false;

   unsigned cone_n = 0;
   agx_foreach_ssa_src(T, s) {
      for (unsigned i = 0; i < n; ++i) {
         if (!cone[i] && nodes[i]->instr->op != AGX_OPCODE_PHI &&
             ilp_defines(nodes[i]->instr, T->src[s].value)) {
            cone[i] = true;
            cone_n++;
         }
      }
   }
   if (cone_n == 0)
      return false;

   /* Close over in-block dependencies other than phis. */
   for (bool grew = true; grew;) {
      grew = false;
      for (unsigned i = 0; i < n; ++i) {
         if (!cone[i])
            continue;
         util_dynarray_foreach(&nodes[i]->dag.edges, struct dag_edge, edge) {
            const struct sched_node *child =
               (const struct sched_node *)edge->child;
            if (child->instr->op != AGX_OPCODE_PHI && !cone[child->index]) {
               cone[child->index] = true;
               cone_n++;
               grew = true;
            }
         }
      }
   }
   if (cone_n > 3)
      return false;

   /* Readers: other instructions whose only in-block dependencies are phis
    * and which read a loop input the cone also reads (the old counter). */
   unsigned readers = 0;
   for (unsigned j = 0; j < n; ++j) {
      group[j] = cone[j];
      if (cone[j] || nodes[j]->instr->op == AGX_OPCODE_PHI)
         continue;
      bool independent = true;
      util_dynarray_foreach(&nodes[j]->dag.edges, struct dag_edge, edge) {
         const struct sched_node *child = (const struct sched_node *)edge->child;
         independent &= child->instr->op == AGX_OPCODE_PHI;
      }
      if (!independent)
         continue;
      bool shares = false;
      agx_foreach_ssa_src(nodes[j]->instr, sj) {
         const unsigned v = nodes[j]->instr->src[sj].value;
         if (ilp_block_value(nodes, n, v))
            continue;
         for (unsigned i = 0; i < n && !shares; ++i) {
            if (!cone[i])
               continue;
            agx_foreach_ssa_src(nodes[i]->instr, si)
               shares |= nodes[i]->instr->src[si].value == v;
         }
      }
      if (shares && readers < 2) {
         group[j] = true;
         readers++;
      }
   }

   struct sched_node **rest = rzalloc_array(memctx, struct sched_node *, n);
   struct sched_node **grp = rzalloc_array(memctx, struct sched_node *, n);
   struct sched_node **out = rzalloc_array(memctx, struct sched_node *, n);
   if (!rest || !grp || !out)
      return false;
   unsigned nr = 0, ng = 0, phis = 0;
   /* Readers first, then the cone, each in the scheduled order. */
   for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned i = 0; i < n; ++i) {
         const unsigned idx = order[i]->index;
         if (group[idx] && cone[idx] == (pass == 1))
            grp[ng++] = order[i];
      }
   }
   for (unsigned i = 0; i < n; ++i) {
      if (!group[order[i]->index]) {
         phis += order[i]->instr->op == AGX_OPCODE_PHI;
         rest[nr++] = order[i];
      }
   }

   const unsigned movable = nr - phis;
   unsigned p = phis + (movable > distance ? movable - distance : 0);
   for (unsigned q = 0; q < nr; ++q) {
      bool uses_group = false;
      for (unsigned g = 0; g < ng && !uses_group; ++g) {
         util_dynarray_foreach(&dependents[grp[g]->index], unsigned, d)
            uses_group |= *d == rest[q]->index;
      }
      if (uses_group) {
         p = MIN2(p, q);
         break;
      }
   }
   /* Phis stay first; a group user among them means no valid placement. */
   if (p < phis)
      return false;

   unsigned k = 0;
   for (unsigned i = 0; i < p; ++i)
      out[k++] = rest[i];
   for (unsigned i = 0; i < ng; ++i)
      out[k++] = grp[i];
   for (unsigned i = p; i < nr; ++i)
      out[k++] = rest[i];
   assert(k == n);

   bool changed = false;
   for (unsigned i = 0; i < n; ++i) {
      changed |= out[i] != order[i];
      order[i] = out[i];
   }
   return changed;
}

/*
 * Pixel-wait placement.
 *
 * WAIT_PIX has no SSA result; the list scheduler above gives it an ALU
 * latency and ranks it by the critical path to the tile access it guards, so
 * it tends to be hoisted as early as its barrier edges allow. In the colour
 * block of the light fragment it placed the class-4 (write) wait twelve
 * instructions ahead of LSTCOL, and the class-8 (read) wait three ahead of
 * LLDCOL, so the in-order warp could block on the pixel protocol before
 * independent arithmetic. Apple's G17P fragments put each wait immediately
 * ahead of the tile access it orders (the class-8 wait right before LLDCOL,
 * the class-4 wait right before LSTCOL), which is also what the pressure
 * scheduler's own "sink wait_pix" heuristic does.
 *
 * Move each WAIT_PIX down to just before its first dependent in the chosen
 * order. It only moves later, never past anything that depends on it, and
 * every instruction it depends on stays earlier, so all DAG edges hold.
 */
static void
ilp_sink_pixel_waits(struct sched_node **order, unsigned n,
                     const struct util_dynarray *dependents)
{
   for (unsigned p = 0; p < n; ++p) {
      if (order[p]->instr->op != AGX_OPCODE_WAIT_PIX)
         continue;

      const unsigned w = order[p]->index;
      unsigned q = p + 1;
      for (; q < n; ++q) {
         bool depends = false;
         util_dynarray_foreach(&dependents[w], unsigned, d)
            depends |= *d == order[q]->index;
         if (depends)
            break;
      }

      /* No dependent inside the block: leave it where it is. */
      if (q == n || q == p + 1)
         continue;

      struct sched_node *wait = order[p];
      memmove(&order[p], &order[p + 1], (q - 1 - p) * sizeof(order[0]));
      order[q - 1] = wait;
      /* The instruction now at p has not been examined yet. */
      --p;
   }
}

enum ilp_alu_pipe {
   ILP_PIPE_OTHER = 0,
   ILP_PIPE_F16,
   ILP_PIPE_F32,
   ILP_PIPE_SCIB,
   ILP_PIPE_IC,
};

static enum ilp_alu_pipe
ilp_instr_pipe(const agx_instr *I, bool split_int_pipes)
{
   switch (I->op) {
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
      return ILP_PIPE_F16;
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
      return ILP_PIPE_F32;
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMPSEL:
      return ILP_PIPE_SCIB;
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
      return split_int_pipes ? ILP_PIPE_IC : ILP_PIPE_SCIB;
   default:
      return ILP_PIPE_OTHER;
   }
}

/* True only for pure integer/bitwise/control/SSA ops so no FP, SFU, conversion,
 * matrix, subgroup, or memory instruction can ever qualify for AGX3B compute
 * integer-ALU loop lookahead or IC/SCIB pipe splitting. */
static bool
ilp_is_pure_int_loop_op(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_ICMP:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
   case AGX_OPCODE_SIGNEXT:
   case AGX_OPCODE_NOT:
   case AGX_OPCODE_INTL:
   case AGX_OPCODE_MOV_IMM:
   case AGX_OPCODE_MOV:
   case AGX_OPCODE_PHI:
   case AGX_OPCODE_COLLECT:
   case AGX_OPCODE_SPLIT:
   case AGX_OPCODE_SWAP:
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_JMP_EXEC_NONE_AFTER:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_BEGIN_CF:
   case AGX_OPCODE_BREAK:
   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_UNIT_TEST:
      return true;
   default:
      return false;
   }
}

/* Mark hoisted loads feeding SSA value v as consumed, walking through any
 * transitive COLLECT chains (which regroup split/collected channels without
 * consuming them). */
static void
ilp_mark_consumed_ssa(unsigned v, const int *load_node,
                      agx_instr *const *collect_def, bool *consumed,
                      unsigned *consumed_loads)
{
   const int l = load_node[v];
   if (l >= 0) {
      if (!consumed[l]) {
         consumed[l] = true;
         (*consumed_loads)++;
      }
      return;
   }
   const agx_instr *col = collect_def[v];
   if (!col)
      return;
   agx_foreach_ssa_src(col, cj) {
      ilp_mark_consumed_ssa(col->src[cj].value, load_node, collect_def,
                            consumed, consumed_loads);
   }
}

static bool
ilp_schedule_block(agx_context *ctx, agx_block *block, void *memctx,
                   bool native_uniforms, unsigned alu_latency,
                   unsigned load_latency, signed slack, signed cap,
                   const uint8_t *size16, bool place_exit_compare,
                   bool order_edges_free, signed fwd_cap,
                   unsigned hoist_samples, bool hoist_past_writes,
                   bool hoist_loads, bool loads_in_flight, bool interleave_alu,
                   bool split_int_pipes, bool interleave_in_flight,
                   bool chained_loads, bool sfu_ilp, bool pin_tile_loads,
                   bool strict_ra_cap, bool vertex_sfu_ilp,
                   struct sched_dag_state *dag_state)
{
   /* Nothing allocated here is used after the next call: keep one call's worth
    * alive, since several of the arrays below have an entry for every value in
    * the shader. */
   ralloc_free(dag_state->scratch);
   dag_state->scratch = ralloc_context(memctx);
   memctx = dag_state->scratch;

   struct util_dynarray all;
   util_dynarray_init(&all, memctx);
   struct dag *dag = create_dag(ctx, block, memctx, native_uniforms, &all,
                                dag_state, hoist_past_writes,
                                chained_loads && hoist_loads && loads_in_flight);
   if (!dag)
      return false;

   const unsigned n = util_dynarray_num_elements(&all, struct sched_node *);
   if (n < 3)
      return false;
   struct sched_node **nodes = all.data;

   if (pin_tile_loads) {
      bool has_load = false;
      unsigned last_load = 0;
      for (unsigned i = 0; i < n; ++i) {
         const enum agx_opcode op = nodes[i]->instr->op;
         if (op == AGX_OPCODE_LD_TILE || op == AGX_OPCODE_TEXTURE_SAMPLE ||
             op == AGX_OPCODE_TEXTURE_LOAD || op == AGX_OPCODE_IMAGE_LOAD) {
            last_load = i;
            has_load = true;
         }
      }
      if (has_load) {
         /* Keep the prefix through the last tile/texture read in pressure order
          * so loads and their immediate format conversions never hoist across
          * each other, reorder across a preceding WAIT_PIX, or grow live load
          * state; schedule the post-load SFU/ALU body strictly inside the
          * block's register granule. */
         for (unsigned i = 1; i <= last_load; ++i)
            add_dep(nodes[i], nodes[i - 1]);
         for (unsigned i = last_load + 1; i < n; ++i)
            add_dep(nodes[i], nodes[last_load]);
      }
   }

   unsigned *ndeps = rzalloc_array(memctx, unsigned, n);
   unsigned *height = rzalloc_array(memctx, unsigned, n);
   unsigned *ready = rzalloc_array(memctx, unsigned, n);
   const unsigned ready_words = BITSET_WORDS(n);
   BITSET_WORD ready_bits_stack[BITSET_WORDS(2048)];
   BITSET_WORD *ready_bits =
      ready_words <= ARRAY_SIZE(ready_bits_stack)
         ? ready_bits_stack
         : ralloc_array(memctx, BITSET_WORD, ready_words);
   bool *has_alu_dep = rzalloc_array(memctx, bool, n);
   struct util_dynarray *dependents =
      rzalloc_array(memctx, struct util_dynarray, n);
   struct sched_node **order = rzalloc_array(memctx, struct sched_node *, n);
   if (!ndeps || !height || !ready || !ready_bits || !has_alu_dep ||
       !dependents || !order)
      return false;
   memset(ready_bits, 0, ready_words * sizeof(BITSET_WORD));

   for (unsigned i = 0; i < n; ++i)
      util_dynarray_init(&dependents[i], memctx);

   /* Edges run from a dependent (parent) to its dependency (child). */
   for (unsigned i = 0; i < n; ++i) {
      util_dynarray_foreach(&nodes[i]->dag.edges, struct dag_edge, edge) {
         const struct sched_node *child = (const struct sched_node *)edge->child;
         ndeps[i]++;
         util_dynarray_append(&dependents[child->index], i);
      }
   }

   /* Dependents always follow their dependencies in the original order, so
    * a reverse sweep computes the critical-path height. */
   for (unsigned i = n; i-- > 0;) {
      const unsigned lat =
         ilp_latency(ctx, nodes[i]->instr, alu_latency, load_latency, sfu_ilp,
                     vertex_sfu_ilp);
      unsigned h = lat;
      util_dynarray_foreach(&dependents[i], unsigned, d) {
         const bool data = !order_edges_free ||
            ilp_reads_result(nodes[*d]->instr, nodes[i]->instr);
         h = MAX2(h, (data ? lat : 1) + height[*d]);
      }
      height[i] = h;
   }

   /* With hoist_samples, the order is the original one except that each
    * sample, together with the instructions it depends on, moves up as far as
    * its dependencies allow, at most hoist_samples samples ahead of the
    * first unissued one. first_sample[i] is the ordinal of the first sample
    * that node i feeds (itself for a sample). */
   unsigned *first_sample = NULL;
   unsigned issued_samples = 0;
   /* With hoist_past_writes the window instead starts at the number of
    * memory writes already issued: a copy loop then keeps hoist_samples
    * reads in flight ahead of the write that consumes the oldest one. */
   unsigned issued_writes = 0;
   if (hoist_samples) {
      first_sample = rzalloc_array(memctx, unsigned, n);
      if (!first_sample)
         return false;
      unsigned ordinal = 0;
      for (unsigned i = 0; i < n; ++i) {
         first_sample[i] =
            ilp_is_hoisted(ctx, nodes[i]->instr, hoist_loads) ? ordinal++ : ~0u;
      }
      for (unsigned i = n; i-- > 0;) {
         util_dynarray_foreach(&dependents[i], unsigned, d)
            first_sample[i] = MIN2(first_sample[i], first_sample[*d]);
      }
   }

   /* With a register cap, track pressure forward: a value defined in this
    * block occupies its halves from its definition until its last use here,
    * or to the end when it is live out. Values from earlier blocks are not
    * counted, so the cap applies to what this block adds. While the cap is
    * reached, prefer instructions that define nothing (stores) and then the
    * smallest definitions; the final check below still measures the result
    * exactly. */
   unsigned *uses_left = NULL;
   bool *dies = NULL;
   signed live = 0;
   signed eff_fwd_cap = fwd_cap;
   if (fwd_cap > 0) {
      uses_left = rzalloc_array(memctx, unsigned, ctx->alloc);
      dies = rzalloc_array(memctx, bool, ctx->alloc);
      if (!uses_left || !dies)
         return false;
      for (unsigned i = 0; i < n; ++i) {
         agx_foreach_ssa_src(nodes[i]->instr, si)
            uses_left[nodes[i]->instr->src[si].value]++;
         agx_foreach_ssa_dest(nodes[i]->instr, d) {
            dies[nodes[i]->instr->dest[d].value] =
               !u_sparse_bitset_test(&block->live_out,
                                     nodes[i]->instr->dest[d].value);
         }
      }
      /* Trailing control flow keeps its operands alive. */
      agx_foreach_instr_in_block(block, I) {
         if (!instr_after_logical_end(I))
            continue;
         agx_foreach_ssa_src(I, si)
            dies[I->src[si].value] = false;
      }
      /* Loop-carried PHIs in loop headers are already live on block entry; do
       * not charge live ones against the forward budget for temporaries added
       * inside this block. Dead PHIs contribute 0 net live halves, and non-loop
       * merge PHIs keep the original fwd_cap brake intact. */
      if (block->loop_header) {
         for (unsigned i = 0; i < n; ++i) {
            if (nodes[i]->instr->op != AGX_OPCODE_PHI)
               continue;
            agx_foreach_ssa_dest(nodes[i]->instr, d) {
               const unsigned v = nodes[i]->instr->dest[d].value;
               if (uses_left[v] > 0 || !dies[v])
                  eff_fwd_cap += agx_index_size_16(nodes[i]->instr->dest[d]);
            }
         }
      }
   }

   /* With loads_in_flight, the window starts at the number of hoisted loads
    * whose results something scheduled has already read, so it bounds the
    * loads in flight. Counting the loads issued instead lets every issued
    * load extend the window, which hoists all of the block's loads to its
    * top. */
   const bool in_flight = hoist_samples && loads_in_flight;
   unsigned consumed_loads = 0;
   int *load_node = NULL;
   agx_instr **collect_def = NULL;
   bool *consumed = NULL;
   if (in_flight) {
      load_node = ralloc_array(memctx, int, MAX2(ctx->alloc, 1));
      collect_def = rzalloc_array(memctx, agx_instr *, MAX2(ctx->alloc, 1));
      consumed = rzalloc_array(memctx, bool, n);
      if (!load_node || !collect_def || !consumed)
         return false;
      for (unsigned v = 0; v < ctx->alloc; ++v)
         load_node[v] = -1;
      for (unsigned i = 0; i < n; ++i) {
         if (ilp_is_hoisted(ctx, nodes[i]->instr, hoist_loads)) {
            agx_foreach_ssa_dest(nodes[i]->instr, d)
               load_node[nodes[i]->instr->dest[d].value] = i;
         } else if (nodes[i]->instr->op == AGX_OPCODE_SPLIT &&
                    nodes[i]->instr->src[0].type == AGX_INDEX_NORMAL) {
            const unsigned sv = nodes[i]->instr->src[0].value;
            const int l = load_node[sv];
            if (l >= 0) {
               agx_foreach_ssa_dest(nodes[i]->instr, d)
                  load_node[nodes[i]->instr->dest[d].value] = l;
            } else if (collect_def[sv]) {
               agx_instr *col = collect_def[sv];
               bool exact_channels = col->nr_srcs == nodes[i]->instr->nr_dests;
               if (exact_channels) {
                  agx_foreach_ssa_dest(nodes[i]->instr, d) {
                     if (agx_index_size_16(col->src[d]) !=
                         agx_index_size_16(nodes[i]->instr->dest[d])) {
                        exact_channels = false;
                        break;
                     }
                  }
               }
               if (exact_channels) {
                  agx_foreach_ssa_dest(nodes[i]->instr, d) {
                     if (col->src[d].type != AGX_INDEX_NORMAL)
                        continue;
                     const unsigned cv = col->src[d].value;
                     const unsigned dv = nodes[i]->instr->dest[d].value;
                     if (load_node[cv] >= 0)
                        load_node[dv] = load_node[cv];
                     else if (collect_def[cv])
                        collect_def[dv] = collect_def[cv];
                  }
               } else {
                  agx_foreach_ssa_dest(nodes[i]->instr, d)
                     collect_def[nodes[i]->instr->dest[d].value] = col;
               }
            }
         } else if (nodes[i]->instr->op == AGX_OPCODE_COLLECT) {
            bool from_load = false;
            agx_foreach_ssa_src(nodes[i]->instr, si) {
               const unsigned sv = nodes[i]->instr->src[si].value;
               if (load_node[sv] >= 0 || collect_def[sv]) {
                  from_load = true;
                  break;
               }
            }
            if (from_load) {
               agx_foreach_ssa_dest(nodes[i]->instr, d)
                  collect_def[nodes[i]->instr->dest[d].value] = nodes[i]->instr;
            }
         }
      }
   }

   unsigned ready_count = 0;
   for (unsigned i = 0; i < n; ++i) {
      if (ndeps[i] == 0) {
         BITSET_SET(ready_bits, i);
         ready_count++;
      }
   }

   unsigned cycle = 0;
   unsigned ic_ready = 0;
   bool changed = false;
   enum ilp_alu_pipe prev_pipe = ILP_PIPE_OTHER;
   for (unsigned step = 0; step < n; ++step) {
      if (ready_count == 0)
         return false; /* cycle in the DAG: leave the block alone */

      int best = -1;
      unsigned best_t = 0;
      signed best_grow = 0;
      signed best_dest_grow = 0;
      bool best_fits = true;
      unsigned i;
      BITSET_FOREACH_SET(i, ready_bits, n) {
         unsigned t = MAX2(ready[i], cycle);
         if (split_int_pipes && ilp_instr_pipe(nodes[i]->instr, true) == ILP_PIPE_IC)
            t = MAX2(t, ic_ready);
         signed dest_grow = 0;
         signed grow = 0;
         if (fwd_cap > 0) {
            const agx_instr *I = nodes[i]->instr;
            agx_foreach_ssa_dest(I, d)
               dest_grow += agx_index_size_16(I->dest[d]);
            grow = dest_grow;
            agx_foreach_ssa_src(I, si) {
               const unsigned v = I->src[si].value;
               if (!dies[v])
                  continue;
               unsigned occ = 0;
               bool seen_before = false;
               agx_foreach_ssa_src(I, sj) {
                  if (I->src[sj].value == v) {
                     if (sj < si) {
                        seen_before = true;
                        break;
                     }
                     occ++;
                  }
               }
               if (!seen_before && uses_left[v] == occ)
                  grow -= agx_index_size_16(I->src[si]);
            }
         }
         const bool fits =
            fwd_cap <= 0 || grow <= 0 || live + grow <= eff_fwd_cap;
         bool better;
         if (best < 0)
            better = true;
         else if (fits != best_fits)
            better = fits;
         else if (!fits && grow != best_grow)
            better = grow < best_grow;
         else if (hoist_samples) {
            const unsigned window =
               (hoist_past_writes ? issued_writes
                : in_flight       ? consumed_loads
                                  : issued_samples) +
               hoist_samples;
            const bool hoist_i = first_sample[i] < window;
            const bool hoist_b = first_sample[best] < window;
            if (hoist_i != hoist_b)
               better = hoist_i;
            else if (hoist_i && in_flight && !chained_loads &&
                     first_sample[i] != first_sample[best])
               /* Within a flat in-flight load window, prefer issuing the
                * earlier load ordinal ahead of downstream consumers whose
                * memory-ordering edges also place them inside the window. */
               better = first_sample[i] < first_sample[best];
            else if (interleave_in_flight && t != best_t &&
                     ((in_flight && chained_loads && hoist_i) ||
                      (!hoist_i && first_sample[i] == ~0u &&
                       first_sample[best] == ~0u)))
               /* Among ready work inside the hoist window of a two-level
                * indirect load chain (such as an independent outer load vs an
                * ALU consumer stalled on an earlier load) or ready work that
                * consumes no load, prefer what is ready earlier. */
               better = t < best_t;
            else
               better = false;
         } else if (pin_tile_loads) {
            /* Latency-driven interleaving with pressure-order tie-breaking:
             * fill SFU stall cycles with the earliest ready independent work
             * without hoisting unrelated consumers across the block. When
             * generous headroom remains below the forward cap, break
             * equal-ready ties by critical-path height so symmetric multi-
             * channel SFU chains launch together. */
            if (t != best_t)
               better = t < best_t;
            else if (fwd_cap > 0 && live + 12 <= eff_fwd_cap)
               better = height[i] > height[best];
            else
               better = false;
         } else if (!interleave_alu) {
            better = t < best_t || (t == best_t && height[i] > height[best]);
         } else if (t != best_t) {
            better = t < best_t;
         } else if (height[i] > height[best] + alu_latency ||
                    height[best] > height[i] + alu_latency) {
            /* Keep strictly longer dependency chains ahead of shorter work so
             * the critical path never stalls behind unrelated leaves. */
            better = height[i] > height[best];
         } else {
            /* Among ready instructions within one ALU latency of each other:
             * 1. Alternate ALU execution pipes (F16 / F32 / integer) so
             *    mixed-precision loops interleave functional units and avoid
             *    long homogeneous bursts that evict shared cached operands.
             * 2. Prefer consuming a ready in-block result over launching an
             *    unbounded wave of independent producers, keeping producer-to-
             *    consumer distance within the hardware register cache. */
            const enum ilp_alu_pipe pi = ilp_instr_pipe(nodes[i]->instr, split_int_pipes);
            const enum ilp_alu_pipe pb = ilp_instr_pipe(nodes[best]->instr, split_int_pipes);
            const bool alt_i =
               prev_pipe != ILP_PIPE_OTHER && pi != ILP_PIPE_OTHER &&
               pi != prev_pipe;
            const bool alt_b =
               prev_pipe != ILP_PIPE_OTHER && pb != ILP_PIPE_OTHER &&
               pb != prev_pipe;
            const bool dep_i = has_alu_dep[i];
            const bool dep_b = has_alu_dep[best];
            if (alt_i != alt_b)
               better = alt_i;
            else if (dep_i != dep_b)
               better = dep_i;
            else if (dep_i && ready[i] != ready[best])
               better = ready[i] < ready[best];
            else
               better = height[i] > height[best];
         }
         if (better) {
            best = i;
            best_t = t;
            best_grow = grow;
            best_dest_grow = dest_grow;
            best_fits = fits;
         }
      }

      BITSET_CLEAR(ready_bits, best);
      ready_count--;
      prev_pipe = ilp_instr_pipe(nodes[best]->instr, split_int_pipes);
      if (split_int_pipes && prev_pipe == ILP_PIPE_IC)
         ic_ready = best_t + 2;

      if (fwd_cap > 0) {
         const agx_instr *B = nodes[best]->instr;
         live += best_dest_grow;
         agx_foreach_ssa_src(B, si) {
            const unsigned v = B->src[si].value;
            if (--uses_left[v] == 0 && dies[v])
               live -= agx_index_size_16(B->src[si]);
         }
         agx_foreach_ssa_dest(B, d) {
            const unsigned v = B->dest[d].value;
            if (uses_left[v] == 0 && dies[v])
               live -= agx_index_size_16(B->dest[d]);
         }
      }

      order[step] = nodes[best];
      issued_samples += ilp_is_hoisted(ctx, nodes[best]->instr, hoist_loads);
      if (in_flight && nodes[best]->instr->op != AGX_OPCODE_SPLIT &&
          nodes[best]->instr->op != AGX_OPCODE_COLLECT) {
         agx_foreach_ssa_src(nodes[best]->instr, si) {
            ilp_mark_consumed_ssa(nodes[best]->instr->src[si].value, load_node,
                                  collect_def, consumed, &consumed_loads);
         }
      }
      issued_writes += nodes[best]->instr->op == AGX_OPCODE_IMAGE_WRITE ||
                       nodes[best]->instr->op == AGX_OPCODE_DEVICE_STORE;
      changed |= (unsigned)best != step;
      /* A split only renames the vector it reads; it issues no instruction. */
      cycle = best_t + (nodes[best]->instr->op != AGX_OPCODE_SPLIT);
      const bool best_is_phi =
         interleave_alu && nodes[best]->instr->op == AGX_OPCODE_PHI;
      const unsigned lat =
         best_is_phi ? 0 : ilp_latency(ctx, nodes[best]->instr, alu_latency,
                                       load_latency, sfu_ilp, vertex_sfu_ilp);
      util_dynarray_foreach(&dependents[best], unsigned, d) {
         const bool data = !order_edges_free ||
            ilp_reads_result(nodes[*d]->instr, nodes[best]->instr);
         if (--ndeps[*d] == 0) {
            BITSET_SET(ready_bits, *d);
            ready_count++;
         }
         ready[*d] = MAX2(ready[*d], best_t + (data ? lat : 1));
         if (interleave_alu && !best_is_phi &&
             ilp_reads_result(nodes[*d]->instr, nodes[best]->instr))
            has_alu_dep[*d] = true;
      }
   }
   /* The ILP order itself counts as a change from the source order. */
   for (unsigned i = 0; i < n; ++i)
      changed |= order[i]->index != i;
   if (place_exit_compare &&
       ilp_place_exit_compare(block, nodes, order, n, dependents, memctx)) {
      changed = false;
      for (unsigned i = 0; i < n; ++i)
         changed |= order[i]->index != i;
   }
   if (agx_isa_is_agx3(ctx->key->dev.encoding)) {
      ilp_sink_pixel_waits(order, n, dependents);
      changed = false;
      for (unsigned i = 0; i < n; ++i)
         changed |= order[i]->index != i;
   }
   if (!changed)
      return false;

   /* Live set at the logical end: walk back over the trailing control-flow
    * and export instructions, which stay where they are. */
   const unsigned live_words = BITSET_WORDS(ctx->alloc);
   const size_t live_bytes = live_words * sizeof(BITSET_WORD);
   BITSET_WORD live_end_stack[BITSET_WORDS(2048)];
   BITSET_WORD scratch_stack[BITSET_WORDS(2048)];
   BITSET_WORD *live_end = live_words <= ARRAY_SIZE(live_end_stack)
                              ? live_end_stack
                              : ralloc_array(memctx, BITSET_WORD, live_words);
   BITSET_WORD *scratch = live_words <= ARRAY_SIZE(scratch_stack)
                             ? scratch_stack
                             : ralloc_array(memctx, BITSET_WORD, live_words);
   if (!live_end || !scratch)
      return false;
   memset(live_end, 0, live_bytes);
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
      BITSET_SET(live_end, v);
   agx_instr *first_after = NULL;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I)) {
         first_after = I;
         break;
      }
   }
   if (first_after) {
      agx_foreach_instr_in_block_rev(block, I) {
         sched_liveness_update_dense(live_end, I);
         if (I == first_after)
            break;
      }
   }

   /* Both peaks are relative to the values live at the logical end. The cap
    * bounds the registers the block needs, which includes those values: they
    * hold their registers through the whole block. */
   const signed before =
      ilp_max_pressure(nodes, n, live_end, scratch, live_bytes);
   const signed after =
      ilp_max_pressure(order, n, live_end, scratch, live_bytes);
   signed live_past_end = 0;
   if (cap > 0) {
      unsigned v;
      BITSET_FOREACH_SET(v, live_end, ctx->alloc)
         live_past_end += size16[v];
   }
   if (strict_ra_cap) {
      const signed ra_before = size16 ? ilp_order_ra_demand(
         ctx, nodes, n, live_end, size16, scratch, live_bytes) : -1;
      const signed ra_after = size16 ? ilp_order_ra_demand(
         ctx, order, n, live_end, size16, scratch, live_bytes) : -1;
      if (after > before + slack)
         return false;
      if (size16) {
         if (ra_after > ra_before + slack || (cap > 0 && ra_after > cap))
            return false;
      } else if (cap > 0 && live_past_end + after > cap) {
         return false;
      }
   } else if (sfu_ilp
                 ? (after > before + slack || (cap > 0 && live_past_end + after > cap))
                 : (after > before + slack && (cap <= 0 || live_past_end + after > cap))) {
      return false;
   }

   if (ilp_tile_store_bank_overflows(ctx, nodes, order, n, live_end, scratch,
                                     memctx))
      return false;

   for (unsigned i = 0; i < n; ++i)
      agx_remove_instruction(order[i]->instr);
   for (unsigned i = 0; i < n; ++i) {
      if (first_after)
         list_addtail(&order[i]->instr->link, &first_after->link);
      else
         list_addtail(&order[i]->instr->link, &block->instructions);
   }
   return true;
}

/* Only pure-ALU loop bodies are interleaved. Offline, scheduling the
 * crossos bw_copy grid-stride loops (vector device loads and stores) grew
 * that kernel from 23 to 39 GPR halves; the xorshift loops the issue-rate gap
 * was measured on contain no memory access. */
static bool
ilp_block_has_memory(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      switch (I->op) {
      case AGX_OPCODE_DEVICE_LOAD:
      case AGX_OPCODE_DEVICE_STORE:
      case AGX_OPCODE_ATOMIC:
      case AGX_OPCODE_LOCAL_LOAD:
      case AGX_OPCODE_LOCAL_STORE:
      case AGX_OPCODE_LOCAL_ATOMIC:
      case AGX_OPCODE_TEXTURE_LOAD:
      case AGX_OPCODE_TEXTURE_SAMPLE:
      case AGX_OPCODE_IMAGE_LOAD:
      case AGX_OPCODE_IMAGE_WRITE:
      case AGX_OPCODE_STACK_LOAD:
      case AGX_OPCODE_STACK_STORE:
      case AGX_OPCODE_LD_TILE:
      case AGX_OPCODE_ST_TILE:
      case AGX_OPCODE_BLOCK_IMAGE_STORE:
         return true;
      default:
         break;
      }
   }
   return false;
}

/* A block that writes images or device memory. On M5 such a block whose
 * reads are reorderable samples is a copy loop: Mesa's pressure order puts
 * each write right after its read, so the program waits on one read at a
 * time, while Apple's compiler issues several reads ahead of their writes
 * (native725 vs_copy: four SMP, then four IMGWCI per iteration). */
static bool
ilp_block_writes_memory(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_IMAGE_WRITE || I->op == AGX_OPCODE_DEVICE_STORE)
         return true;
   }
   return false;
}

static unsigned
ilp_block_samples(const agx_context *ctx, const agx_block *block)
{
   unsigned samples = 0;
   agx_foreach_instr_in_block(block, I)
      samples += ilp_is_sample(ctx, I);
   return samples;
}

static bool
ilp_agx2_shadow_block(const agx_context *ctx, const agx_block *block)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2)
      return false;

   unsigned compares = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->shadow &&
          ++compares >= AGX_ILP_FS_MIN_SAMPLES)
         return true;
   }
   return false;
}

static unsigned
ilp_block_sfu_ops(const agx_block *block, bool include_agx3_sfu)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I) {
      switch (I->op) {
      case AGX_OPCODE_RSQRT:
      case AGX_OPCODE_RCP:
      case AGX_OPCODE_LOG2:
      case AGX_OPCODE_EXP2:
      case AGX_OPCODE_SIN_PT_2:
         n++;
         break;
      case AGX_OPCODE_SINC_AGX3:
      case AGX_OPCODE_SRSQRT:
         if (include_agx3_sfu)
            n++;
         break;
      default:
         break;
      }
   }
   return n;
}

static bool
ilp_block_has_wait_pix_or_zs(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_WAIT_PIX ||
          I->op == AGX_OPCODE_ZS_EMIT ||
          I->op == AGX_OPCODE_ZS_EMIT_AGX3)
         return true;
   }
   return false;
}

static unsigned
ilp_block_compute_loads(const agx_block *block, unsigned *device_loads)
{
   unsigned local_loads = 0;
   *device_loads = 0;
   agx_foreach_instr_in_block(block, I) {
      *device_loads += I->op == AGX_OPCODE_DEVICE_LOAD;
      local_loads += I->op == AGX_OPCODE_LOCAL_LOAD;
   }
   return *device_loads + local_loads;
}

/* True when a compute block contains a two-level indirect load chain where a
 * device/local load consumes an SSA value derived from an earlier device/local
 * load in the same block. */
static bool
ilp_block_has_chained_loads(const agx_context *ctx, const agx_block *block,
                            void *memctx)
{
   bool *from_load = rzalloc_array(memctx, bool, MAX2(ctx->alloc, 1));
   if (!from_load)
      return false;

   bool chained = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;

      bool reads_load = false;
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].value < ctx->alloc && from_load[I->src[s].value]) {
            reads_load = true;
            break;
         }
      }

      const bool is_load = I->op == AGX_OPCODE_DEVICE_LOAD ||
                           I->op == AGX_OPCODE_LOCAL_LOAD;
      if (is_load && reads_load) {
         chained = true;
         break;
      }

      if (is_load || reads_load) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value < ctx->alloc)
               from_load[I->dest[d].value] = true;
         }
      }
   }

   ralloc_free(from_load);
   return chained;
}

/* Register halves the block's sample results occupy together. */
static unsigned
ilp_block_sample_halves(const agx_context *ctx, const agx_block *block)
{
   unsigned halves = 0;
   agx_foreach_instr_in_block(block, I) {
      if (!ilp_is_sample(ctx, I))
         continue;
      agx_foreach_ssa_dest(I, d)
         halves += agx_index_size_16(I->dest[d]);
   }
   return halves;
}

/* Reads a copy block keeps in flight ahead of the write consuming the oldest
 * one: Apple's vs_copy issues four SMP before its four IMGWCI. */
#define AGX_ILP_M5_COPY_SAMPLES 4

/* Samples a geometry-side M5 loop block needs for the sample-issue schedule.
 * Its pressure order otherwise places each sample right before its first use,
 * so the block waits for them one at a time; Apple issues a loop body's
 * samples ahead of the consumers (native robust_loop witness). */
#define AGX_ILP_M5_LOOP_MIN_SAMPLES 2

static bool
ilp_copy_block(const agx_context *ctx, const agx_block *block)
{
   return ilp_block_samples(ctx, block) >= AGX_ILP_FS_MIN_SAMPLES &&
          ilp_block_writes_memory(block);
}

/* A fully unrolled copy loop addresses each texel with its own constant
 * coordinate, defined once ahead of the loop and so live across the whole
 * body: 64 constants held 128 of the 150 halves of the 64x64 vs_copy loop,
 * leaving no registers within its occupancy bucket for reads in flight.
 * Rematerialize such constants in the copy block, ahead of their first use
 * there (Apple computes these coordinates in the loop, with IADD). */
static bool
ilp_sink_copy_constants(agx_context *ctx, agx_block *block,
                      agx_instr **defs, agx_block **def_blocks, void *memctx)
{
   unsigned *remap = rzalloc_array(memctx, unsigned, MAX2(ctx->alloc, 1));
   if (!remap)
      return false;

   const unsigned old_alloc = ctx->alloc;
   bool progress = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      if (I->op == AGX_OPCODE_PHI)
         continue;
      agx_foreach_ssa_src(I, s) {
         const unsigned v = I->src[s].value;
         if (v >= old_alloc || !defs[v] || def_blocks[v] == block ||
             defs[v]->op != AGX_OPCODE_MOV_IMM ||
             (defs[v]->dest[0].size != AGX_SIZE_16 &&
              defs[v]->dest[0].size != AGX_SIZE_32))
            continue;
         if (!remap[v]) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_index t = agx_temp_like(ctx, defs[v]->dest[0]);
            agx_mov_imm_to(&b, t, defs[v]->imm);
            remap[v] = t.value;
         }
         agx_index replacement = I->src[s];
         replacement.value = remap[v];
         I->src[s] = replacement;
         progress = true;
      }
   }
   return progress;
}

/* Schedule only a small, explicit arithmetic/tile domain. Schedule-class
 * NONE alone is not a purity guarantee (e.g. DOORBELL and texture ops).
 * SSA operands expose all data dependencies; physical register accesses and
 * uniform writes stay on the original schedule. */
static bool
ilp_single_tile_blend(const agx_context *ctx, const agx_block *block)
{
   if (ctx->stage != MESA_SHADER_FRAGMENT)
      return false;

   unsigned loads = 0, stores = 0, load_target = 0, store_target = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      switch (I->op) {
      case AGX_OPCODE_LD_TILE:
         if (I->sample_groups)
            return false;
         ++loads;
         load_target = I->colour_target;
         break;
      case AGX_OPCODE_ST_TILE:
         ++stores;
         store_target = I->colour_target;
         break;
      case AGX_OPCODE_PHI:
      case AGX_OPCODE_WAIT_PIX:
      case AGX_OPCODE_MOV:
      case AGX_OPCODE_MOV_IMM:
      case AGX_OPCODE_SPLIT:
      case AGX_OPCODE_COLLECT:
      case AGX_OPCODE_BITOP:
      case AGX_OPCODE_BFI:
      case AGX_OPCODE_BFEIL:
      case AGX_OPCODE_IADD:
      case AGX_OPCODE_CONVERT:
      case AGX_OPCODE_FADD:
      case AGX_OPCODE_FMUL:
      case AGX_OPCODE_FFMA:
      case AGX_OPCODE_FLTNORM_AGX3:
      case AGX_OPCODE_NORMFLT_AGX3:
         break;
      default:
         return false;
      }
      agx_foreach_dest(I, d) {
         if (I->dest[d].type != AGX_INDEX_NORMAL &&
             I->dest[d].type != AGX_INDEX_NULL)
            return false;
      }
      agx_foreach_src(I, src) {
         if (I->src[src].type == AGX_INDEX_REGISTER)
            return false;
      }
   }
   return loads == 1 && stores == 1 && load_target == store_target;
}

static bool
ilp_block_has_discard_or_zs(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_SAMPLE_MASK ||
          I->op == AGX_OPCODE_SAMPLE_MASK_AGX3 ||
          I->op == AGX_OPCODE_ZS_EMIT ||
          I->op == AGX_OPCODE_ZS_EMIT_AGX3)
         return true;
   }
   return false;
}

/* True when WAIT_PIX precedes any texture sample/load or image load in the
 * block (e.g. a fragment shader interlock critical section), including
 * non-relocatable forms such as 3D samples, where hoisting could move a sample
 * ahead of WAIT_PIX. Trailing epilog WAIT_PIX emitted before st_tile after all
 * samples is unaffected. */
static bool
ilp_block_has_wait_pix_before_sample(const agx_block *block)
{
   bool saw_wait_pix = false;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_WAIT_PIX)
         saw_wait_pix = true;
      else if (saw_wait_pix && (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                                I->op == AGX_OPCODE_TEXTURE_LOAD ||
                                I->op == AGX_OPCODE_IMAGE_LOAD))
         return true;
   }
   return false;
}

/* True for AGX3B fragment blocks with multiple SFU operations paired with
 * either multi-RT on-chip tile reads (deferred tile 1x and MSAA PIXINFO loops)
 * or a single texture read (such as single-source tonemapping), and no other
 * memory traffic, interlocks, or barriers. Blocks with >= 2 texture samples
 * stay on the multi-sample hoist path below. Pinning the load/sample prefix
 * and scheduling the post-load body strictly inside the block's register
 * granule hides SFU latency without hoisting loads, crossing a preceding
 * WAIT_PIX, or crossing a register allocation boundary. */
static bool
ilp_agx3b_tile_read_sfu_block(const agx_context *ctx, const agx_block *block)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble ||
       ctx->any_interlock || ilp_block_has_discard_or_zs(block))
      return false;

   unsigned tile_loads = 0;
   unsigned samples = 0;
   unsigned sfu_ops = 0;
   bool saw_wait_pix = false;
   bool saw_non_read_wait_pix = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      switch (I->op) {
      case AGX_OPCODE_LD_TILE:
         /* Allow the standard tile-read wait (writeout == 0x8) ahead of
          * LD_TILE since pin_tile_loads pins 0..last_load in exact order;
          * bail on any other WAIT_PIX (such as a 0xC interlock) before
          * LD_TILE. */
         if (I->sample_groups || saw_non_read_wait_pix)
            return false;
         tile_loads++;
         break;
      case AGX_OPCODE_TEXTURE_SAMPLE:
      case AGX_OPCODE_TEXTURE_LOAD:
         if (saw_wait_pix)
            return false;
         samples++;
         break;
      case AGX_OPCODE_ST_TILE:
         break;
      case AGX_OPCODE_WAIT_PIX:
         saw_wait_pix = true;
         if (I->writeout != 0x8)
            saw_non_read_wait_pix = true;
         break;
      case AGX_OPCODE_RSQRT:
      case AGX_OPCODE_RCP:
      case AGX_OPCODE_LOG2:
      case AGX_OPCODE_EXP2:
      case AGX_OPCODE_SIN_PT_2:
         sfu_ops++;
         break;
      case AGX_OPCODE_DEVICE_LOAD:
      case AGX_OPCODE_DEVICE_STORE:
      case AGX_OPCODE_ATOMIC:
      case AGX_OPCODE_LOCAL_LOAD:
      case AGX_OPCODE_LOCAL_STORE:
      case AGX_OPCODE_LOCAL_ATOMIC:
      case AGX_OPCODE_IMAGE_LOAD:
      case AGX_OPCODE_IMAGE_WRITE:
      case AGX_OPCODE_STACK_LOAD:
      case AGX_OPCODE_STACK_STORE:
      case AGX_OPCODE_BLOCK_IMAGE_STORE:
         return false;
      default: {
         const enum agx_schedule_class cls =
            agx_opcodes_info[I->op].schedule_class;
         if (cls == AGX_SCHEDULE_CLASS_LOAD ||
             cls == AGX_SCHEDULE_CLASS_STORE ||
             cls == AGX_SCHEDULE_CLASS_ATOMIC ||
             cls == AGX_SCHEDULE_CLASS_BARRIER)
            return false;
         break;
      }
      }
   }
   if (tile_loads >= 2 && samples == 0 && sfu_ops >= 3)
      return true;
   return tile_loads == 0 && samples == 1 && sfu_ops >= 3;
}

/* M5 compute sample-issue budget: register halves kept free below an
 * occupancy bucket for allocation alignment, and the register file size. */
#define AGX_ILP_M5_OCCUPANCY_MARGIN 8
/* Minimum register headroom (one vec4 texture return) required inside the
 * current occupancy tier before hoisting M5 fragment samples. */
#define AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM 8
#define AGX_ILP_M5_MAX_HALVES 256
/* Halves a program needs free below the top of its occupancy step for the
 * in-flight device-load windows (at least this many). */
#define AGX_ILP_M5_LOAD_HEADROOM 16

/* Register count up to which an M5 compute block may grow to keep device
 * loads in flight, for a program whose estimated peak is program_peak halves,
 * or 0 when such blocks keep the issue-order schedule. The loads stay inside
 * the occupancy step the program is in, AGX_ILP_M5_OCCUPANCY_MARGIN below its
 * top, as register allocation lands a few halves above the estimate. A
 * program with fewer than AGX_ILP_M5_LOAD_HEADROOM halves free below the top
 * of its step keeps the issue-order schedule, since allocation can then cross
 * into the next step even when the estimate does not grow; so does a program
 * in the last step, where crossing the top spills.
 */
int
agx_ilp_m5_device_load_cap(int program_peak)
{
   if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > AGX_ILP_M5_MAX_HALVES)
      return 0;

   const int step_top =
      agx_occupancy_for_register_count(program_peak).max_registers;
   if (program_peak + AGX_ILP_M5_LOAD_HEADROOM > step_top ||
       step_top >= AGX_ILP_M5_MAX_HALVES)
      return 0;

   return step_top - AGX_ILP_M5_OCCUPANCY_MARGIN;
}

/* Absolute peak register pressure of a block in source order, in halves:
 * its live-out values plus the relative peak walking back from them. */
static signed
ilp_block_peak(agx_context *ctx, agx_block *block, const uint8_t *size16,
               void *memctx)
{
   const unsigned live_words = BITSET_WORDS(ctx->alloc);
   BITSET_WORD live_stack[BITSET_WORDS(2048)];
   BITSET_WORD *live = live_words <= ARRAY_SIZE(live_stack)
                          ? live_stack
                          : ralloc_array(memctx, BITSET_WORD, live_words);
   if (!live)
      return 0;
   memset(live, 0, live_words * sizeof(BITSET_WORD));
   signed out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(live, v);
      out += size16[v];
   }
   signed pressure = 0, peak = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      pressure += calculate_pressure_delta_dense(I, live);
      peak = MAX2(peak, pressure);
      sched_liveness_update_dense(live, I);
   }
   if (live != live_stack)
      ralloc_free(live);
   return out + peak;
}

static signed
ilp_static_compute_cap(const agx_context *ctx)
{
   unsigned tpw = (!ctx->nir || ctx->nir->info.workgroup_size_variable)
                     ? 1024
                     : ctx->nir->info.workgroup_size[0] *
                          ctx->nir->info.workgroup_size[1] *
                          ctx->nir->info.workgroup_size[2];
   if (!tpw)
      tpw = 1024;
   unsigned static_max = agx_max_registers_for_occupancy(tpw);
   return static_max > AGX_ILP_M5_OCCUPANCY_MARGIN
             ? (signed)(static_max - AGX_ILP_M5_OCCUPANCY_MARGIN)
             : 0;
}

/* Highest occupancy step inside AGX3B's 192-half register file (also matching
 * the 2D_MS_ARRAY cap in RA). */
#define AGX_ILP_AGX3B_MAX_HALVES 184

/* Compute the largest AGX3B register budget (in halves, minus occupancy margin)
 * that cannot lose thread occupancy because threadgroup (shared) memory already
 * caps resident workgroups per core (32 KiB per core). Returns 0 when shared
 * memory does not constrain occupancy or workgroup size is variable. */
static signed
ilp_agx3b_shmem_free_cap(const agx_context *ctx)
{
   if (!ctx->nir || ctx->nir->info.workgroup_size_variable ||
       ctx->nir->info.shared_size == 0)
      return 0;
   const uint64_t tpw = (uint64_t)ctx->nir->info.workgroup_size[0] *
                        ctx->nir->info.workgroup_size[1] *
                        ctx->nir->info.workgroup_size[2];
   if (!tpw || tpw > 1024)
      return 0;
   const unsigned max_wgs = MAX2(1u, 32768u / ctx->nir->info.shared_size);
   const uint64_t shmem_threads = (uint64_t)max_wgs * tpw;
   if (shmem_threads >= 1024)
      return 0;
   const unsigned free_regs =
      agx_max_registers_for_occupancy((unsigned)shmem_threads);
   const signed cap = MIN2((signed)free_regs, AGX_ILP_AGX3B_MAX_HALVES) -
                      AGX_ILP_M5_OCCUPANCY_MARGIN;
   return cap > 0 ? cap : 0;
}

static signed
agx_ilp_agx3b_compute_granule_cap(signed peak)
{
   if (peak <= 0 || peak > 256)
      return 0;

   signed top;
   if (peak <= 48)
      top = 48;
   else if (peak <= 96)
      top = 96;
   else
      top = (signed)agx_occupancy_for_register_count((unsigned)peak)
               .max_registers;

   /* Caller passes allocator-compatible demand (power-of-two vector widths,
    * aligned reserved low registers, preload/export floors, and late-kill
    * overlaps), so a 4-half margin covers remaining packing slack without
    * crossing any granule or occupancy boundary. */
   const signed margin = 4;
   return peak + margin <= top ? top - margin : 0;
}

/* First AGX3B hardware register-file granule (48 halves = r0l..r23h,
 * max_reg <= 47). Small SFU-heavy fragment blocks stay strictly inside this
 * granule so RA keeps nr_gprs <= 48 and concurrent TA/FS overlap does not
 * lose a hardware granule. */
#define AGX_ILP_AGX3B_GRANULE_HALVES     48
#define AGX_ILP_AGX3B_TILE_GRANULE_CAP   (AGX_ILP_AGX3B_GRANULE_HALVES - 10)
#define AGX_ILP_AGX3B_TILE_FWD_FLOOR     (AGX_ILP_AGX3B_GRANULE_HALVES / 2)
#define AGX_ILP_AGX3B_TILE_FWD_MIN       (AGX_ILP_AGX3B_TILE_FWD_FLOOR - 6)
#define AGX_ILP_AGX3B_SAMPLE_GRANULE_CAP (AGX_ILP_AGX3B_GRANULE_HALVES - 4)
#define AGX_ILP_AGX3B_SAMPLE_GRANULE_FWD (AGX_ILP_AGX3B_GRANULE_HALVES - 6)

/* Keep AGX3B vertex-loop load/SFU ILP strictly inside the shader's current
 * occupancy step: preserve the 48-half Dynamic Caching granule while
 * program_peak + margin <= 48, otherwise use the real 104-half 1024-thread
 * occupancy step (eliminating the 41..48 and 89..96 dead zones) and never
 * cross an occupancy boundary. */
static signed
agx_ilp_agx3b_vertex_cap(signed program_peak, unsigned budget)
{
   const signed max_halves =
      MIN2((signed)budget, AGX_ILP_AGX3B_MAX_HALVES);
   if (program_peak < 0 ||
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > max_halves)
      return 0;

   const signed step_top =
      agx_occupancy_for_register_count(program_peak).max_registers;
   signed bound = MIN2(step_top, max_halves);
   if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <=
       AGX_ILP_AGX3B_GRANULE_HALVES)
      bound = MIN2(bound, AGX_ILP_AGX3B_GRANULE_HALVES);
   if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > bound)
      return 0;

   return bound - AGX_ILP_M5_OCCUPANCY_MARGIN;
}

static signed
agx_ilp_agx3b_vertex_ra_cap(signed program_peak, signed program_ra_peak,
                            unsigned budget)
{
   const signed max_halves =
      MIN2((signed)budget, AGX_ILP_AGX3B_MAX_HALVES);
   if (program_ra_peak < 0 || program_ra_peak + 4 > max_halves)
      return 0;

   const signed step_top =
      agx_occupancy_for_register_count(program_ra_peak).max_registers;
   signed bound = MIN2(step_top, max_halves);
   if (program_peak >= 0 &&
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <=
          AGX_ILP_AGX3B_GRANULE_HALVES)
      bound = MIN2(bound, AGX_ILP_AGX3B_GRANULE_HALVES);
   if (program_ra_peak + 4 > bound)
      return 0;

   return bound - 4;
}
static int
agx_ilp_agx3b_fragment_max_halves(const agx_context *ctx)
{
   /* Respect narrower AGX3B cube-sample register budgets (matching
    * agx3_cube_register_budget in agx_register_allocate.c) so sample hoisting
    * cannot push a cube shader above its reduced register file. Because
    * agx3_reserve_cube_scratch runs after scheduling, cap cube-array and
    * bias-min samples conservatively at 112 halves and plain cube samples at
    * 160 halves (highest occupancy step inside the 176-half budget). */
   int max_halves = AGX_ILP_AGX3B_MAX_HALVES;
   agx_foreach_instr_global(ctx, I) {
      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->nr_srcs < 6 ||
          (I->dim != AGX_DIM_CUBE && I->dim != AGX_DIM_CUBE_ARRAY))
         continue;

      if (I->dim == AGX_DIM_CUBE_ARRAY ||
          I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN)
         max_halves = MIN2(max_halves, 112);
      else
         max_halves = MIN2(max_halves, 160);
   }
   return max_halves;
}

static signed
agx_ilp_agx3b_fragment_cap(agx_context *ctx, uint8_t **size16_out, void *memctx,
                           signed *program_peak_out)
{
   if (program_peak_out)
      *program_peak_out = 0;
   uint8_t *size16 = *size16_out;
   if (!size16) {
      size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      if (!size16)
         return 0;
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d)
            size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
      }
      *size16_out = size16;
   }

   signed program_peak = 0;
   agx_foreach_block(ctx, block)
      program_peak = MAX2(program_peak,
                          ilp_block_peak(ctx, block, size16, memctx));
   if (program_peak_out)
      *program_peak_out = program_peak;

   /* AGX2 fragments may issue independent samples together while the
    * enlarged live range still fits the full-occupancy register budget. */
   const int max_halves = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2
                             ? agx_max_registers_for_occupancy(1024)
                             : agx_ilp_agx3b_fragment_max_halves(ctx);
   if (program_peak < 0 ||
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > max_halves)
      return 0;

   const int step_top =
      agx_occupancy_for_register_count(program_peak).max_registers;
   const int bound = MIN2(step_top, max_halves);
   if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > bound)
      return 0;

   return bound - AGX_ILP_M5_OCCUPANCY_MARGIN;
}

/* Work within the shader's physical budget, retaining space for later
 * lowering, vector alignment and the allocator's late kills. The sample
 * issue path separately bounds forward pressure, and RA applies the ISA's
 * operand limits to the actual source and destination registers. */
/* Effective register budget enforced by register allocation for this shader.
 * Keep dynamic ILP scheduling inside any active RT or sampled-compute cap so
 * hoisting loads or samples does not expand live pressure past the budget RA
 * is about to enforce and trigger avoidable scratch spills. */
static unsigned
agx_ilp_effective_register_budget(agx_context *ctx)
{
   unsigned budget = agx3_register_budget(ctx);
   if (ctx->stage != MESA_SHADER_COMPUTE || ctx->is_preamble ||
       ctx->key->is_helper)
      return budget;

   if (ctx->out && ctx->out->uses_ray_traversal) {
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C)
         return MIN2(budget, AGX_M5_RT_REGISTER_BUDGET);
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->key->has_scratch)
         return MIN2(budget, AGX_AGX3B_RT_REGISTER_BUDGET);
   }

   /* Keep the ILP scheduler budget at TIGHT (144) rather than DENSE (136) so
    * load hoisting is not prematurely throttled before RA checks if the shader
    * fits at 136 halves. */
   unsigned level = MAX2(ctx->sampled_cap_level, AGX_SAMPLED_CAP_TIGHT);
   unsigned sampled_cap = agx_sampled_compute_cap_for_ctx(ctx, &level);
   if (sampled_cap && sampled_cap < budget)
      return sampled_cap;

   return budget;
}

static signed
ilp_dynamic_growth(signed program_peak, signed block_peak, unsigned budget,
                   unsigned window_halves)
{
   const signed cap = (signed)budget - AGX_ILP_FS_SAMPLE_SLACK;
   if (program_peak > cap)
      return 0;

   return MIN2(MAX2(cap - block_peak, 0), (signed)window_halves);
}

void
agx_ilp_schedule(agx_context *ctx)
{
   const unsigned alu_latency = AGX_ILP_ALU_LATENCY;

   agx_compute_liveness(ctx);
   void *memctx = ralloc_context(ctx);
   struct sched_dag_state dag_state = {0};

   bool native_uniforms = false;
   bool agx3b_frag_cap_ready = false;
   signed agx3b_frag_cap = 0;
   signed agx3b_frag_program_peak = 0;
   agx_foreach_instr_global(ctx, I) {
      native_uniforms |= native_uniform_write(I) ||
                         I->op == AGX_OPCODE_UNIFORM_STORE;
   }

   /* Loop bodies, single-tile blend blocks and constant programs: that is
    * where Apple's interleaving was measured to pay. Other straight-line code
    * keeps the pressure schedule (offline, scheduling it grew some meta
    * shaders' registers).
    * In structured AGX control flow a loop spans the source-order interval
    * from its header to the block holding the back edge. */
   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);
   bool *in_loop = rzalloc_array(memctx, bool, MAX2(nr_blocks, 1));
   if (!in_loop) {
      ralloc_free(memctx);
      return;
   }
   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (succ->loop_header && succ->index <= block->index) {
            for (unsigned i = succ->index; i <= block->index; ++i)
               in_loop[i] = true;
         }
      }
   }

   const bool is_agx3 = agx_isa_is_agx3(ctx->key->dev.encoding);
   const bool m5 = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C;
   const bool dynamic = ilp_dynamic_caching(ctx);
   const bool m5_compute =
      m5 && ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble;
   const bool shared_compute_loads =
      !ctx->is_preamble && ctx->stage == MESA_SHADER_COMPUTE &&
      !ctx->key->dev.emit_agx3d;
   /* Geometry-side stages use the sample schedule for copies and loop
    * samples, while other blocks retain their usual schedule below. */
   const bool geometry_copy = (m5 || dynamic) && !ctx->is_preamble &&
      ctx->stage != MESA_SHADER_COMPUTE &&
      ctx->stage != MESA_SHADER_FRAGMENT;
   /* Geometry copy blocks and compute copy loops use the sample schedule. */
   bool *copy_mode = rzalloc_array(memctx, bool, MAX2(nr_blocks, 1));
   if (!copy_mode) {
      ralloc_free(memctx);
      return;
   }
   bool any_copy = false;
   if (geometry_copy || m5_compute ||
       (dynamic && ctx->stage == MESA_SHADER_COMPUTE)) {
      agx_foreach_block(ctx, block) {
         if (block->index < nr_blocks &&
             (geometry_copy || in_loop[block->index]) &&
             ilp_copy_block(ctx, block)) {
            copy_mode[block->index] = true;
            any_copy = true;
         }
      }
   }
   if (any_copy) {
      agx_instr **defs = rzalloc_array(memctx, agx_instr *, MAX2(ctx->alloc, 1));
      agx_block **def_blocks =
         rzalloc_array(memctx, agx_block *, MAX2(ctx->alloc, 1));
      if (!defs || !def_blocks) {
         ralloc_free(memctx);
         return;
      }
      agx_foreach_block(ctx, block) {
         agx_foreach_instr_in_block(block, I) {
            agx_foreach_ssa_dest(I, d) {
               defs[I->dest[d].value] = I;
               def_blocks[I->dest[d].value] = block;
            }
         }
      }
      bool sunk = false;
      agx_foreach_block(ctx, block) {
         if (block->index < nr_blocks && copy_mode[block->index])
            sunk |= ilp_sink_copy_constants(ctx, block, defs, def_blocks, memctx);
      }
      if (sunk) {
         agx_dce(ctx, true);
         agx_compute_liveness(ctx);
      }
   }

   /* Geometry-side loop blocks with several samples and no memory writes:
    * after agx_nir_opt_sink_loop_sample_uses the robustness2 sampled_image
    * 3D vertex loop ends in a block holding two samples and the consumers of
    * all twelve; the pressure order placed those two samples late, behind
    * the consumers of the earlier ten, each completing on its own. */
   bool *loop_sample_mode = rzalloc_array(memctx, bool, MAX2(nr_blocks, 1));
   if (!loop_sample_mode) {
      ralloc_free(memctx);
      return;
   }
   if (geometry_copy) {
      agx_foreach_block(ctx, block) {
         if (block->index < nr_blocks && in_loop[block->index] &&
             !copy_mode[block->index] &&
             ilp_block_samples(ctx, block) >= AGX_ILP_M5_LOOP_MIN_SAMPLES)
            loop_sample_mode[block->index] = true;
      }
   }

   /* Keep the legacy fragment policy for shaders outside Dynamic Caching ILP. */
   const bool m5_fragment = m5 && !ctx->is_preamble &&
      ctx->stage == MESA_SHADER_FRAGMENT;
   const bool m5_fragment_ilp = m5_fragment && !ctx->key->dev.emit_agx3d;
   const bool m5_vertex_ilp = m5 && !ctx->key->dev.emit_agx3d &&
      !ctx->is_preamble && ctx->stage == MESA_SHADER_VERTEX;
   const bool agx3b_vertex_ilp =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      !ctx->is_preamble && ctx->stage == MESA_SHADER_VERTEX && dynamic;
   const bool agx3b_fragment_ilp =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      !ctx->is_preamble && ctx->stage == MESA_SHADER_FRAGMENT;

   uint8_t *size16 = NULL;
   uint8_t *ra_size16 = NULL;
   uint8_t *frag_step_ra_size16 = NULL;
   signed occupancy_cap = 0, load_cap = 0, program_peak = 0, program_ra_peak = 0;
   signed program_step_ra_peak = 0;
   const bool measure_peak =
      m5_compute || shared_compute_loads || geometry_copy || m5_fragment ||
      agx3b_fragment_ilp || agx3b_vertex_ilp;
   if (measure_peak || ctx->is_preamble) {
      size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      ra_size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      if (!size16 || !ra_size16) {
         ralloc_free(memctx);
         return;
      }
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d) {
            const uint8_t sz = agx_index_size_16(I->dest[d]);
            size16[I->dest[d].value] = sz;
            ra_size16[I->dest[d].value] = util_next_power_of_two(sz);
         }
      }
   }
   if ((m5_fragment_ilp || agx3b_fragment_ilp) && ra_size16) {
      frag_step_ra_size16 = ralloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      bool *is_vec4_tex = rzalloc_array(memctx, bool, MAX2(ctx->alloc, 1));
      if (frag_step_ra_size16 && is_vec4_tex) {
         memcpy(frag_step_ra_size16, ra_size16, MAX2(ctx->alloc, 1));
         agx_foreach_instr_global(ctx, I) {
            if (ilp_is_sample(ctx, I) && I->nr_dests >= 1 &&
                I->dest[0].type == AGX_INDEX_NORMAL &&
                agx_index_size_16(I->dest[0]) == 8 &&
                I->dest[0].value < ctx->alloc) {
               is_vec4_tex[I->dest[0].value] = true;
            }
         }
         agx_foreach_instr_global(ctx, I) {
            if (I->op != AGX_OPCODE_SPLIT || I->nr_srcs < 1 ||
                I->src[0].type != AGX_INDEX_NORMAL ||
                I->src[0].value >= ctx->alloc ||
                !is_vec4_tex[I->src[0].value])
               continue;
            unsigned sum = 0;
            int first = -1;
            agx_foreach_ssa_dest(I, d) {
               const unsigned dv = I->dest[d].value;
               if (dv < ctx->alloc) {
                  sum += frag_step_ra_size16[dv];
                  if (first < 0)
                     first = dv;
               }
            }
            /* Masked texture splits leave the remaining lanes of an 8-half
             * aligned vector slot blocked against other vec4 texture dests in
             * RA; account for the full 8-half slot while the channel is live. */
            if (first >= 0 && sum > 0 && sum < 8)
               frag_step_ra_size16[first] += 8 - sum;
         }
      } else {
         frag_step_ra_size16 = ra_size16;
      }
   }
   if (measure_peak) {
      agx_foreach_block(ctx, block) {
         program_peak = MAX2(program_peak,
                             ilp_block_peak(ctx, block, size16, memctx));
         program_ra_peak = MAX2(program_ra_peak,
                                ilp_block_ra_demand(ctx, block, ra_size16, memctx));
         if (frag_step_ra_size16) {
            program_step_ra_peak = MAX2(
               program_step_ra_peak,
               ilp_block_ra_demand(ctx, block, frag_step_ra_size16, memctx));
         }
      }
   }
   if (measure_peak && !dynamic && !agx3b_fragment_ilp) {
      /* Keep the original occupancy policy for static splits and traversal.
       * For M5 fragments, stay strictly inside the shader's current occupancy
       * step rather than rounding up into a lower-occupancy bucket when peak
       * is within AGX_ILP_M5_OCCUPANCY_MARGIN of a step boundary. */
      if (m5_fragment) {
         if (program_peak >= 0 &&
             program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= AGX_ILP_M5_MAX_HALVES) {
            const int step_top =
               agx_occupancy_for_register_count(program_peak).max_registers;
            if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= step_top)
               occupancy_cap = step_top - AGX_ILP_M5_OCCUPANCY_MARGIN;
         }
         load_cap = agx_ilp_m5_device_load_cap(program_peak);
      } else if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= AGX_ILP_M5_MAX_HALVES) {
         occupancy_cap = agx_occupancy_for_register_count(
            program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN).max_registers -
            AGX_ILP_M5_OCCUPANCY_MARGIN;
         load_cap = agx_ilp_m5_device_load_cap(program_peak);
         if (!is_agx3 && mesa_shader_stage_is_compute(ctx->stage)) {
            signed static_cap = ilp_static_compute_cap(ctx);
            occupancy_cap = MIN2(occupancy_cap, static_cap);
            load_cap = MIN2(load_cap, static_cap);
         }
      }
   }

   signed m5_ra_cap = 0;
   if (m5_fragment && !dynamic && program_ra_peak >= 0 &&
       program_ra_peak + 4 <= AGX_ILP_M5_MAX_HALVES) {
      const int ra_step_top =
         agx_occupancy_for_register_count(program_ra_peak).max_registers;
      if (program_ra_peak + 4 <= ra_step_top)
         m5_ra_cap = ra_step_top - 4;
   }
   const signed m5_frag_step_cap =
      (m5_fragment_ilp && occupancy_cap > 0 && m5_ra_cap > 0)
         ? MIN2(m5_ra_cap, occupancy_cap)
         : 0;
   const bool m5_frag_has_headroom =
      m5_frag_step_cap >=
      program_step_ra_peak + AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;

   signed agx3b_ra_cap = 0;
   if (agx3b_fragment_ilp && program_ra_peak >= 0) {
      const int max_halves = agx_ilp_agx3b_fragment_max_halves(ctx);
      if (program_ra_peak + 4 <= max_halves) {
         const int ra_step_top =
            agx_occupancy_for_register_count(program_ra_peak).max_registers;
         const int bound = MIN2(ra_step_top, max_halves);
         if (program_ra_peak + 4 <= bound)
            agx3b_ra_cap = bound - 4;
      }
   }

   const unsigned budget = dynamic ? agx3_register_budget(ctx) : 0;
   const unsigned load_budget =
      dynamic ? agx_ilp_effective_register_budget(ctx) : 0;
   const signed device_load_cap =
      shared_compute_loads ? agx_ilp_m5_device_load_cap(program_peak) : 0;
   /* Wider windows for two-level indirect load chains stay inside the
    * program's occupancy step, and that step ends where the register file
    * the allocator can use ends: AGX3B's file ends at half 191, inside the
    * table's 512-thread step, so a program already at the top of the file
    * has no step left to grow into, and growing it only spills. */
   const bool agx3b_compute =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble;
   signed chained_step_cap = 0;
   signed m5_cs_ra_cap = 0;
   if (shared_compute_loads) {
      const signed file_halves = is_agx3 ? (signed)agx_ilp_effective_register_budget(ctx)
                                         : AGX_ILP_M5_MAX_HALVES;
      if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= file_halves) {
         chained_step_cap =
            MIN2((signed)agx_occupancy_for_register_count(
                    program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN).max_registers,
                 file_halves) -
            AGX_ILP_M5_OCCUPANCY_MARGIN;
      }
      if ((m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d && dynamic &&
          program_ra_peak >= 0 && program_ra_peak + 4 <= file_halves) {
         const signed ra_step_top =
            MIN2((signed)agx_occupancy_for_register_count(program_ra_peak)
                    .max_registers,
                 file_halves);
         if (program_ra_peak + 4 <= ra_step_top)
            m5_cs_ra_cap = ra_step_top - 4;
      }
   }

   /* A compute loop that waits on many device loads every iteration may
    * grow its load windows into the occupancy step after the program's own,
    * as long as that step still holds one whole workgroup. */
   signed next_step_cap = 0;
   const signed next_step_max_halves =
      agx3b_compute ? AGX3B_NUM_REGS : AGX_ILP_M5_MAX_HALVES;
   if ((m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d && ctx->nir &&
       !ctx->nir->info.workgroup_size_variable &&
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN < next_step_max_halves) {
      const unsigned tpw = ctx->nir->info.workgroup_size[0] *
                           ctx->nir->info.workgroup_size[1] *
                           ctx->nir->info.workgroup_size[2];
      const struct agx_occupancy cur = agx_occupancy_for_register_count(
         program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN);
      if (cur.max_registers < (unsigned)next_step_max_halves) {
         const struct agx_occupancy next =
            agx_occupancy_for_register_count(cur.max_registers + 1);
         if (tpw && next.max_threads >= tpw) {
            next_step_cap =
               MIN2((signed)next.max_registers, next_step_max_halves) -
               AGX_ILP_M5_OCCUPANCY_MARGIN;
            if (dynamic)
               next_step_cap = MIN2(next_step_cap,
                                    (signed)budget - AGX_ILP_FS_SAMPLE_SLACK);
         }
      }
   }

   agx_foreach_block(ctx, block) {
      if (block->index >= nr_blocks)
         continue;
      /* M5 compute: only the occupancy-capped sample-issue schedule. Other
       * stages and generations hoist compute device/local loads inside their
       * occupancy step, while pure-ALU compute loops still take ALU ILP
       * scheduling below. */
      const bool copy = copy_mode[block->index];
      const bool loop_samples = loop_sample_mode[block->index];
      /* Device and local loads too, in and outside loops: the pressure order
       * places each right before its first use, so the block waits for one
       * load at a time, as it would for samples. A copy block keeps its own
       * schedule. Exclude G18G (AGX3C with emit_agx3d). */
      const bool compute_loads = shared_compute_loads && !copy;
      unsigned device_loads = 0;
      const unsigned loads =
         compute_loads ? ilp_block_compute_loads(block, &device_loads) : 0;
      const unsigned samples = ilp_block_samples(ctx, block);
      const bool small_loop_loads =
         compute_loads && in_loop[block->index] &&
         loads >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
         samples + loads < AGX_ILP_FS_MIN_SAMPLES &&
         device_load_cap > 0 &&
         (!ctx->nir || !ctx->nir->info.cs.has_cooperative_matrix);
      const bool take_compute_hoist =
         (m5_compute || copy || loop_samples) ||
         (dynamic && shared_compute_loads &&
          samples >= AGX_ILP_FS_MIN_SAMPLES) ||
         (compute_loads && (!in_loop[block->index] || loads) &&
          (samples + loads >= AGX_ILP_FS_MIN_SAMPLES || small_loop_loads));
      if (take_compute_hoist) {
         if ((!in_loop[block->index] || copy || loop_samples || loads ||
              (dynamic && samples >= AGX_ILP_FS_MIN_SAMPLES)) &&
             (samples + loads >=
                 (loop_samples ? AGX_ILP_M5_LOOP_MIN_SAMPLES
                               : AGX_ILP_FS_MIN_SAMPLES) ||
              small_loop_loads)) {
            const signed peak = ilp_block_peak(ctx, block, size16, memctx);
            const unsigned sample_halves = dynamic || loop_samples
               ? ilp_block_sample_halves(ctx, block) : 0;
            signed growth = dynamic
               ? ilp_dynamic_growth(program_peak, peak, budget,
                                    MIN2(sample_halves, AGX_ILP_FS_SAMPLE_HALVES) +
                                       AGX_ILP_FS_SAMPLE_SLACK)
               : MAX2(occupancy_cap - peak, 0);
            /* A loop block's samples otherwise complete one after another
             * on every iteration. Let the block hold all of its sample
             * results in flight, plus the fragment sample-issue slack for
             * their operands, even past the occupancy bucket (the
             * robustness2 3D vertex loop's last block: two vec4 results,
             * 21 halves of growth). */
            if (loop_samples && !dynamic)
               growth = MAX2(growth, sample_halves + AGX_ILP_FS_SAMPLE_SLACK);
            /* Compute loops already carry values across iterations. Bound
             * extra live state to the results of one window of vec4 samples.
             * The copy schedule has its own window and immediate consumers. */
            if (dynamic && !copy && in_loop[block->index] &&
                ctx->stage == MESA_SHADER_COMPUTE) {
               const unsigned vec4_halves = 4 * agx_size_align_16(AGX_SIZE_32);
               growth = MIN2(growth,
                  (signed)(AGX_ILP_FS_HOIST_SAMPLES * vec4_halves));
            }

            if (loads && (dynamic || load_cap > 0)) {
               /* Prefer to hoist a bounded window of loads ahead of the oldest
                * one no instruction has read yet, whichever first fits the
                * register budget. This ranks candidates; register
                * pressure and scoreboard waits remain what keeps the schedule
                * safe. Wider windows for indirect chains and AGX3B device
                * loads must fit inside the program's current occupancy step. */
               static const unsigned flat_windows[] = {12, 8, 6, 4, 2, 1};
               static const unsigned chained_windows[] = {12, 8, 4, 2, 1};
               const bool chained =
                  ctx->key->has_scratch &&
                  (!ctx->nir || !ctx->nir->info.internal) &&
                  ilp_block_has_chained_loads(ctx, block, memctx);
               const unsigned *windows =
                  chained ? chained_windows : flat_windows;
               const unsigned nwindows =
                  chained ? ARRAY_SIZE(chained_windows)
                          : ARRAY_SIZE(flat_windows);
               /* Allow room for the load window's operands and results. On
                * AGX3B compute, keep dynamic load-hoist growth inside the
                * shader's current occupancy step (chained_step_cap) only when
                * at least AGX_ILP_M5_LOAD_HEADROOM halves remain in the step,
                * so low-headroom blocks keep multi-load windows instead of
                * serializing memory waits. */
               const signed dyn_growth = dynamic
                  ? ilp_dynamic_growth(program_peak, peak, load_budget,
                                       AGX_ILP_FS_SAMPLE_HALVES)
                  : MAX2(load_cap - peak, 0);
               const bool m5_load_loop =
                  m5_compute && !ctx->key->dev.emit_agx3d &&
                  in_loop[block->index] && device_loads > 4;
               const bool agx3b_load_loop =
                  agx3b_compute && in_loop[block->index] && device_loads > 4;
               const bool m5_cs_step_clamp =
                  dynamic && m5_compute && !ctx->key->dev.emit_agx3d &&
                  !m5_load_loop &&
                  (chained_step_cap - peak >= AGX_ILP_M5_LOAD_HEADROOM ||
                   (!in_loop[block->index] && m5_cs_ra_cap > 0 && ra_size16));
               const signed shmem_cap =
                  (agx3b_load_loop &&
                   ctx->nir && ctx->nir->info.cs.has_cooperative_matrix)
                     ? MAX2(0, MIN2((signed)load_budget -
                                       AGX_ILP_M5_OCCUPANCY_MARGIN,
                                    ilp_agx3b_shmem_free_cap(ctx)))
                     : 0;
               const bool agx3b_coop_load_loop =
                  shmem_cap > device_load_cap && shmem_cap > peak;
               const signed loop_load_cap =
                  agx3b_coop_load_loop ? shmem_cap
                  : ((m5_load_loop || agx3b_load_loop)
                        ? MAX2(device_load_cap, next_step_cap)
                        : device_load_cap);
               const signed load_growth =
                  agx3b_coop_load_loop
                     ? MAX2(loop_load_cap - peak, 0)
                     : ((dynamic &&
                         (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
                          (m5_compute && !ctx->key->dev.emit_agx3d && !m5_load_loop)) &&
                         chained_step_cap - peak >= AGX_ILP_M5_LOAD_HEADROOM)
                           ? MIN2(dyn_growth, chained_step_cap - peak)
                           : dyn_growth);
               signed cs_hard_cap = 0;
               const uint8_t *cs_cap_sizes = NULL;
               bool cs_strict_ra = false;
               const bool agx3b_cs_step_clamp =
                  dynamic && agx3b_compute &&
                  !agx3b_coop_load_loop &&
                  (chained_step_cap - peak >= AGX_ILP_M5_LOAD_HEADROOM ||
                   (!in_loop[block->index] && m5_cs_ra_cap > 0 && ra_size16));
               if ((m5_cs_step_clamp || agx3b_cs_step_clamp) &&
                   m5_cs_ra_cap > 0 && ra_size16) {
                  const signed ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  if (m5_cs_ra_cap >= ra_peak) {
                     cs_hard_cap = m5_cs_ra_cap;
                     cs_cap_sizes = ra_size16;
                     cs_strict_ra = true;
                  }
               }
               const bool wide_flat =
                  ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                    device_loads == loads && loads > 4 &&
                    device_load_cap > peak) ||
                   agx3b_coop_load_loop ||
                   ((m5_load_loop || agx3b_load_loop) && loop_load_cap > peak));
               const signed step_cap = small_loop_loads || !chained
                                          ? loop_load_cap : chained_step_cap;
               /* Each window first tries interleaving independent ALU chains
                * while loads are in flight, then the source order. Keep
                * zero-growth load/ALU interleaving active inside full-budget
                * AGX3B/AGX3C non-matmad compute loops while enforcing modeled
                * RA demand (`cs_strict_ra`) so vector rounding cannot grow
                * allocator pressure. */
               bool scheduled = false;
               bool block_has_matmad = false;
               if ((m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d &&
                   !ctx->ra_budget_cut && in_loop[block->index] &&
                   load_budget >= budget) {
                  agx_foreach_instr_in_block(block, I) {
                     if (I->op == AGX_OPCODE_MATMAD16_AGX3 ||
                         I->op == AGX_OPCODE_MATMAD8_AGX3) {
                        block_has_matmad = true;
                        break;
                     }
                  }
               }
               const bool agx3_loop_zero_growth =
                  (m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d &&
                  !ctx->ra_budget_cut && in_loop[block->index] &&
                  load_budget >= budget && !block_has_matmad;
               if (dynamic && dyn_growth <= 0 && !agx3b_coop_load_loop &&
                   !agx3_loop_zero_growth)
                  scheduled = true;
               if (agx3_loop_zero_growth && dynamic && dyn_growth <= 0 &&
                   !cs_strict_ra && ra_size16) {
                  cs_cap_sizes = ra_size16;
                  cs_strict_ra = true;
               }
               for (unsigned w = 0; w < nwindows && !scheduled; ++w) {
                  if (!chained &&
                      ((windows[w] > 8 && !agx3b_coop_load_loop) ||
                       (windows[w] > 4 && !wide_flat)))
                     continue;

                  const bool occ_cap = windows[w] > 4 || small_loop_loads;
                  const signed w_growth =
                     occ_cap ? MIN2(load_growth, MAX2(step_cap - peak, 0))
                             : load_growth;
                  if (occ_cap && w_growth <= 0)
                     continue;
                  for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, w_growth, cs_hard_cap, cs_cap_sizes,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES, windows[w],
                        false, true, true, false, false, pass == 0, chained,
                        false, false, cs_strict_ra, false, &dag_state);
                  }
               }
            } else if (!dynamic || growth > 0) {
               ilp_schedule_block(ctx, block, memctx, native_uniforms,
                                  alu_latency, 16 * alu_latency, growth, 0,
                                  NULL, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                                  copy ? AGX_ILP_M5_COPY_SAMPLES
                                       : AGX_ILP_FS_HOIST_SAMPLES,
                                  copy, loads > 0, false, false, false, false,
                                  false, false, false, false, false, &dag_state);
            }
         }
         continue;
      }

      /* On AGX3C (non-G18G) graphics shaders and AGX3B vertex loops:
       * - Vertex loop bodies (e.g. morph-target / multi-bone skinning loops)
       *   batch in-flight device loads and interleave independent ALU/SFU
       *   chains, keeping straight-line vertex blocks tight. On AGX3B, stay
       *   strictly inside the shader's 48-half / 96-half register granule and
       *   occupancy step so vertex register occupancy never regresses.
       * - On AGX3C, fragment blocks with >= 2 device loads and < 4 texture
       *   samples (no discard/zs_emit/single-tile-blend) batch in-flight
       *   device loads within the shader's occupancy step so memory latency
       *   overlaps instead of serializing one load at a time. */
      const bool gfx_ilp_candidate =
         ((m5_vertex_ilp || agx3b_vertex_ilp) && in_loop[block->index] &&
          !copy && !loop_samples && (dynamic || occupancy_cap > 0)) ||
         (m5_fragment_ilp && occupancy_cap > 0 &&
          (samples < AGX_ILP_FS_MIN_SAMPLES || in_loop[block->index]) &&
          !ilp_single_tile_blend(ctx, block) &&
          !ilp_block_has_discard_or_zs(block)) ||
         (agx3b_fragment_ilp &&
          (samples < AGX_ILP_FS_MIN_SAMPLES || in_loop[block->index]) &&
          !ctx->any_interlock &&
          !ilp_block_has_wait_pix_before_sample(block) &&
          !ilp_single_tile_blend(ctx, block) &&
          !ilp_block_has_discard_or_zs(block));
      if (gfx_ilp_candidate) {
         unsigned gfx_device_loads = 0;
         ilp_block_compute_loads(block, &gfx_device_loads);
         if (gfx_device_loads >= 2) {
            signed load_growth = 0;
            signed gfx_fwd_cap = AGX_ILP_FS_SAMPLE_HALVES;
            signed gfx_hard_cap = 0;
            const uint8_t *gfx_cap_sizes = NULL;
            bool gfx_strict_ra = false;
            if (agx3b_fragment_ilp) {
               if (!agx3b_frag_cap_ready) {
                  agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
                     ctx, &size16, memctx, &agx3b_frag_program_peak);
                  agx3b_frag_cap_ready = true;
               }
               if (size16 && ra_size16 && agx3b_frag_cap > 0 && agx3b_ra_cap > 0) {
                  signed granule_cap = agx3b_frag_cap;
                  signed ra_granule_cap = agx3b_ra_cap;
                  if (agx3b_frag_program_peak <= 48) {
                     granule_cap =
                        agx3b_frag_program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= 48
                           ? MIN2(granule_cap, 48 - AGX_ILP_M5_OCCUPANCY_MARGIN)
                           : MIN2(granule_cap,
                                  104 - AGX_ILP_M5_OCCUPANCY_MARGIN);
                  } else if (agx3b_frag_program_peak <= 104) {
                     granule_cap = MIN2(granule_cap,
                                        104 - AGX_ILP_M5_OCCUPANCY_MARGIN);
                  }
                  if (program_ra_peak <= 48) {
                     ra_granule_cap =
                        program_ra_peak + 4 <= 48
                           ? MIN2(ra_granule_cap, 44)
                           : MIN2(ra_granule_cap, 100);
                  } else if (program_ra_peak <= 104) {
                     ra_granule_cap = MIN2(ra_granule_cap, 100);
                  }
                  const signed peak = ilp_block_peak(ctx, block, size16, memctx);
                  const signed ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  if (granule_cap > peak && ra_granule_cap > ra_peak) {
                     load_growth = MIN2(MIN2(granule_cap - peak,
                                             ra_granule_cap - ra_peak),
                                        AGX_ILP_FS_SAMPLE_HALVES);
                     gfx_fwd_cap = MIN2(AGX_ILP_FS_SAMPLE_HALVES, granule_cap);
                     gfx_hard_cap = ra_granule_cap;
                     gfx_cap_sizes = ra_size16;
                     gfx_strict_ra = true;
                  }
               }
            } else {
               const signed peak = ilp_block_peak(ctx, block, size16, memctx);
               if (agx3b_vertex_ilp) {
                  const signed vtx_cap =
                     agx_ilp_agx3b_vertex_cap(program_peak, budget);
                  const signed vtx_ra_cap = agx_ilp_agx3b_vertex_ra_cap(
                     program_peak, program_ra_peak, budget);
                  if (vtx_cap > peak && ra_size16 && vtx_ra_cap > 0) {
                     const signed ra_peak =
                        ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                     if (vtx_ra_cap > ra_peak) {
                        load_growth = MIN2(MIN2(vtx_cap - peak,
                                                vtx_ra_cap - ra_peak),
                                           AGX_ILP_FS_SAMPLE_HALVES);
                        gfx_fwd_cap = MIN2(AGX_ILP_FS_SAMPLE_HALVES, vtx_cap);
                        gfx_hard_cap = vtx_ra_cap;
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                     }
                  }
               } else if (m5_fragment_ilp && !dynamic) {
                  if (m5_ra_cap > 0 && ra_size16) {
                     const signed ra_peak =
                        ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                     const signed raw_growth = MAX2(occupancy_cap - peak, 0);
                     const signed ra_growth = MAX2(m5_ra_cap - ra_peak, 0);
                     load_growth = MIN2(raw_growth, ra_growth);
                     if (load_growth > 0) {
                        gfx_hard_cap = m5_ra_cap;
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                     }
                  }
               } else {
                  load_growth = dynamic
                     ? ilp_dynamic_growth(program_peak, peak, budget,
                                          AGX_ILP_FS_SAMPLE_HALVES)
                     : MAX2(occupancy_cap - peak, 0);
               }
            }
            if (load_growth > 0) {
               static const unsigned gfx_windows[] = {8, 6, 4, 2, 1};
               bool scheduled = false;
               for (unsigned w = 0; w < ARRAY_SIZE(gfx_windows) && !scheduled;
                    ++w) {
                  for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, load_growth, gfx_hard_cap,
                        gfx_cap_sizes, false, true,
                        gfx_fwd_cap, gfx_windows[w], false, true, true, false,
                        false, pass == 0, false, false, false, gfx_strict_ra,
                        agx3b_vertex_ilp, &dag_state);
                  }
               }
               if (scheduled)
                  continue;
            }
         }
      }

      /* Treat every ordered memory operation and barrier as memory across all
       * generations so pure-ALU loop scheduling never reorders protocol/helper
       * barriers, stack adjustments, or RT polling blocks. */
      bool ordered_memory = false;
      agx_foreach_instr_in_block(block, I) {
         const enum agx_schedule_class cls =
            agx_opcodes_info[I->op].schedule_class;
         ordered_memory |= cls == AGX_SCHEDULE_CLASS_LOAD ||
                           cls == AGX_SCHEDULE_CLASS_STORE ||
                           cls == AGX_SCHEDULE_CLASS_ATOMIC ||
                           cls == AGX_SCHEDULE_CLASS_BARRIER;
      }
      if (in_loop[block->index] && !ilp_block_has_memory(block) &&
          !ordered_memory) {
         signed alu_slack = AGX_ILP_SLACK;
         signed alu_cap = 0;
         signed alu_fwd_cap = 0;
         const uint8_t *alu_size16 = NULL;
         bool int_alu_loop = false;
         if (dynamic && ra_size16 && ctx->stage == MESA_SHADER_COMPUTE &&
             ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B) {
            unsigned int_ops = 0;
            bool only_int_ops = true;
            agx_foreach_instr_in_block(block, I) {
               if (!ilp_is_pure_int_loop_op(I)) {
                  only_int_ops = false;
                  break;
               }
               const enum ilp_alu_pipe pipe = ilp_instr_pipe(I, true);
               if (pipe == ILP_PIPE_SCIB || pipe == ILP_PIPE_IC)
                  int_ops++;
            }
            /* Only widen loop lookahead and split IC/SCIB pipes for pure
             * integer compute loops; any FP, SFU, conversion, matrix, or
             * subgroup op disqualifies the block so mixed-precision and SFU
             * loops keep legacy single-bucket integer scheduling. */
            int_alu_loop = only_int_ops && int_ops >= 8;
         }
         bool alu_strict_ra = false;
         bool split_int_pipes = false;
         if (int_alu_loop) {
            const signed ra_peak =
               ilp_block_ra_demand(ctx, block, ra_size16, memctx);
            /* Size the granule tier from allocator-compatible demand
             * (power-of-two vector widths, reserved low registers, and
             * late-kill sources) so bounded ALU lookahead never crosses a
             * 48-half, 96-half, or occupancy boundary. */
            const signed tier_cap = agx_ilp_agx3b_compute_granule_cap(ra_peak);
            const signed max_cap =
               MIN2(MIN2((signed)budget - AGX_ILP_M5_OCCUPANCY_MARGIN,
                         program_ra_peak),
                    tier_cap);
            if (ra_peak + 2 <= max_cap) {
               alu_cap = MIN2(max_cap, ra_peak + 8);
               alu_slack = alu_cap - ra_peak;
               alu_fwd_cap = 8;
               alu_size16 = ra_size16;
               alu_strict_ra = true;
               split_int_pipes = true;
            } else if (ra_peak <= max_cap) {
               alu_cap = MIN2(max_cap, ra_peak + AGX_ILP_SLACK);
               alu_slack = MAX2(0, alu_cap - ra_peak);
               alu_size16 = ra_size16;
               alu_strict_ra = true;
               split_int_pipes = true;
            } else {
               /* Already inside the RA margin of a register boundary: keep
                * legacy single-bucket integer scheduling with zero pressure
                * growth. */
               alu_slack = 0;
               alu_size16 = ra_size16;
               alu_strict_ra = true;
            }
         }
         ilp_schedule_block(ctx, block, memctx, native_uniforms, alu_latency,
                            4 * alu_latency, alu_slack, alu_cap, alu_size16,
                            is_agx3, false, alu_fwd_cap, 0, false, false, false,
                            is_agx3 && !m5, split_int_pipes, false, false,
                            false, false, alu_strict_ra, false, &dag_state);
      } else if (!in_loop[block->index] && ilp_single_tile_blend(ctx, block)) {
         /* Hardware-qualified color-only budget; leave loop pressure alone. */
         ilp_schedule_block(ctx, block, memctx, native_uniforms, alu_latency,
                            4 * alu_latency, 8, 0, NULL, is_agx3, false, 0, 0,
                            false, false, false, false, false, false, false,
                            false, false, false, false, &dag_state);
      } else if (ilp_agx3b_tile_read_sfu_block(ctx, block)) {
         /* Keep the load/sample prefix pinned and schedule post-load SFU/ALU
          * chains strictly inside the block's 48-half register granule
          * (nr_gprs <= 48, max_reg <= 47) so concurrent TA/FS overlap never
          * loses a hardware granule. */
         if (!agx3b_frag_cap_ready) {
            agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
               ctx, &size16, memctx, &agx3b_frag_program_peak);
            agx3b_frag_cap_ready = true;
         }
         if (size16 && agx3b_frag_cap > 0) {
            const signed peak = ilp_block_peak(ctx, block, size16, memctx);
            const signed hard_cap =
               peak <= AGX_ILP_AGX3B_TILE_GRANULE_CAP
                  ? MIN2(agx3b_frag_cap, AGX_ILP_AGX3B_TILE_GRANULE_CAP)
               : peak <= AGX_ILP_AGX3B_GRANULE_HALVES
                  ? MIN2(agx3b_frag_cap, peak)
                  : agx3b_frag_cap;
            const signed base_fwd =
               MAX2(hard_cap, AGX_ILP_AGX3B_TILE_FWD_FLOOR);
            bool scheduled = false;
            for (signed drop = 0; drop <= 16 && !scheduled; drop += 2) {
               const signed fwd =
                  MAX2(base_fwd - drop, AGX_ILP_AGX3B_TILE_FWD_MIN);
               /* Use unit ALU latency so only multi-cycle SFU operations
                * trigger local reordering out of pressure order, hiding SFU
                * stalls without inflating GPR count. */
               scheduled = ilp_schedule_block(
                  ctx, block, memctx, native_uniforms, 1, 1, 0, hard_cap,
                  size16, in_loop[block->index], false, fwd, 0, false, false,
                  false, false, false, false, false, false, true, false, false,
                  &dag_state);
            }
         }
      } else if ((!in_loop[block->index] ||
                  ((m5_fragment_ilp || agx3b_fragment_ilp) &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
                   !ctx->any_interlock && !ordered_memory &&
                   !ilp_block_has_discard_or_zs(block) &&
                   !ilp_block_has_wait_pix_before_sample(block) &&
                   !ilp_block_writes_memory(block))) &&
                 !ctx->is_preamble &&
                 ctx->stage == MESA_SHADER_FRAGMENT &&
                 (samples >= AGX_ILP_FS_MIN_SAMPLES ||
                  ((m5_fragment_ilp || agx3b_fragment_ilp) &&
                   in_loop[block->index] &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES) ||
                  (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                   !in_loop[block->index] &&
                   samples >= 2 && !ctx->any_interlock &&
                   !ilp_block_has_discard_or_zs(block) &&
                   !ilp_block_has_wait_pix_before_sample(block) &&
                   ilp_block_sfu_ops(block, false) >= 3))) {
         /* The pressure schedule places each sample's consumers right after
          * it, so the program waits for one sample before issuing the next.
          * Apple's fragment programs issue independent samples back to back
          * and consume the results afterwards: move each sample and what it
          * depends on up, and keep the pressure order for everything else.
          *
          * On AGX3B, also cover 2-3 sample SFU-heavy fragment shaders without
          * discard, zs_emit, or WAIT_PIX interlocks strictly inside their
          * current occupancy step, and interleave independent post-sample
          * SFU/ALU chains across channels as on AGX3C. */
         const bool agx3b_fragment =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B;
         const bool agx3b_fragment_loop_samples =
            in_loop[block->index] && agx3b_fragment_ilp;
         const bool agx3b_sfu_only =
            agx3b_fragment && !agx3b_fragment_loop_samples &&
            samples < AGX_ILP_FS_MIN_SAMPLES;
         signed slack = AGX_ILP_FS_SAMPLE_SLACK;
         signed peak = 0;
         signed m5_strict_slack = 0;
         if (m5_fragment) {
            peak = ilp_block_peak(ctx, block, size16, memctx);
            slack = MAX2(slack, occupancy_cap - peak);
            m5_strict_slack = MIN2(slack, occupancy_cap - peak);
         } else if (agx3b_fragment || ilp_agx2_shadow_block(ctx, block)) {
            if (!agx3b_frag_cap_ready) {
               agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
                  ctx, &size16, memctx, &agx3b_frag_program_peak);
               agx3b_frag_cap_ready = true;
            }
            if (size16) {
               peak = ilp_block_peak(ctx, block, size16, memctx);
               slack = MAX2(slack, agx3b_frag_cap - peak);
            }
         }
         const bool agx3b_wait_pix_interlock =
            agx3b_fragment &&
            (ctx->any_interlock || ilp_block_has_wait_pix_before_sample(block));
         const bool agx3b_sfu_block =
            agx3b_fragment && size16 && agx3b_frag_cap > 0 &&
            samples >= AGX_ILP_FS_MIN_SAMPLES &&
            !agx3b_wait_pix_interlock &&
            !ilp_block_has_discard_or_zs(block) &&
            ilp_block_sfu_ops(block, false) >= 3;
         signed agx3b_cap = agx3b_frag_cap;
         signed agx3b_fwd = AGX_ILP_FS_SAMPLE_HALVES;
         if (agx3b_sfu_block && peak >= AGX_ILP_AGX3B_SAMPLE_GRANULE_CAP &&
             peak <= AGX_ILP_AGX3B_GRANULE_HALVES) {
            /* A 4+ sample SFU block already sitting in the top margin of the
             * 48-half granule (44..48 halves) has no headroom left to hoist
             * four samples inside 48 halves; cap #1293 and both retries at
             * peak so RA stays inside the 48-half granule instead of jumping
             * to 72 halves, while smaller blocks (peak < 44) keep #1293's
             * occupancy-step hoisting. */
            agx3b_cap = MIN2(agx3b_frag_cap, peak);
            agx3b_fwd =
               MIN2(AGX_ILP_FS_SAMPLE_HALVES, AGX_ILP_AGX3B_SAMPLE_GRANULE_FWD);
         }
         const signed agx3b_strict_slack =
            agx3b_cap > peak ? MIN2(slack, agx3b_cap - peak) : 0;
         bool scheduled = false;
         const bool m5_fragment_loop_samples =
            in_loop[block->index] && m5_fragment_ilp;
         if (m5_fragment_ilp && !ilp_block_has_discard_or_zs(block)) {
            const signed ra_peak =
               ra_size16 ? ilp_block_ra_demand(ctx, block, ra_size16, memctx) : 0;
            const signed m5_eff_slack =
               m5_ra_cap > ra_peak ? MIN2(m5_strict_slack, m5_ra_cap - ra_peak) : 0;
            if (m5_frag_has_headroom && m5_eff_slack > 0 && ra_size16) {
               unsigned pbr_device_loads = 0;
               if (!m5_fragment_loop_samples)
                  ilp_block_compute_loads(block, &pbr_device_loads);
               if (!m5_fragment_loop_samples) {
                  if (pbr_device_loads >= 2) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, m5_eff_slack, m5_ra_cap, ra_size16,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES,
                        AGX_ILP_FS_HOIST_SAMPLES, false, true, false, false,
                        false, true, false, false, false, true, false,
                        &dag_state);
                  }
                  if (!scheduled) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, m5_eff_slack, m5_ra_cap, ra_size16,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES,
                        AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false,
                        false, true, false, false, false, true, false,
                        &dag_state);
                  }
               }
               if (!scheduled) {
                  static const unsigned windows[] = {6, 4, 2};
                  const uint8_t *step_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  const signed step_ra_peak =
                     ilp_block_ra_demand(ctx, block, step_sizes, memctx);
                  const signed m5_step_cap = m5_frag_step_cap;
                  const signed m5_step_slack =
                     m5_step_cap > step_ra_peak
                        ? MIN2(m5_eff_slack, m5_step_cap - step_ra_peak)
                        : 0;
                  if (m5_step_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
                     if (pbr_device_loads >= 2) {
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, m5_step_slack, m5_step_cap,
                              step_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                              windows[w], false, true, true, false, false, true,
                              false, false, false, true, false, &dag_state);
                        }
                     }

                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, m5_step_slack, m5_step_cap,
                           step_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                           windows[w], false, false, true, false, false, true,
                           false, false, false, true, false, &dag_state);
                     }
                  }
               }
            }
         } else if (agx3b_fragment && !agx3b_wait_pix_interlock &&
                    !ilp_block_has_discard_or_zs(block)) {
            const signed ra_peak =
               ra_size16 ? ilp_block_ra_demand(ctx, block, ra_size16, memctx) : 0;
            const signed eff_ra_cap =
               agx3b_sfu_block && peak >= AGX_ILP_AGX3B_SAMPLE_GRANULE_CAP &&
               peak <= AGX_ILP_AGX3B_GRANULE_HALVES
                  ? MIN2(agx3b_ra_cap, ra_peak)
                  : agx3b_ra_cap;
            const signed agx3b_eff_slack =
               eff_ra_cap > ra_peak
                  ? MIN2(agx3b_strict_slack, eff_ra_cap - ra_peak)
                  : 0;
            if (agx3b_eff_slack > 0 && ra_size16) {
               unsigned pbr_device_loads = 0;
               if (!agx3b_fragment_loop_samples)
                  ilp_block_compute_loads(block, &pbr_device_loads);
               if (!agx3b_fragment_loop_samples) {
                  if (pbr_device_loads >= 2) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, agx3b_eff_slack, eff_ra_cap, ra_size16,
                        false, true, agx3b_fwd, AGX_ILP_FS_HOIST_SAMPLES, false,
                        true, false, false, false, true, false, false, false,
                        true, false, &dag_state);
                  }
                  if (!scheduled) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, agx3b_eff_slack, eff_ra_cap, ra_size16,
                        false, true, agx3b_fwd, AGX_ILP_FS_HOIST_SAMPLES, false,
                        false, false, false, false, true, false, false, false,
                        true, false, &dag_state);
                  }
               }
               if (!scheduled) {
                  static const unsigned windows[] = {6, 4, 2};
                  const uint8_t *step_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  const signed step_ra_peak =
                     ilp_block_ra_demand(ctx, block, step_sizes, memctx);
                  const signed agx3b_step_cap =
                     (agx3b_cap > 0 && eff_ra_cap > 0)
                        ? MIN2(eff_ra_cap, agx3b_cap)
                        : 0;
                  const signed agx3b_step_slack =
                     agx3b_step_cap > step_ra_peak
                        ? MIN2(agx3b_eff_slack, agx3b_step_cap - step_ra_peak)
                        : 0;
                  if (agx3b_step_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
                     if (pbr_device_loads >= 2) {
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, agx3b_step_slack,
                              agx3b_step_cap, step_sizes, false, true,
                              agx3b_fwd, windows[w], false, true, true, false,
                              false, true, false, false, false, true, false,
                              &dag_state);
                        }
                     }
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, agx3b_step_slack, agx3b_step_cap,
                           step_sizes, false, true, agx3b_fwd, windows[w],
                           false, false, true, false, false, true, false, false,
                           false, true, false, &dag_state);
                     }
                  }
               }
            }
            if (!scheduled && agx3b_sfu_block) {
               /* When full ALU+sample interleaving exceeds the shader's
                * register cap or has zero slack above peak (e.g. large
                * multi-sample deferred lighting), fall back to unit ALU
                * latency with hard cap agx3b_cap so post-sample SFU chains
                * still interleave strictly inside the applicable bound. */
               scheduled = ilp_schedule_block(
                  ctx, block, memctx, native_uniforms, 1, 16,
                  agx3b_strict_slack, agx3b_cap, size16, false, true, agx3b_fwd,
                  AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false, false,
                  true, false, false, false, false, false, &dag_state);
            }
         }
         if (!scheduled && !agx3b_sfu_only && !agx3b_wait_pix_interlock) {
            const bool agx3_frag = agx3b_fragment || m5_fragment;
            const signed agx3_ra_peak =
               agx3_frag && ra_size16
                  ? ilp_block_ra_demand(ctx, block, ra_size16, memctx)
                  : 0;
            const signed agx3_ra_cap =
               m5_fragment ? m5_ra_cap : agx3b_ra_cap;
            const signed agx3_raw_slack =
               m5_fragment ? m5_strict_slack : agx3b_strict_slack;
            const signed agx3_fb_slack =
               agx3_ra_cap > agx3_ra_peak
                  ? MIN2(agx3_raw_slack, agx3_ra_cap - agx3_ra_peak)
                  : 0;
            const signed fallback_slack =
               agx3_frag ? agx3_fb_slack : slack;
            const signed fallback_cap =
               agx3_frag ? agx3_ra_cap : 0;
            const uint8_t *fallback_sizes =
               agx3_frag ? ra_size16 : NULL;
            if (!agx3_frag ||
                (fallback_sizes && fallback_cap > 0 && fallback_slack > 0)) {
               if (m5_fragment_ilp) {
                  if (m5_frag_has_headroom) {
                     if (!m5_fragment_loop_samples) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, fallback_slack, fallback_cap,
                           fallback_sizes, false, true,
                           AGX_ILP_FS_SAMPLE_HALVES, AGX_ILP_FS_HOIST_SAMPLES,
                           false, false, false, false, false, false, false,
                           false, false, true, false, &dag_state);
                     }
                     if (!scheduled) {
                        const uint8_t *fb_step_sizes =
                           frag_step_ra_size16 ? frag_step_ra_size16 : fallback_sizes;
                        const signed fb_step_peak =
                           ilp_block_ra_demand(ctx, block, fb_step_sizes, memctx);
                        const signed fb_cap = m5_frag_step_cap;
                        const signed fb_slack =
                           fb_cap > fb_step_peak
                              ? MIN2(fallback_slack, fb_cap - fb_step_peak)
                              : 0;
                        static const unsigned windows[] = {6, 4, 2};
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(windows) && !scheduled &&
                             fb_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, fb_slack, fb_cap, fb_step_sizes,
                              false, true, AGX_ILP_FS_SAMPLE_HALVES, windows[w],
                              false, false, true, false, false, false, false,
                              false, false, true, false, &dag_state);
                        }
                     }
                  }
               } else if (agx3b_fragment_ilp) {
                  if (!agx3b_fragment_loop_samples) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, fallback_slack, fallback_cap,
                        fallback_sizes, false, true, agx3b_fwd,
                        AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false,
                        false, false, false, false, false, true, false,
                        &dag_state);
                  }
                  if (!scheduled) {
                     const uint8_t *fb_step_sizes =
                        frag_step_ra_size16 ? frag_step_ra_size16 : fallback_sizes;
                     const signed fb_step_peak =
                        ilp_block_ra_demand(ctx, block, fb_step_sizes, memctx);
                     const signed fb_cap =
                        (agx3b_cap > 0 && fallback_cap > 0)
                           ? MIN2(fallback_cap, agx3b_cap)
                           : 0;
                     const signed fb_slack =
                        fb_cap > fb_step_peak
                           ? MIN2(fallback_slack, fb_cap - fb_step_peak)
                           : 0;
                     static const unsigned windows[] = {6, 4, 2};
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled &&
                          fb_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, fb_slack, fb_cap, fb_step_sizes,
                           false, true, agx3b_fwd, windows[w], false, false,
                           true, false, false, false, false, false, false, true,
                           false, &dag_state);
                     }
                  }
               } else {
                  ilp_schedule_block(ctx, block, memctx, native_uniforms,
                                     alu_latency, 16 * alu_latency, fallback_slack,
                                     fallback_cap, fallback_sizes, false, true,
                                     AGX_ILP_FS_SAMPLE_HALVES,
                                     AGX_ILP_FS_HOIST_SAMPLES, false, false, false,
                                     false, false, false, false, false, false,
                                     agx3_frag, false, &dag_state);
               }
            }
         }
      } else if (!in_loop[block->index] && !ctx->is_preamble &&
                 ctx->stage == MESA_SHADER_FRAGMENT &&
                 ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                 !ilp_block_has_memory(block) && !ordered_memory &&
                 !ilp_block_has_wait_pix_or_zs(block) &&
                 ilp_block_sfu_ops(block, true) >= 2) {
         if (!agx3b_frag_cap_ready) {
            agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
               ctx, &size16, memctx, &agx3b_frag_program_peak);
            agx3b_frag_cap_ready = true;
         }
         if (size16 && agx3b_frag_cap > 0) {
            /* Preserve the 48-half and 96-half register allocation granules
             * when the shader already fits within them, and enforce both the
             * granule cap and the 16-half relative growth bound
             * simultaneously. */
            signed granule_cap = agx3b_frag_cap;
            if (agx3b_frag_program_peak <= 48) {
               granule_cap =
                  agx3b_frag_program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= 48
                     ? MIN2(granule_cap, 48 - AGX_ILP_M5_OCCUPANCY_MARGIN)
                     : 0;
            } else if (agx3b_frag_program_peak <= 96) {
               granule_cap =
                  agx3b_frag_program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= 96
                     ? MIN2(granule_cap, 96 - AGX_ILP_M5_OCCUPANCY_MARGIN)
                     : 0;
            }
            const signed peak = ilp_block_peak(ctx, block, size16, memctx);
            if (granule_cap > peak) {
               const signed sfu_cap = MIN2(granule_cap, peak + 16);
               const signed sfu_slack = sfu_cap - peak;
               ilp_schedule_block(ctx, block, memctx, native_uniforms,
                                  alu_latency, 4 * alu_latency, sfu_slack,
                                  sfu_cap, size16, false, false, 0, 0,
                                  false, false, false, false, false, false,
                                  false, true, false, false, false, &dag_state);
            }
         }
      } else if (!in_loop[block->index] && ctx->is_preamble) {
         /* A constant program's device loads are mostly independent, but the
          * pressure schedule places each right before its uniform store, so
          * the program waits on one load at a time: 85 loads with about 50
          * separate waits in Subnautica's scene fragment. Apple's constant
          * programs issue their loads in batches of up to about twenty before
          * storing. Its registers are counted separately from the main
          * program's (preshader_register_count), so pressure is bounded only
          * to keep allocation comfortably inside the file.
          *
          * On static-register-split compute shaders (AGX2, AGX3D), the split
          * caps preamble registers to
          * agx_max_registers_for_occupancy(threads_per_workgroup) (104 halves
          * at 1024 threads); stay strictly under that limit so preambles never
          * spill into legacy scratch. */
         signed cprog_cap = AGX_ILP_CPROG_HALVES;
         signed cprog_slack = AGX_ILP_SLACK;
         if ((!is_agx3 || ctx->key->dev.emit_agx3d) &&
             mesa_shader_stage_is_compute(ctx->stage)) {
            signed static_cap = ilp_static_compute_cap(ctx);
            if (static_cap < cprog_cap) {
               cprog_cap = static_cap;
               cprog_slack = 0;
            }
         }
         if (cprog_cap > 16) {
            ilp_schedule_block(ctx, block, memctx, native_uniforms, alu_latency,
                               16 * alu_latency, cprog_slack,
                               cprog_cap, size16, false, true,
                               cprog_cap - 16, 0, false, false, false,
                               false, false, false, false, false, false, false,
                               false, &dag_state);
         }
      }
   }

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

   free(dag_state.last_write);
   ralloc_free(memctx);
}

#define AGX_HOIST_WINDOW 64

static bool
hoist_uniform_store_conflict(const agx_instr *store, const agx_instr *instr)
{
   if (store->src[1].type != AGX_INDEX_IMMEDIATE)
      return true;

   unsigned lo = store->src[1].value, hi = lo + 16;

   agx_foreach_src(instr, s) {
      agx_index src = instr->src[s];
      if (src.type != AGX_INDEX_UNIFORM)
         continue;

      unsigned src_lo = src.value, src_hi = src_lo + agx_index_size_16(src);
      if (src_lo < hi && lo < src_hi)
         return true;
   }

   return false;
}

/* Compute the comparable byte interval [start, end) of a non-coherent device
 * load relative to its base (plus optional SSA/physical index). Returns false
 * when the format, mask, or immediate shift is outside the comparable domain. */
bool
agx3_device_load_byte_range(const agx_instr *I, int64_t *start_out,
                            int64_t *end_out, unsigned *total_shift_out)
{
   unsigned w;
   switch (I->format) {
   case AGX_FORMAT_I8:
      w = 0;
      break;
   case AGX_FORMAT_I16:
   case AGX_FORMAT_F16:
      w = 1;
      break;
   case AGX_FORMAT_I32:
      w = 2;
      break;
   default:
      return false;
   }

   if (!I->mask || (I->mask & ~0xfu))
      return false;

   const unsigned shift =
      (unsigned)I->shift + (I->memory_index_is_bytes ? 0 : w);
   const unsigned elem_bytes = 1u << w;
   const unsigned span = (unsigned)util_last_bit(I->mask) * elem_bytes;

   int64_t start;
   if (I->src[1].type == AGX_INDEX_IMMEDIATE) {
      if (I->src[1].abs || I->src[1].neg || I->src[1].memory ||
          (I->src[1].value && shift >= 16))
         return false;
      start = ((int64_t)I->src[1].value << (I->src[1].value ? shift : 0)) +
              I->memory_byte_offset;
   } else if ((I->src[1].type == AGX_INDEX_NORMAL ||
               I->src[1].type == AGX_INDEX_REGISTER) &&
              !I->src[1].memory) {
      start = I->memory_byte_offset;
   } else {
      return false;
   }

   *start_out = start;
   *end_out = start + span;
   *total_shift_out = shift;
   return true;
}

/* True when non-coherent load A accesses strictly lower, non-overlapping bytes
 * than non-coherent load B from the same base/index, so placing A before B
 * forms an ascending pair that needs no AGX3 scoreboard wait. */
bool
agx3_device_load_strictly_below(const agx_instr *A, const agx_instr *B)
{
   if (!agx_is_equiv(A->src[0], B->src[0]))
      return false;

   int64_t a_start, a_end, b_start, b_end;
   unsigned a_shift, b_shift;
   if (!agx3_device_load_byte_range(A, &a_start, &a_end, &a_shift) ||
       !agx3_device_load_byte_range(B, &b_start, &b_end, &b_shift))
      return false;

   if (A->src[1].type != B->src[1].type)
      return false;

   if ((A->src[1].type == AGX_INDEX_NORMAL ||
        A->src[1].type == AGX_INDEX_REGISTER) &&
       (A->src[1].value != B->src[1].value ||
        A->src[1].size != B->src[1].size ||
        A->src[1].abs != B->src[1].abs ||
        A->src[1].neg != B->src[1].neg ||
        a_shift != b_shift))
      return false;

   return a_end <= b_start;
}

static bool
hoist_can_cross(const agx_instr *P, const agx_instr *instr, bool agx3,
                bool keep_other_base_order)
{
   /* Non-coherent device_loads may cross threadgroup_barrier without checking
    * P->memory_can_reorder (unlike agx_insert_waits): any NIR barrier with
    * global/device memory scope emits a preceding AGX_OPCODE_MEMORY_BARRIER
    * (AGX3 emits scoped_barrier_agx3 instead), which has a non-NONE schedule
    * class and stops hoisting there. A bare threadgroup_barrier orders only
    * workgroup execution and local memory. */
   if (P->op == AGX_OPCODE_THREADGROUP_BARRIER)
      return instr->op != AGX_OPCODE_TEXTURE_SAMPLE &&
             instr->op != AGX_OPCODE_TEXTURE_LOAD &&
             instr->op != AGX_OPCODE_IMAGE_LOAD;
   if (P->op == AGX_OPCODE_LOCAL_LOAD || P->op == AGX_OPCODE_LOCAL_STORE)
      return true;

   /* On AGX3, same-base non-coherent loads stay in ascending address order so
    * scoreboard assignment can keep them in flight together without waits: a
    * strictly lower disjoint load may cross a higher one (turning descending
    * into ascending), while higher/overlapping/incomparable loads stay behind.
    * Non-same-base loads also stay behind earlier loads so hoisting a sequence
    * of loads (e.g. separate bounds-checked pointers) preserves earliest-use
    * issue order instead of reversing it. */
   if (P->op == AGX_OPCODE_DEVICE_LOAD) {
      if (P->coherent)
         return false;
      if (agx3 && instr->op == AGX_OPCODE_DEVICE_LOAD) {
         if (agx_is_equiv(P->src[0], instr->src[0]))
            return agx3_device_load_strictly_below(instr, P);
         return !keep_other_base_order;
      }
      return true;
   }

   if (P->op == AGX_OPCODE_UNIFORM_STORE)
      return !hoist_uniform_store_conflict(P, instr);

   /* An M5 fragment program that opens with its coverage word carries the
    * fragment-input entry marker on that read, which the packer places only
    * on the first instruction. */
   if (agx3 && P->op == AGX_OPCODE_GET_SR &&
       (P->sr == AGX_SR_INPUT_SAMPLE_MASK || P->sr == AGX_SR_COVERAGE_MASK))
      return false;

   /* On AGX3 straight-line fragment shaders, pixel-transaction entry is
    * emitted before the first texture sample and must stay after coefficient
    * interpolation. Never hoist a texture/image read across interpolation. */
   if (P->op == AGX_OPCODE_ITER || P->op == AGX_OPCODE_ITERPROJ ||
       P->op == AGX_OPCODE_INTERP_AGX3 ||
       P->op == AGX_OPCODE_RHW_INTERP_AGX3 ||
       P->op == AGX_OPCODE_ITRCOORDS_AGX3 ||
       P->op == AGX_OPCODE_PERSP_MUL_AGX3 ||
       P->op == AGX_OPCODE_PERSP_RCP_AGX3 || P->op == AGX_OPCODE_LDCF) {
      if (instr->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          instr->op == AGX_OPCODE_TEXTURE_LOAD ||
          instr->op == AGX_OPCODE_IMAGE_LOAD)
         return false;
   }

   const struct agx_opcode_info *info = &agx_opcodes_info[P->op];
   return info->schedule_class == AGX_SCHEDULE_CLASS_NONE &&
          info->can_reorder && info->can_eliminate;
}

static bool
hoist_is_pure_addr_producer(const agx_instr *P)
{
   if (P->op == AGX_OPCODE_PHI || P->op == AGX_OPCODE_PRELOAD ||
       P->op == AGX_OPCODE_TEXTURE_SAMPLE ||
       P->op == AGX_OPCODE_TEXTURE_LOAD ||
       P->op == AGX_OPCODE_IMAGE_LOAD ||
       P->op == AGX_OPCODE_ITER || P->op == AGX_OPCODE_ITERPROJ ||
       P->op == AGX_OPCODE_INTERP_AGX3 ||
       P->op == AGX_OPCODE_RHW_INTERP_AGX3 ||
       P->op == AGX_OPCODE_ITRCOORDS_AGX3 ||
       P->op == AGX_OPCODE_PERSP_MUL_AGX3 ||
       P->op == AGX_OPCODE_PERSP_RCP_AGX3 || P->op == AGX_OPCODE_LDCF ||
       P->nr_dests == 0)
      return false;

   const struct agx_opcode_info *info = &agx_opcodes_info[P->op];
   if (info->schedule_class != AGX_SCHEDULE_CLASS_NONE ||
       !info->can_reorder || !info->can_eliminate)
      return false;

   agx_foreach_dest(P, d) {
      if (!agx_is_null(P->dest[d]) && P->dest[d].type != AGX_INDEX_NORMAL)
         return false;
   }

   agx_foreach_src(P, s) {
      if (agx_is_null(P->src[s]))
         continue;
      enum agx_index_type t = P->src[s].type;
      if (t != AGX_INDEX_NORMAL && t != AGX_INDEX_UNIFORM &&
          t != AGX_INDEX_IMMEDIATE)
         return false;
   }

   return true;
}

static bool
hoist_is_explicit_lod_sample(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_LOD_MIN_UNIFORM ||
           I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
           I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN);
}

void
agx_hoist_loads(agx_context *ctx)
{
   const bool agx3 = ctx->key && agx_isa_is_agx3(ctx->key->dev.encoding);
   const bool agx3_non_3d = agx3 && !ctx->key->dev.emit_agx3d;
   const bool keep_other_base_order =
      agx3 && ctx->stage != MESA_SHADER_VERTEX;
   const bool hoist_tex = agx3_non_3d && !ctx->is_preamble;
   const unsigned chain_limit = agx3_non_3d ? 8u : 4u;

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block_safe(block, I) {
         if (instr_after_logical_end(I))
            break;

         const bool is_dev_load =
            I->op == AGX_OPCODE_DEVICE_LOAD && !I->coherent;
         const bool is_tex_load =
            hoist_tex && !I->coherent &&
            (I->op == AGX_OPCODE_TEXTURE_LOAD ||
             I->op == AGX_OPCODE_IMAGE_LOAD ||
             hoist_is_explicit_lod_sample(I));
         if (!is_dev_load && !is_tex_load)
            continue;

         agx_instr *chain[8];
         unsigned chain_len = 1;
         chain[0] = I;

         agx_instr *best_target = NULL;
         unsigned best_chain_len = 0;
         unsigned n = 0;

         for (agx_instr *P = list_entry(I->link.prev, agx_instr, link);
              &P->link != &block->instructions && n < AGX_HOIST_WINDOW;
              P = list_entry(P->link.prev, agx_instr, link), ++n) {

            bool dep = false;
            for (unsigned ci = 0; ci < chain_len && !dep; ++ci) {
               agx_foreach_ssa_dest(P, d) {
                  agx_foreach_ssa_src(chain[ci], s) {
                     if (chain[ci]->src[s].value == P->dest[d].value)
                        dep = true;
                  }
               }
            }

            if (dep) {
               if (chain_len < chain_limit &&
                   hoist_is_pure_addr_producer(P)) {
                  chain[chain_len++] = P;
                  continue;
               }
               break;
            }

            bool can_cross_all = true;
            for (unsigned ci = 0; ci < chain_len; ++ci) {
               if (!hoist_can_cross(P, chain[ci], agx3,
                                    keep_other_base_order)) {
                  can_cross_all = false;
                  break;
               }
            }
            if (!can_cross_all)
               break;

            best_target = P;
            best_chain_len = chain_len;
         }

         if (best_target) {
            for (int ci = (int)best_chain_len - 1; ci >= 0; --ci) {
               agx_remove_instruction(chain[ci]);
               list_addtail(&chain[ci]->link, &best_target->link);
            }
         }
      }
   }
}

static signed
agx_prev_occupancy_tier_max(signed peak)
{
   if (peak <= 104)
      return 0;

   const unsigned capped = (unsigned)MIN2(peak, 256);
   const unsigned cur_threads =
      agx_occupancy_for_register_count(capped).max_threads;
   for (unsigned r = capped; r > 104;) {
      r = r > 8 ? r - 8 : 104;
      const struct agx_occupancy occ = agx_occupancy_for_register_count(r);
      if (occ.max_threads > cur_threads)
         return (signed)occ.max_registers;
   }
   return 104;
}

static bool
remat_chain_is_pure_alu(const agx_instr *I, bool uniforms_written)
{
   switch (I->op) {
   case AGX_OPCODE_MOV:
      if (I->src[0].type != AGX_INDEX_NORMAL)
         return false;
      break;
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_CONVERT:
   case AGX_OPCODE_FLTNORM_AGX3:
   case AGX_OPCODE_NORMFLT_AGX3:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMP:
   case AGX_OPCODE_FCMP:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_SIGNEXT:
   case AGX_OPCODE_NOT:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
      break;
   default:
      return false;
   }

   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory || agx_channels(I->dest[0]) != 1 ||
       I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
       I->agx3_tex_coord_start)
      return false;

   agx_foreach_src(I, s) {
      const agx_index src = I->src[s];
      if (src.type == AGX_INDEX_UNIFORM) {
         if (uniforms_written)
            return false;
      } else if (src.type == AGX_INDEX_NORMAL) {
         if (src.memory)
            return false;
      } else if (src.type != AGX_INDEX_IMMEDIATE &&
                 src.type != AGX_INDEX_NULL) {
         return false;
      }
   }

   return true;
}

static bool
remat_is_imm_or_uniform(const agx_context *ctx, const agx_instr *I,
                        bool uniforms_written)
{
   return I && (I->op == AGX_OPCODE_MOV_IMM ||
                (!uniforms_written && agx_can_rematerialize_uniform(ctx, I)));
}

static bool
remat_chain_is_const_def(const agx_context *ctx, const agx_instr *I,
                         bool uniforms_written)
{
   return (I && I->op == AGX_OPCODE_GET_SR) ||
          remat_is_imm_or_uniform(ctx, I, uniforms_written);
}

/* Return the single distinct non-constant SSA source of I, or ~0u if 0 or >= 2. */
static unsigned
remat_chain_single_ssa_src(const agx_context *ctx, const agx_instr *I,
                           agx_instr *const *def_instr, unsigned orig_alloc,
                           bool uniforms_written)
{
   unsigned found = ~0u;
   agx_foreach_ssa_src(I, s) {
      const unsigned v = I->src[s].value;
      if (v < orig_alloc &&
          remat_chain_is_const_def(ctx, def_instr[v], uniforms_written))
         continue;
      if (found == ~0u)
         found = v;
      else if (found != v)
         return ~0u;
   }
   return found;
}

static agx_instr *
remat_clone_instr(agx_builder *b, const agx_instr *orig, agx_index dst,
                  unsigned old_src, agx_index new_src)
{
   agx_instr *I = agx_alloc_instr(b, orig->op, 1, orig->nr_srcs);
   agx_index *dest = I->dest;
   agx_index *src = I->src;
   memcpy(I, orig, sizeof(*I));
   I->dest = dest;
   I->src = src;
   I->nr_dests = 1;
   memcpy(src, orig->src, sizeof(*src) * orig->nr_srcs);
   dest[0] = dst;

   agx_foreach_ssa_src(I, s) {
      if (I->src[s].value == old_src) {
         I->src[s].value = new_src.value;
         I->src[s].kill = false;
      }
   }

   agx_builder_insert(&b->cursor, I);
   return I;
}

/*
 * Two extracts used together can carry one input across the region instead
 * of carrying both results. Keep the first use, and repeat the extracts at
 * the second collect. Require exactly two uses of each extract so shortening
 * either live range cannot carry its result through a third use.
 */
static bool
remat_extract_pair(agx_context *ctx, agx_instr *I, agx_block *block,
                   agx_instr **defs, agx_block **def_blocks,
                   const uint32_t *uses, unsigned nr_defs)
{
   if (I->op != AGX_OPCODE_COLLECT || I->nr_srcs != 2 ||
       I->src[0].type != AGX_INDEX_NORMAL || I->src[1].type != AGX_INDEX_NORMAL)
      return false;

   const unsigned x = I->src[0].value, y = I->src[1].value;
   if (x >= nr_defs || y >= nr_defs || x == y || uses[x] != 2 || uses[y] != 2 ||
       !defs[x] || !defs[y] || def_blocks[x] != def_blocks[y] ||
       def_blocks[x] == block)
      return false;

   const agx_instr *a = defs[x], *b = defs[y];
   if (a->op != AGX_OPCODE_BFEIL || b->op != AGX_OPCODE_BFEIL ||
       !remat_chain_is_pure_alu(a, true) || !remat_chain_is_pure_alu(b, true))
      return false;

   const agx_index root = a->src[1];
   if (root.type != AGX_INDEX_NORMAL || !agx_is_equiv(root, b->src[1]) ||
       root.size != b->src[1].size ||
       a->src[0].type != AGX_INDEX_IMMEDIATE ||
       b->src[0].type != AGX_INDEX_IMMEDIATE ||
       a->src[2].type != AGX_INDEX_IMMEDIATE ||
       b->src[2].type != AGX_INDEX_IMMEDIATE ||
       agx_index_size_16(root) >= agx_index_size_16(a->dest[0]) +
                                agx_index_size_16(b->dest[0]))
      return false;

   /* The first uses are in the definition block. Every operand of either
    * extract dominates I because that extract's SSA definition dominates I.
    */
   bool first_collect = false;
   agx_foreach_instr_in_block(def_blocks[x], J) {
      if (J->op == AGX_OPCODE_COLLECT && J->nr_srcs == 2 &&
          agx_is_equiv(J->src[0], I->src[0]) &&
          agx_is_equiv(J->src[1], I->src[1])) {
         first_collect = true;
         break;
      }
   }
   if (!first_collect)
      return false;

   agx_builder builder = agx_init_builder(ctx, agx_before_instr(I));
   agx_foreach_src(I, i) {
      agx_instr *def = defs[I->src[i].value];
      agx_index dst = agx_temp_like(ctx, def->dest[0]);
      remat_clone_instr(&builder, def, dst, ~0u, agx_null());
      I->src[i].value = dst.value;
      I->src[i].kill = false;
   }
   return true;
}

/*
 * Pre-RA live-range splitting by rematerialization of short pure single-root
 * ALU chains across high-pressure regions in spilling blocks.
 *
 * When a block exceeds its active AGX3 register budget and an intra-block
 * value y = f_k(...f_1(root)...) (1 <= k <= 4 pure scalar ops) is live across
 * a high-pressure gap where `root` is also live (with size(root) <= size(y)),
 * cloning the chain right before the post-gap uses kills y before the peak
 * without increasing pressure anywhere in the block.
 */
bool
agx_remat_high_pressure_chains(agx_context *ctx)
{
   if (!ctx->key || !agx_isa_is_agx3(ctx->key->dev.encoding) ||
       ctx->is_preamble || !ctx->alloc)
      return false;

   bool uniforms_written = false;
   agx_foreach_instr_global(ctx, I) {
      if (native_uniform_write(I) || I->op == AGX_OPCODE_UNIFORM_STORE) {
         uniforms_written = true;
         break;
      }
   }

   const signed spill_budget = (signed)agx_ilp_effective_register_budget(ctx);
   /* The local pressure excludes the register allocator's reserved halves.
    * In a packed occupancy trial, use the target budget here as well. */
   const signed local_budget = ctx->occupancy_remat_cap
      ? MIN2(spill_budget, (signed)ctx->occupancy_remat_cap -
                             (signed)agx_reserved_registers(ctx))
      : spill_budget;
   const signed hw_budget = (signed)agx3_register_budget(ctx);
   const bool optional_sampled_cap =
      spill_budget < hw_budget && !(ctx->out && ctx->out->uses_ray_traversal);

   bool progress = false;
   const bool agx3_compute_trial_elig =
      ilp_m5_compute(ctx) ||
      (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble);
   const bool compute_trial = ctx->compute_split_remat && agx3_compute_trial_elig;

   if (compute_trial) {
      const unsigned pre_alloc = ctx->alloc;
      agx_instr **pre_def_instr = calloc(pre_alloc, sizeof(*pre_def_instr));
      agx_block **pre_def_block = calloc(pre_alloc, sizeof(*pre_def_block));
      uint32_t *pre_use_count = calloc(pre_alloc, sizeof(*pre_use_count));
      if (pre_def_instr && pre_def_block && pre_use_count) {
         agx_foreach_block(ctx, block) {
            agx_foreach_instr_in_block(block, I) {
               agx_foreach_ssa_dest(I, d) {
                  const unsigned v = I->dest[d].value;
                  pre_def_instr[v] = I;
                  pre_def_block[v] = block;
               }
               agx_foreach_ssa_src(I, i)
                  pre_use_count[I->src[i].value]++;
            }
         }
         agx_foreach_block(ctx, block) {
            agx_foreach_instr_in_block(block, I)
               progress |= remat_extract_pair(ctx, I, block, pre_def_instr,
                                              pre_def_block, pre_use_count,
                                              pre_alloc);
         }
      }
      free(pre_def_instr);
      free(pre_def_block);
      free(pre_use_count);
   }

   agx_compute_liveness(ctx);

   const unsigned orig_alloc = ctx->alloc;
   uint8_t *size16 = calloc(orig_alloc, sizeof(*size16));
   agx_instr **def_instr = calloc(orig_alloc, sizeof(*def_instr));
   agx_block **def_block = calloc(orig_alloc, sizeof(*def_block));
   int32_t *def_pos = malloc(orig_alloc * sizeof(*def_pos));
   int32_t *last_use = malloc(orig_alloc * sizeof(*last_use));
   uint32_t *use_count = calloc(orig_alloc, sizeof(*use_count));
   bool *locked_as_root = calloc(orig_alloc, sizeof(*locked_as_root));
   BITSET_WORD *live = BITSET_CALLOC(orig_alloc);
   BITSET_WORD *pinned_out = BITSET_CALLOC(orig_alloc);

   if (!size16 || !def_instr || !def_block || !def_pos || !last_use ||
       !use_count || !locked_as_root || !live || !pinned_out) {
      free(size16);
      free(def_instr);
      free(def_block);
      free(def_pos);
      free(last_use);
      free(use_count);
      free(locked_as_root);
      free(live);
      free(pinned_out);
      return progress;
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            size16[v] = agx_index_size_16(I->dest[d]);
            def_instr[v] = I;
            def_block[v] = block;
         }
      }
   }

   agx_foreach_block(ctx, block) {
      unsigned nr_ins = 0;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         nr_ins++;
      }
      if (nr_ins < 32)
         continue;

      agx_instr **ins_arr = malloc(nr_ins * sizeof(*ins_arr));
      signed *pressure = malloc((nr_ins + 1) * sizeof(*pressure));
      if (!ins_arr || !pressure) {
         free(ins_arr);
         free(pressure);
         continue;
      }

      memset(live, 0, BITSET_BYTES(orig_alloc));
      memset(pinned_out, 0, BITSET_BYTES(orig_alloc));

      signed cur_pressure = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
         if (v < orig_alloc) {
            BITSET_SET(live, v);
            BITSET_SET(pinned_out, v);
            cur_pressure += size16[v];
         }
      }

      /* Account for trailing control flow / exports after logical end. */
      bool past_end = false;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I)) {
            past_end = true;
            break;
         }
      }
      if (past_end) {
         agx_foreach_instr_in_block_rev(block, I) {
            agx_foreach_ssa_src(I, s) {
               const unsigned v = I->src[s].value;
               if (v < orig_alloc) {
                  BITSET_SET(pinned_out, v);
                  if (!BITSET_TEST(live, v)) {
                     BITSET_SET(live, v);
                     cur_pressure += size16[v];
                  }
               }
            }
            agx_foreach_ssa_dest(I, d) {
               const unsigned v = I->dest[d].value;
               if (v < orig_alloc && BITSET_TEST(live, v)) {
                  BITSET_CLEAR(live, v);
                  cur_pressure -= size16[v];
               }
            }
            if (instr_after_logical_end(I)) {
               agx_instr *prev = agx_prev_op(I);
               if (!prev || !instr_after_logical_end(prev))
                  break;
            }
         }
      }

      unsigned idx = 0;
      agx_foreach_instr_in_block(block, I) {
         if (idx == nr_ins)
            break;
         ins_arr[idx++] = I;
      }

      signed block_peak = cur_pressure;
      pressure[nr_ins] = cur_pressure;
      for (unsigned i = nr_ins; i-- > 0;) {
         const agx_instr *I = ins_arr[i];
         cur_pressure += calculate_pressure_delta_dense(I, live);
         pressure[i] = cur_pressure;
         block_peak = MAX2(block_peak, cur_pressure);
         sched_liveness_update_dense(live, I);
      }

      if (block_peak <= local_budget) {
         free(ins_arr);
         free(pressure);
         continue;
      }

      /* Reset and collect per-SSA def_pos, last_use, and use_count for all
       * values defined or read in this block (including cross-block live-ins). */
      for (unsigned i = 0; i < nr_ins; ++i) {
         const agx_instr *I = ins_arr[i];
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (v >= orig_alloc)
               continue;
            def_pos[v] = (int32_t)i;
            last_use[v] = -1;
            use_count[v] = 0;
            locked_as_root[v] = false;
         }
         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (v >= orig_alloc)
               continue;
            if (def_block[v] != block) {
               def_pos[v] = -1;
               last_use[v] = -1;
               use_count[v] = 0;
               locked_as_root[v] = false;
            }
         }
      }
      for (unsigned i = 0; i < nr_ins; ++i) {
         const agx_instr *I = ins_arr[i];
         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (v >= orig_alloc)
               continue;
            last_use[v] = (int32_t)i;
            use_count[v]++;
         }
      }

      /* Build per-SSA use position arrays only for candidate defs in this block. */
      struct util_dynarray uses_pos = UTIL_DYNARRAY_INIT;

      for (unsigned i = 0; i < nr_ins; ++i) {
         agx_instr *I = ins_arr[i];
         if (!remat_chain_is_pure_alu(I, uniforms_written))
            continue;

         const unsigned v = I->dest[0].value;
         if (v >= orig_alloc || BITSET_TEST(pinned_out, v) ||
             locked_as_root[v] || use_count[v] == 0)
            continue;

         const uint8_t sz_v = size16[v];
         if (last_use[v] <= (int32_t)i + 16)
            continue;

         /* Walk pure single-SSA-root chain up to length 4. */
         agx_instr *chain[4];
         unsigned chain_len = 0;
         unsigned cur = v;
         unsigned root = ~0u;

         while (chain_len < 4) {
            agx_instr *J = def_instr[cur];
            if (!J || def_block[cur] != block ||
                !remat_chain_is_pure_alu(J, uniforms_written) ||
                size16[cur] > sz_v) {
               root = ~0u;
               break;
            }
            const unsigned s = remat_chain_single_ssa_src(
               ctx, J, def_instr, orig_alloc, uniforms_written);
            if (s == ~0u || s >= orig_alloc) {
               root = ~0u;
               break;
            }
            chain[chain_len++] = J;

            /* Stop if s is a valid root candidate (already live past def of v,
             * or defined in another block, or has multiple uses, or is not a
             * single-use pure ALU intermediate). */
            const bool s_can_continue =
               def_block[s] == block && !BITSET_TEST(pinned_out, s) &&
               use_count[s] == 1 && def_instr[s] &&
               remat_chain_is_pure_alu(def_instr[s], uniforms_written) &&
               size16[s] <= sz_v && chain_len < 4;

            if (!s_can_continue) {
               root = s;
               break;
            }
            cur = s;
         }

         if (root == ~0u || size16[root] > sz_v)
            continue;

         const bool root_pinned = BITSET_TEST(pinned_out, root);
         const int32_t root_end = root_pinned ? (int32_t)nr_ins : last_use[root];
         if (root_end <= (int32_t)i)
            continue;

         /* Gather sorted unique use instruction positions of v in [i+1 .. last_use[v]]. */
         util_dynarray_clear(&uses_pos);
         for (unsigned p = i + 1; p <= (unsigned)last_use[v]; ++p) {
            const agx_instr *U = ins_arr[p];
            bool reads_v = false;
            agx_foreach_ssa_src(U, s) {
               if (U->src[s].value == v) {
                  reads_v = true;
                  break;
               }
            }
            if (reads_v)
               util_dynarray_append(&uses_pos, p);
         }

         const unsigned nu = util_dynarray_num_elements(&uses_pos, unsigned);
         if (nu == 0)
            continue;
         const unsigned *uarr = uses_pos.data;

         /* Find best gap (gap_start, gap_end) where v and root overlap across a
          * pressure peak > local_budget. */
         unsigned best_gap_start = 0, best_gap_end = 0;
         signed best_overlap_peak = local_budget;

         for (unsigned g = 0; g < nu; ++g) {
            const unsigned gs = (g == 0) ? i : uarr[g - 1];
            const unsigned ge = uarr[g];
            if (ge <= gs + 16)
               continue;
            if ((int32_t)gs >= root_end)
               continue;

            const unsigned overlap_hi = MIN2(ge, (unsigned)root_end);
            signed overlap_peak = 0;
            for (unsigned p = gs + 1; p < overlap_hi; ++p)
               overlap_peak = MAX2(overlap_peak, pressure[p]);

            if (overlap_peak <= best_overlap_peak)
               continue;

            /* v (size sz_v) is already live at `ge` (included in pressure[ge])
             * and size16[root] <= sz_v, so cloning the chain right before `ge`
             * only adds any dead auxiliary constant def cloned locally. */
            signed aux_const_sz = 0;
            for (unsigned step = 0; step < chain_len; ++step) {
               const agx_instr *orig = chain[step];
               agx_foreach_ssa_src(orig, cs) {
                  const unsigned cv = orig->src[cs].value;
                  if (cv >= orig_alloc)
                     continue;
                  if (remat_chain_is_const_def(ctx, def_instr[cv],
                                               uniforms_written) &&
                      !BITSET_TEST(pinned_out, cv) &&
                      last_use[cv] < (int32_t)ge) {
                     aux_const_sz = MAX2(aux_const_sz, (signed)size16[cv]);
                  }
               }
            }
            const bool allow_plateau =
               !optional_sampled_cap || block_peak <= local_budget + 32;
            const signed remat_peak =
               allow_plateau ? (pressure[ge] + aux_const_sz)
                             : (pressure[ge] + sz_v);
            const signed allowed_peak =
               (allow_plateau && (gs == i || (ge - gs >= 32 && aux_const_sz == 0)))
                  ? MAX2(local_budget, overlap_peak)
                  : MAX2(local_budget, overlap_peak - sz_v);
            if (remat_peak > allowed_peak)
               continue;

            best_overlap_peak = overlap_peak;
            best_gap_start = gs;
            best_gap_end = ge;
         }

         if (best_overlap_peak <= local_budget)
            continue;

         /* Clone the chain right before ins_arr[best_gap_end]. */
         agx_builder b =
            agx_init_builder(ctx, agx_before_instr(ins_arr[best_gap_end]));
         agx_index cur_val = agx_get_index(root, def_instr[root]
                                              ? def_instr[root]->dest[0].size
                                              : AGX_SIZE_32);
         /* Match exact size/channels of the root operand in the innermost op. */
         const agx_instr *inner = chain[chain_len - 1];
         agx_foreach_ssa_src(inner, s) {
            if (inner->src[s].value == root) {
               cur_val = inner->src[s];
               cur_val.abs = false;
               cur_val.neg = false;
               cur_val.kill = false;
               break;
            }
         }
         unsigned prev_orig = root;

         for (unsigned step = chain_len; step-- > 0;) {
            const agx_instr *orig = chain[step];
            agx_index next_dst = agx_temp_like(ctx, orig->dest[0]);
            agx_instr *cloned =
               remat_clone_instr(&b, orig, next_dst, prev_orig, cur_val);
            /* If an auxiliary constant source died before best_gap_end, clone
             * it locally right before `cloned` so we never extend its live range.
             * Rewrite every matching SSA source on `cloned` to the same temp so
             * tied-operand forms such as fmin/fmax fcmpsel(a, b, a, b, LTN/GTN)
             * stay tied and do not duplicate the constant materialization. */
            agx_foreach_ssa_src(cloned, cs) {
               const unsigned cv = cloned->src[cs].value;
               if (cv == cur_val.value || cv >= orig_alloc)
                  continue;
               if (remat_chain_is_const_def(ctx, def_instr[cv], uniforms_written) &&
                   !BITSET_TEST(pinned_out, cv) &&
                   last_use[cv] < (int32_t)best_gap_end) {
                  agx_builder cb = agx_init_builder(ctx, agx_before_instr(cloned));
                  agx_index ctmp = agx_temp_like(ctx, def_instr[cv]->dest[0]);
                  remat_clone_instr(&cb, def_instr[cv], ctmp, ~0u, agx_null());
                  agx_foreach_ssa_src(cloned, cs2) {
                     if (cloned->src[cs2].value == cv) {
                        cloned->src[cs2].value = ctmp.value;
                        cloned->src[cs2].kill = false;
                     }
                  }
               }
            }
            prev_orig = orig->dest[0].value;
            cur_val = next_dst;
         }

         /* Rewrite all uses of v at or after best_gap_end to cur_val. */
         for (unsigned p = best_gap_end; p < nr_ins; ++p) {
            agx_instr *U = ins_arr[p];
            agx_foreach_ssa_src(U, s) {
               if (U->src[s].value == v) {
                  U->src[s].value = cur_val.value;
                  U->src[s].kill = false;
               }
            }
         }

         /* Update incremental pressure[] and root_end. */
         const unsigned overlap_hi = MIN2(best_gap_end, (unsigned)root_end);
         for (unsigned p = best_gap_start + 1; p < overlap_hi; ++p)
            pressure[p] -= sz_v;
         const signed tail_delta = (signed)size16[root] - (signed)sz_v;
         if (tail_delta != 0) {
            for (unsigned p = overlap_hi; p < best_gap_end; ++p)
               pressure[p] += tail_delta;
         }
         if (!root_pinned && (int32_t)best_gap_end > last_use[root])
            last_use[root] = (int32_t)best_gap_end;
         last_use[v] = (best_gap_start == i) ? -1 : (int32_t)best_gap_start;

         locked_as_root[root] = true;
         progress = true;

         /* When splitting a later gap on a hard-spilling or near-budget block,
          * re-inspect this instruction with its shortened last_use[v] so a
          * dead prefix gap [i .. first_use] can also sink cleanly. */
         if ((!optional_sampled_cap || block_peak <= local_budget + 32) &&
             best_gap_start > i && last_use[v] > (int32_t)i + 16)
            i--;
      }

      util_dynarray_fini(&uses_pos);
      free(ins_arr);
      free(pressure);
   }

   /* Cross-block pure ALU live-range splitting on AGX3:
    * When a pure scalar 1-op ALU value v = f(srcs...) is live-through one or
    * more high-pressure bottleneck blocks H (spilling blocks > spill_budget,
    * or all-or-nothing occupancy-cliff blocks above the next higher occupancy
    * tier), and every block U reachable from H that uses v already has all of
    * f's SSA sources live-in without entering a deeper loop or rewriting phis,
    * clone f right before the first use of v in each such U. This kills v
    * across H without raising register pressure in any block. */
   const bool compute_split_trial =
      ctx->compute_split_remat && agx3_compute_trial_elig;
   const bool occupancy_trial =
      ctx->occupancy_remat_cap && !ctx->is_preamble &&
      agx_isa_is_agx3(ctx->key->dev.encoding) && !ctx->key->dev.emit_agx3d &&
      (ctx->stage == MESA_SHADER_FRAGMENT ||
       (ctx->stage == MESA_SHADER_COMPUTE &&
        ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B));
   const bool trial_extended_remat = compute_split_trial || occupancy_trial;
   /* Allow single-pass cross-block pure-ALU splitting on AGX3B/AGX3C to
    * rematerialize dead immutable operands and split 3-SSA-src ALUs across
    * spilling bottlenecks or all-or-nothing occupancy cliffs, without opening
    * trial-only partial commits or occupancy_remat_cap targeting. */
   const bool extended_remat =
      trial_extended_remat ||
      (agx_isa_is_agx3(ctx->key->dev.encoding) && !ctx->key->dev.emit_agx3d &&
       !ctx->is_preamble);
   const unsigned nr_blocks = ctx->num_blocks;
   if (nr_blocks > 1) {
      if (progress)
         agx_compute_liveness(ctx);

      void *cb_mem = ralloc_context(NULL);
      uint8_t *ra_size16 = calloc(ctx->alloc, sizeof(*ra_size16));
      uint8_t *remat_size16 = calloc(ctx->alloc, sizeof(*remat_size16));
      signed *ra_peaks = calloc(nr_blocks, sizeof(*ra_peaks));
      signed *remat_peaks = calloc(nr_blocks, sizeof(*remat_peaks));
      unsigned *loop_depth = calloc(nr_blocks, sizeof(*loop_depth));
      agx_block **blk_by_idx = calloc(nr_blocks, sizeof(*blk_by_idx));
      bool *cb_locked = calloc(orig_alloc, sizeof(*cb_locked));
      bool *cb_split = calloc(orig_alloc, sizeof(*cb_split));
      BITSET_WORD *reach = BITSET_CALLOC(nr_blocks);
      unsigned *bfs_q = malloc(nr_blocks * sizeof(*bfs_q));

      if (cb_mem && ra_size16 && remat_size16 && ra_peaks && remat_peaks &&
          loop_depth && blk_by_idx && cb_locked && cb_split && reach && bfs_q) {
         agx_foreach_block(ctx, block) {
            if (block->index < nr_blocks)
               blk_by_idx[block->index] = block;
         }

         bool has_loop = false;
         agx_foreach_block(ctx, block) {
            has_loop |= block->loop_header;
            agx_foreach_successor(block, succ) {
               if (succ->loop_header && succ->index <= block->index) {
                  for (unsigned idx = succ->index;
                       idx <= block->index && idx < nr_blocks; ++idx)
                     loop_depth[idx]++;
               }
            }
         }

         agx_foreach_instr_global(ctx, I) {
            const bool is_remat =
               I->op == AGX_OPCODE_MOV_IMM ||
               (!uniforms_written && agx_can_rematerialize_uniform(ctx, I));
            agx_foreach_ssa_dest(I, d) {
               const unsigned dv = I->dest[d].value;
               if (dv >= ctx->alloc)
                  continue;
               const uint8_t w =
                  util_next_power_of_two(agx_index_size_16(I->dest[d]));
               ra_size16[dv] = w;
               remat_size16[dv] = is_remat ? 0 : w;
            }
         }

         signed prog_ra_peak = 0;
         signed prog_remat_peak = 0;
         agx_foreach_block(ctx, block) {
            if (block->index >= nr_blocks)
               continue;
            ra_peaks[block->index] =
               ilp_block_ra_demand(ctx, block, ra_size16, cb_mem);
            remat_peaks[block->index] =
               ilp_block_ra_demand(ctx, block, remat_size16, cb_mem);
            prog_ra_peak = MAX2(prog_ra_peak, ra_peaks[block->index]);
            prog_remat_peak = MAX2(prog_remat_peak, remat_peaks[block->index]);
         }

         const bool spill_mode = prog_ra_peak > spill_budget;
         signed targets[2] = {0, 0};
         unsigned nr_targets = 0;

         if (trial_extended_remat && ctx->occupancy_remat_cap &&
             prog_ra_peak > ctx->occupancy_remat_cap) {
            targets[nr_targets++] = ctx->occupancy_remat_cap;
         } else if (spill_mode) {
            if (!optional_sampled_cap || !has_loop ||
                prog_ra_peak <= spill_budget + 32) {
               targets[nr_targets++] = spill_budget;
            }
         } else if (prog_ra_peak > 104) {
            const signed raw_target = agx_prev_occupancy_tier_max(prog_ra_peak);
            const signed remat_slack =
               4 + (signed)MAX2(2u, agx_reserved_registers(ctx));
            const bool ra_remat_already_reaches =
               !has_loop && !ctx->key->is_helper &&
               prog_remat_peak + remat_slack <= raw_target;
            if (raw_target > 0 && !ra_remat_already_reaches &&
                prog_ra_peak - raw_target <= 24) {
               /* If ilp_block_ra_demand sits within 6 halves of raw_target,
                * actual RA coloring may already be <= raw_target; try the next
                * deeper occupancy tier first, falling back to raw_target. */
               if (prog_ra_peak - raw_target <= 6 && raw_target > 104) {
                  const signed deeper = agx_prev_occupancy_tier_max(raw_target);
                  if (deeper > 0 && prog_ra_peak - deeper <= 24)
                     targets[nr_targets++] = deeper;
               }
               targets[nr_targets++] = raw_target;
            }
         }

         for (unsigned ti = 0; ti < nr_targets; ++ti) {
            const signed target = targets[ti];
            memset(cb_locked, 0, orig_alloc * sizeof(*cb_locked));
            memset(cb_split, 0, orig_alloc * sizeof(*cb_split));

            struct util_dynarray hot_blks = UTIL_DYNARRAY_INIT;
            signed *rem_over = calloc(nr_blocks, sizeof(*rem_over));
            agx_foreach_block(ctx, block) {
               if (block->index < nr_blocks &&
                   ra_peaks[block->index] > target) {
                  util_dynarray_append(&hot_blks, block);
                  rem_over[block->index] = ra_peaks[block->index] - target;
               }
            }

            struct cb_cand {
               unsigned v;
               unsigned nr_use_blks;
               agx_block *use_blks[4];
            };
            struct util_dynarray cands = UTIL_DYNARRAY_INIT;
            bool committed_this_target = false;

            if (rem_over &&
                util_dynarray_num_elements(&hot_blks, agx_block *) > 0) {
               BITSET_WORD *cand_set = BITSET_CALLOC(orig_alloc);
               if (cand_set) {
                  util_dynarray_foreach(&hot_blks, agx_block *, hp) {
                     agx_block *H = *hp;
                     U_SPARSE_BITSET_FOREACH_SET(&H->live_in, v) {
                        if (v < orig_alloc &&
                            u_sparse_bitset_test(&H->live_out, v))
                           BITSET_SET(cand_set, v);
                     }
                  }

                  unsigned v;
                  BITSET_FOREACH_SET(v, cand_set, orig_alloc) {
                     if (cb_locked[v] || cb_split[v])
                        continue;
                     agx_instr *I = def_instr[v];
                     agx_block *def_b = def_block[v];
                     if (!I || !def_b || def_b->index >= nr_blocks)
                        continue;
                     if (!remat_chain_is_pure_alu(I, uniforms_written))
                        continue;

                     unsigned ssa_srcs[3];
                     unsigned nr_ssa_srcs = 0;
                     bool src_ok = true;
                     agx_foreach_ssa_src(I, s) {
                        const unsigned sv = I->src[s].value;
                        if (sv >= orig_alloc || cb_split[sv]) {
                           src_ok = false;
                           break;
                        }
                        /* An immutable operand can be recreated at the use
                         * without carrying it across the bottleneck. */
                        if (extended_remat &&
                            remat_is_imm_or_uniform(ctx, def_instr[sv],
                                                    uniforms_written))
                           continue;
                        bool duplicate = false;
                        for (unsigned k = 0; k < nr_ssa_srcs; ++k)
                           duplicate |= sv == ssa_srcs[k];
                        if (duplicate)
                           continue;
                        if (nr_ssa_srcs >= (extended_remat ? 3 : 2)) {
                           src_ok = false;
                           break;
                        }
                        ssa_srcs[nr_ssa_srcs++] = sv;
                     }
                     if (!src_ok || (!extended_remat && nr_ssa_srcs == 0))
                        continue;

                     memset(reach, 0, BITSET_BYTES(nr_blocks));
                     unsigned qh = 0, qt = 0;
                     unsigned hits_hot = 0;

                     util_dynarray_foreach(&hot_blks, agx_block *, hp) {
                        agx_block *H = *hp;
                        if (rem_over[H->index] <= 0)
                           continue;
                        if (!u_sparse_bitset_test(&H->live_in, v) ||
                            !u_sparse_bitset_test(&H->live_out, v))
                           continue;

                        bool used_in_H = false;
                        agx_foreach_instr_in_block(H, HI) {
                           agx_foreach_ssa_src(HI, s) {
                              if (HI->src[s].value == v) {
                                 used_in_H = true;
                                 break;
                              }
                           }
                           if (used_in_H)
                              break;
                        }
                        if (used_in_H)
                           continue;

                        hits_hot++;
                        agx_foreach_successor(H, succ) {
                           if (succ->index < nr_blocks &&
                               !BITSET_TEST(reach, succ->index)) {
                              BITSET_SET(reach, succ->index);
                              bfs_q[qt++] = succ->index;
                           }
                        }
                     }
                     if (!hits_hot)
                        continue;

                     bool reach_ok = true;
                     while (qh < qt) {
                        const unsigned bi = bfs_q[qh++];
                        agx_block *B = blk_by_idx[bi];
                        if (!B)
                           continue;
                        if (B == def_b) {
                           reach_ok = false;
                           break;
                        }
                        agx_foreach_successor(B, succ) {
                           if (succ->index < nr_blocks &&
                               !BITSET_TEST(reach, succ->index)) {
                              BITSET_SET(reach, succ->index);
                              bfs_q[qt++] = succ->index;
                           }
                        }
                     }
                     if (!reach_ok)
                        continue;

                     struct cb_cand cand = {.v = v, .nr_use_blks = 0};
                     const unsigned def_depth = loop_depth[def_b->index];

                     unsigned bi;
                     BITSET_FOREACH_SET(bi, reach, nr_blocks) {
                        agx_block *U = blk_by_idx[bi];
                        if (!U)
                           continue;

                        bool phi_use = false;
                        int32_t first_v_pos = -1;
                        int32_t last_src_pos[3] = {-1, -1, -1};
                        int32_t pos = 0;

                        agx_foreach_instr_in_block(U, UI) {
                           if (UI->op == AGX_OPCODE_PHI) {
                              agx_foreach_ssa_src(UI, s) {
                                 if (UI->src[s].value == v)
                                    phi_use = true;
                              }
                           } else {
                              agx_foreach_ssa_src(UI, s) {
                                 const unsigned sv = UI->src[s].value;
                                 if (sv == v && first_v_pos < 0)
                                    first_v_pos = pos;
                                 for (unsigned k = 0; k < nr_ssa_srcs; ++k) {
                                    if (sv == ssa_srcs[k])
                                       last_src_pos[k] = pos;
                                 }
                              }
                           }
                           pos++;
                        }

                        if (phi_use) {
                           reach_ok = false;
                           break;
                        }
                        if (first_v_pos < 0)
                           continue;

                        if (loop_depth[bi] > def_depth ||
                            cand.nr_use_blks >= ARRAY_SIZE(cand.use_blks) ||
                            !u_sparse_bitset_test(&U->live_in, v)) {
                           reach_ok = false;
                           break;
                        }

                        for (unsigned k = 0; k < nr_ssa_srcs; ++k) {
                           const unsigned sv = ssa_srcs[k];
                           if (!u_sparse_bitset_test(&U->live_in, sv)) {
                              reach_ok = false;
                              break;
                           }
                           const bool sv_still_live =
                              u_sparse_bitset_test(&U->live_out, sv) ||
                              last_src_pos[k] >= first_v_pos;
                           /* A live source overlaps the clone. A dead source
                            * can be replaced only by one result that is no wider.
                            */
                           if (!sv_still_live &&
                               !(nr_ssa_srcs == 1 &&
                                 ra_size16[sv] <= ra_size16[v])) {
                              reach_ok = false;
                              break;
                           }
                        }
                        if (!reach_ok)
                           break;

                        cand.use_blks[cand.nr_use_blks++] = U;
                     }

                     if (!reach_ok || cand.nr_use_blks == 0)
                        continue;

                     util_dynarray_append(&cands, cand);
                     cb_split[v] = true;
                     for (unsigned k = 0; k < nr_ssa_srcs; ++k)
                        cb_locked[ssa_srcs[k]] = true;

                     bool any_over_left = false;
                     util_dynarray_foreach(&hot_blks, agx_block *, hp) {
                        agx_block *H = *hp;
                        if (rem_over[H->index] > 0 &&
                            u_sparse_bitset_test(&H->live_in, v) &&
                            u_sparse_bitset_test(&H->live_out, v)) {
                           bool used_in_H = false;
                           agx_foreach_instr_in_block(H, HI) {
                              agx_foreach_ssa_src(HI, s) {
                                 if (HI->src[s].value == v) {
                                    used_in_H = true;
                                    break;
                                 }
                              }
                              if (used_in_H)
                                 break;
                           }
                           if (!used_in_H)
                              rem_over[H->index] -= (signed)ra_size16[v];
                        }
                        if (rem_over[H->index] > 0)
                           any_over_left = true;
                     }

                     if (!any_over_left)
                        break;
                  }

                  free(cand_set);
               }

               bool commit_cb =
                  util_dynarray_num_elements(&cands, struct cb_cand) > 0;
               if (!spill_mode && !trial_extended_remat) {
                  util_dynarray_foreach(&hot_blks, agx_block *, hp) {
                     if (rem_over[(*hp)->index] > 0) {
                        commit_cb = false;
                        break;
                     }
                  }
               }

               if (commit_cb) {
                  util_dynarray_foreach(&cands, struct cb_cand, cp) {
                     const unsigned v = cp->v;
                     const agx_instr *orig = def_instr[v];
                     for (unsigned ui = 0; ui < cp->nr_use_blks; ++ui) {
                        agx_block *U = cp->use_blks[ui];
                        agx_instr *first_use = NULL;
                        agx_foreach_instr_in_block(U, UI) {
                           if (UI->op == AGX_OPCODE_PHI)
                              continue;
                           agx_foreach_ssa_src(UI, s) {
                              if (UI->src[s].value == v) {
                                 first_use = UI;
                                 break;
                              }
                           }
                           if (first_use)
                              break;
                        }
                        if (!first_use)
                           continue;

                        agx_builder b =
                           agx_init_builder(ctx, agx_before_instr(first_use));
                        agx_index clone_dst = agx_temp_like(ctx, orig->dest[0]);
                        agx_instr *clone =
                           remat_clone_instr(&b, orig, clone_dst, ~0u, agx_null());

                        if (extended_remat) {
                           agx_foreach_ssa_src(clone, s) {
                              unsigned sv = clone->src[s].value;
                              if (sv >= orig_alloc)
                                 continue;
                              agx_instr *def = def_instr[sv];
                              if (!remat_is_imm_or_uniform(ctx, def,
                                                          uniforms_written))
                                 continue;
                              agx_builder cb =
                                 agx_init_builder(ctx, agx_before_instr(clone));
                              agx_index tmp = agx_temp_like(ctx, def->dest[0]);
                              remat_clone_instr(&cb, def, tmp, ~0u, agx_null());
                              agx_foreach_ssa_src(clone, s2) {
                                 if (clone->src[s2].value == sv) {
                                    clone->src[s2].value = tmp.value;
                                    clone->src[s2].kill = false;
                                 }
                              }
                           }
                        }

                        agx_foreach_instr_in_block(U, UI) {
                           if (UI->op == AGX_OPCODE_PHI)
                              continue;
                           agx_foreach_ssa_src(UI, s) {
                              if (UI->src[s].value == v) {
                                 UI->src[s].value = clone_dst.value;
                                 UI->src[s].kill = false;
                              }
                           }
                        }
                     }
                     progress = true;
                  }
                  committed_this_target = true;
               }
            }

            util_dynarray_fini(&cands);
            util_dynarray_fini(&hot_blks);
            free(rem_over);
            if (committed_this_target)
               break;
         }
      }

      ralloc_free(cb_mem);
      free(ra_size16);
      free(remat_size16);
      free(ra_peaks);
      free(remat_peaks);
      free(loop_depth);
      free(blk_by_idx);
      free(cb_locked);
      free(cb_split);
      free(reach);
      free(bfs_q);
   }

   /* Clear liveness kill flags as agx_pressure_schedule() does. */
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

   free(size16);
   free(def_instr);
   free(def_block);
   free(def_pos);
   free(last_use);
   free(use_count);
   free(locked_as_root);
   free(live);
   free(pinned_out);
   return progress;
}
