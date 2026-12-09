/*
 * Copyright 2023-2024 Alyssa Rosenzweig
 * Copyright 2023-2024 Valve Corporation
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>
#include "util/bitset.h"
#include "util/ralloc.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "util/u_qsort.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * An implementation of "Register Spilling and Live-Range Splitting for SSA-Form
 * Programs" by Braun and Hack.
 */

/*
 * Next-use distances are logically in ℤ ∪ {∞}. Modeled as saturating uint32 and
 * referred to as dist_t.
 *
 * next_uses represents a next-use map. This is a sparse data structure mapping
 * variable names to next-use dist_t's. Variables with no later use (infinite
 * next-use distance) are not stored explicitly, making the time/space
 * requirements O(live variables). This is important for performance and memory
 * usage on big shaders with many blocks.
 *
 * Backed by a compact open-addressed table with power-of-two capacity.
 * Distances decrease monotonically during fixed-point propagation, so entries
 * are never removed and no tombstones are needed.
 */
#define DIST_INFINITY (UINT32_MAX)
typedef uint32_t dist_t;
#define AGX_SPILL_LOOP_EXIT_PENALTY 10000u
#define AGX_SPILL_CLEAN_EVICT_BIAS 32u

static inline dist_t
dist_sum(dist_t A, dist_t B)
{
   return (A + B < A) ? DIST_INFINITY : (A + B);
}

struct next_use_entry {
   uint32_t key; /* UINT32_MAX for empty */
   dist_t dist;
};

struct next_uses {
   void *memctx;
   struct next_use_entry *entries;
   uint32_t mask;
   uint32_t count;
};

static inline uint32_t
next_use_hash(uint32_t key)
{
   uint32_t h = key * 2654435761u;
   return h ^ (h >> 16);
}

static void
init_next_uses(struct next_uses *nu, void *memctx)
{
   nu->memctx = memctx;
   nu->entries = NULL;
   nu->mask = 0;
   nu->count = 0;
}

static void
next_uses_grow(struct next_uses *nu)
{
   uint32_t old_cap = nu->entries ? nu->mask + 1 : 0;
   uint32_t new_cap = old_cap ? old_cap * 2 : 16;
   uint32_t new_mask = new_cap - 1;
   struct next_use_entry *new_entries =
      ralloc_array(nu->memctx, struct next_use_entry, new_cap);
   memset(new_entries, 0xff, new_cap * sizeof(*new_entries));

   for (uint32_t i = 0; i < old_cap; ++i) {
      uint32_t k = nu->entries[i].key;
      if (k != UINT32_MAX) {
         uint32_t idx = next_use_hash(k) & new_mask;
         while (new_entries[idx].key != UINT32_MAX)
            idx = (idx + 1) & new_mask;
         new_entries[idx] = nu->entries[i];
      }
   }

   ralloc_free(nu->entries);
   nu->entries = new_entries;
   nu->mask = new_mask;
}

static inline bool
set_next_use_min(struct next_uses *nu, unsigned node, dist_t dist)
{
   assert(node != UINT32_MAX);
   assert(dist != DIST_INFINITY);

   if (!nu->entries || nu->count + 1 > ((nu->mask + 1) >> 2) * 3)
      next_uses_grow(nu);

   uint32_t mask = nu->mask;
   uint32_t idx = next_use_hash(node) & mask;
   for (;;) {
      struct next_use_entry *e = &nu->entries[idx];
      if (e->key == node) {
         if (dist < e->dist) {
            e->dist = dist;
            return true;
         }
         return false;
      }
      if (e->key == UINT32_MAX) {
         e->key = node;
         e->dist = dist;
         nu->count++;
         return true;
      }
      idx = (idx + 1) & mask;
   }
}

static inline dist_t
search_next_uses(const struct next_uses *nu, unsigned node)
{
   if (!nu->entries)
      return DIST_INFINITY;

   uint32_t mask = nu->mask;
   uint32_t idx = next_use_hash(node) & mask;
   for (;;) {
      const struct next_use_entry *e = &nu->entries[idx];
      if (e->key == node)
         return e->dist;
      if (e->key == UINT32_MAX)
         return DIST_INFINITY;
      idx = (idx + 1) & mask;
   }
}

#define foreach_next_use(nu, node, dist_)                                      \
   for (uint32_t _nu_i = 0, _nu_cap = (nu)->entries ? (nu)->mask + 1 : 0;      \
        _nu_i < _nu_cap; ++_nu_i)                                              \
      if ((nu)->entries[_nu_i].key != UINT32_MAX)                              \
         for (uint32_t _terminator = 1, node = (nu)->entries[_nu_i].key,       \
                       UNUSED dist_ = (nu)->entries[_nu_i].dist;               \
              _terminator != 0; _terminator = 0)

static uint32_t
instr_cycles(const agx_instr *I)
{
   return 1;
}

struct spill_block {
   /* Set of values available in the register file at the end */
   unsigned W_exit[AGX_NUM_REGS];
   unsigned nW_exit;

   unsigned W_entry[AGX_NUM_REGS];
   unsigned nW_entry;

   /* Set of live-out spilled values at the end of the block */
   unsigned *S_exit;
   unsigned nS_exit;

   unsigned *S_entry;
   unsigned nS_entry;

   /* Estimate */
   uint32_t cycles;
   bool in_loop;

   /* Next-use maps at the start/end of the block */
   struct next_uses next_use_in;
   struct next_uses next_use_out;
};

struct candidate;

struct spill_ctx {
   void *memctx;
   agx_context *shader;
   agx_block *block;

   /* Set of values currently available in the register file */
   BITSET_WORD *W;

   /* |W| = Current register pressure */
   unsigned nW;

   /* Local IPs of next-use */
   dist_t *next_uses;

   /* Scratch array (size n, all DIST_INFINITY between calls) for
    * calculate_local_next_use(). */
   dist_t *local_nu;

   /* Reusable scratch buffers for compute_w_entry() and insert_coupling_code(). */
   unsigned *freq;
   unsigned *sfreq;
   struct candidate *candidates;
   BITSET_WORD *pred_W;
   BITSET_WORD *pred_S;
   BITSET_WORD *phi_any_dests;
   BITSET_WORD *phi_raw_dests;
   BITSET_WORD *remat_spilled;
   BITSET_WORD *preloaded;
   BITSET_WORD *phi_mem_srcs;
   BITSET_WORD *edge_live_gpr;

   /* Current local IP relative to the start of the block */
   uint32_t ip;

   /* Set of live values that have been spilled. Contrary to the paper, this
    * is not a subset of W: the definition in the paper is bogus.
    */
   BITSET_WORD *S;

   /* Widths of vectors */
   uint8_t *channels;
   enum agx_size *size;

   /* Mapping of rematerializable values to their definitions, or NULL for nodes
    * that are not materializable.
    */
   agx_instr **remat;

   /* AGX3 instructions the spiller may repeat to reload a value (see
    * can_repeat_alu and can_remat_load), indexed by the node holding their
    * result or one component of it, and that component. NULL for other nodes.
    */
   agx_instr **repeat;
   uint8_t *repeat_comp;
   uint32_t *last_use_blk;

   /* Maximum register pressure allowed */
   unsigned k;

   /* Number of variables */
   unsigned n;

   /* Information on blocks indexed in source order */
   struct spill_block *blocks;

   /* Base memory index reserved for spilled indices */
   unsigned spill_base;

   /* If true, we cannot use scratch and must only rematerialize. Values that
    * cannot be rematerialized then stay in registers even when that exceeds
    * k (see keep_in_registers()).
    */
   bool remat_only;
   bool allow_repeat_load_evict;

   /* Simulation mode used to inspect loop-body survival before emitting code. */
   bool dry_run;

   /* Optional allow-list for loop-header W_entry after pruning values that are
    * evicted before every backedge. */
   const BITSET_WORD *hdr_keep;
};

static inline struct spill_block *
spill_block(struct spill_ctx *ctx, agx_block *block)
{
   return &ctx->blocks[block->index];
}

/* Calculate the register demand of a node. This is rounded up to a power-of-two
 * to match the equivalent calculations in RA.
 */
static unsigned
node_size(const struct spill_ctx *ctx, unsigned node)
{
   return util_next_power_of_two(ctx->channels[node]) *
          agx_size_align_16(ctx->size[node]);
}

/*
 * Map a control flow edge to a block. Assumes no critical edges.
 */
static agx_block *
agx_edge_to_block(agx_block *pred, agx_block *succ)
{
   /* End of predecessor is unique if there's a single successor */
   if (agx_num_successors(pred) == 1)
      return pred;

   /* The predecessor has multiple successors, meaning this is not the only
    * edge leaving the predecessor. Therefore, it is the only edge entering
    * the successor (otherwise the edge would be critical), so the start of
    * the successor is unique.
    */
   assert(agx_num_predecessors(succ) == 1 && "critical edge detected");
   return succ;
}

/*
 * Get a cursor to insert along a control flow edge: either at the start of the
 * successor or the end of the predecessor. This relies on the control flow
 * graph having no critical edges.
 */
static agx_cursor
agx_along_edge(agx_block *pred, agx_block *succ)
{
   agx_block *to = agx_edge_to_block(pred, succ);

   if (to == pred)
      return agx_after_block_logical(pred);
   else
      return agx_before_block(succ);
}

static inline agx_index
agx_index_as_mem(agx_index idx, unsigned mem_base)
{
   assert(idx.type == AGX_INDEX_NORMAL);
   assert(!idx.memory);
   idx.memory = true;
   idx.value = mem_base + idx.value;
   return idx;
}

static unsigned
chase_mem_index(agx_index ref, unsigned mem_base)
{
   assert(ref.type == AGX_INDEX_NORMAL);
   return ref.memory ? (ref.value - mem_base) : ref.value;
}

static agx_index
reconstruct_index(struct spill_ctx *ctx, unsigned node)
{
   return agx_get_vec_index(node, ctx->size[node], ctx->channels[node]);
}

bool
agx_has_uniform_store(const agx_context *ctx)
{
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_UNIFORM_STORE)
         return true;
   }
   return false;
}

static bool
is_uniform_mov(const agx_instr *I)
{
   return I->op == AGX_OPCODE_MOV && I->nr_dests == 1 && I->nr_srcs == 1 &&
          I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
          I->src[0].type == AGX_INDEX_UNIFORM && !I->src[0].memory &&
          I->src[0].size == I->dest[0].size &&
          agx_channels(I->src[0]) == agx_channels(I->dest[0]) &&
          !I->src[0].abs && !I->src[0].neg;
}

/*
 * The AGX3B and AGX3C copy forms can read any even uniform pair into any
 * 32-bit register. Post-RA lowering splits 64-bit copies into two of these
 * word copies. AGX2 reads uniforms with its own bitop. On G18G (AGX3C
 * re-encoded as agx3d, emit_agx3d), a rematerialized copy is placed under
 * register pressure, where
 * its destination is often at or above half 128, and agx3d copies into those
 * destinations have not been verified to execute correctly (the direct agx3d
 * encoder, agx3_copy_encode_uniform_to_reg32, only emits lower ones).
 */
bool
agx_can_rematerialize_uniform(const agx_context *ctx, const agx_instr *I)
{
   return ctx->key &&
          (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
           (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
            !agx_is_g18g(&ctx->key->dev))) &&
          !ctx->is_preamble && !ctx->uniforms_written &&
          is_uniform_mov(I) && agx_channels(I->dest[0]) == 1 &&
          (I->dest[0].size == AGX_SIZE_32 || I->dest[0].size == AGX_SIZE_64 ||
           (I->dest[0].size == AGX_SIZE_16 &&
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C)) &&
          I->src[0].value <= AGX_NUM_UNIFORMS - agx_size_align_16(I->src[0].size) &&
          !(I->src[0].value & 1);
}

static void
record_uniform_split(agx_context *ctx, void *memctx, const agx_instr *split,
                     const agx_instr *mov, agx_instr **remat)
{
   agx_foreach_ssa_dest(split, d) {
      agx_index dst = split->dest[d], src = mov->src[0];
      unsigned align = agx_size_align_16(src.size);

      if (dst.memory || dst.size != src.size || agx_channels(dst) != 1 ||
          d >= agx_channels(src) ||
          src.value > AGX_NUM_UNIFORMS - (d + 1) * align)
         continue;

      src.value += d * align;
      src.channels_m1 = 0;
      agx_instr copy = {
         .op = AGX_OPCODE_MOV, .nr_dests = 1, .nr_srcs = 1,
         .dest = &dst, .src = &src,
      };
      if (!agx_can_rematerialize_uniform(ctx, &copy))
         continue;

      /* Keep the scalar recipe outside the original instruction stream. */
      agx_builder b = {.shader = ctx};
      agx_instr *scalar = agx_alloc_instr(&b, AGX_OPCODE_MOV, 1, 1);
      ralloc_steal(memctx, scalar);
      scalar->dest[0] = dst;
      scalar->src[0] = src;
      remat[dst.value] = scalar;
   }
}

static bool
can_remat(agx_context *ctx, agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_MOV_IMM:
   case AGX_OPCODE_GET_SR:
      return true;
   default:
      return agx_can_rematerialize_uniform(ctx, I);
   }
}

static agx_instr *
remat_to(agx_builder *b, agx_index dst, struct spill_ctx *ctx, unsigned node)
{
   agx_instr *I = ctx->remat[node];
   assert(can_remat(b->shader, I));

   switch (I->op) {
   case AGX_OPCODE_MOV:
      return agx_mov_to(b, dst, I->src[0]);
   case AGX_OPCODE_MOV_IMM:
      return agx_mov_imm_to(b, dst, I->imm);
   case AGX_OPCODE_GET_SR:
      return agx_get_sr_to(b, dst, I->sr);
   default:
      UNREACHABLE("invalid remat");
   }
}

/*
 * On AGX3, a spilled value can often be computed again instead of filled from
 * its spill slot: by repeating the device load that produced it, where one
 * load replaces a fill per component, or the arithmetic instruction that did.
 * Once no fill reads the slot, DCE removes the spill stores too.
 *
 * Repeating must yield the same value anywhere the value is live. Arithmetic
 * qualifies if it reads nothing but its operands. A load qualifies if it reads
 * memory that nothing writes (memory_can_reorder, from nir_opt_access, which
 * allows rematerializing such reads). Any operand the spiller does not have
 * in the register file must be recreated with room for each temporary.
 */
static unsigned
remat_load_elem_bytes(const agx_instr *L)
{
   switch (L->format) {
   case AGX_FORMAT_I16:
   case AGX_FORMAT_F16:
      return 2;
   case AGX_FORMAT_I32:
      return 4;
   default:
      return 0;
   }
}

static bool
can_remat_load(const agx_context *ctx, const agx_instr *L)
{
   if (!ctx->key || !agx_isa_is_agx3(ctx->key->dev.encoding) ||
       L->op != AGX_OPCODE_DEVICE_LOAD || !L->memory_can_reorder ||
       L->memory_is_packed || ctx->is_preamble || L->nr_dests != 1 ||
       L->dest[0].type != AGX_INDEX_NORMAL || L->dest[0].memory ||
       L->mask != BITFIELD_MASK(agx_channels(L->dest[0])))
      return false;

   /* One memory element per register component */
   if (remat_load_elem_bytes(L) != agx_size_align_16(L->dest[0].size) * 2)
      return false;

   agx_foreach_src(L, s) {
      const agx_index src = L->src[s];

      if (src.type == AGX_INDEX_UNIFORM) {
         if (ctx->uniforms_written)
            return false;
      } else if (src.type == AGX_INDEX_NORMAL) {
         if (src.memory)
            return false;
      } else if (src.type != AGX_INDEX_IMMEDIATE) {
         return false;
      }
   }

   return true;
}

static bool
can_repeat_alu(const agx_context *ctx, const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_MOV:
      /* Uniform copies have their own encoding restrictions. */
      if (I->src[0].type != AGX_INDEX_NORMAL)
         return false;
      break;
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_SIN_PT_1:
   case AGX_OPCODE_SIN_PT_2:
   case AGX_OPCODE_SINC_AGX3:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_F2BF_AGX3:
   case AGX_OPCODE_FADD_BF16_AGX3:
   case AGX_OPCODE_FMUL_BF16_AGX3:
   case AGX_OPCODE_FFMA_BF16_AGX3:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_FCMP:
   case AGX_OPCODE_ICMP:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_SIGNEXT:
   case AGX_OPCODE_NOT:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
   case AGX_OPCODE_CONVERT:
   case AGX_OPCODE_FLTNORM_AGX3:
   case AGX_OPCODE_NORMFLT_AGX3:
   case AGX_OPCODE_PACK_RGB10A2_AGX3:
   case AGX_OPCODE_UNPACK_RGB10A2_AGX3:
      break;
   default:
      return false;
   }

   /* A texture coordinate producer is paired with its sample */
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) || ctx->is_preamble ||
       I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory || I->agx3_tex_coord_stage ||
       I->agx3_tex_coord_component || I->agx3_tex_coord_start)
      return false;

   agx_foreach_src(I, s) {
      const agx_index src = I->src[s];

      if (src.type == AGX_INDEX_UNIFORM) {
         if (ctx->uniforms_written)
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
can_repeat_collect(const agx_context *ctx, const agx_instr *I)
{
   if (I->op != AGX_OPCODE_COLLECT || !ctx->key ||
       !agx_isa_is_agx3(ctx->key->dev.encoding) || ctx->is_preamble ||
       I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory || I->agx3_tex_coord_stage ||
       I->agx3_tex_coord_component || I->agx3_tex_coord_start)
      return false;

   agx_foreach_src(I, s) {
      const agx_index src = I->src[s];
      if (src.type == AGX_INDEX_UNIFORM) {
         if (ctx->uniforms_written)
            return false;
      } else if (src.type == AGX_INDEX_NORMAL) {
         if (src.memory)
            return false;
      } else if (src.type != AGX_INDEX_IMMEDIATE &&
                 src.type != AGX_INDEX_NULL &&
                 src.type != AGX_INDEX_UNDEF) {
         return false;
      }
   }

   return true;
}

static bool
can_repeat_split(const agx_context *ctx, const agx_instr *I)
{
   return I->op == AGX_OPCODE_SPLIT && ctx->key &&
          agx_isa_is_agx3(ctx->key->dev.encoding) && !ctx->is_preamble &&
          I->nr_srcs == 1 && I->src[0].type == AGX_INDEX_NORMAL &&
          !I->src[0].memory && I->nr_dests >= 1;
}

/* Byte offset of a load of `comp` onwards, if it is still encodable */
static bool
remat_load_offset(const agx_instr *L, unsigned comp, int16_t *offset)
{
   if (L->op != AGX_OPCODE_DEVICE_LOAD) {
      *offset = 0;
      return true;
   }

   const unsigned bytes = remat_load_elem_bytes(L);
   const int32_t off = L->memory_byte_offset + (int32_t)(comp * bytes);

   if (off > INT16_MAX)
      return false;

   /* An immediate index folds into the offset, which must then fit too */
   if (comp && L->src[1].type == AGX_INDEX_IMMEDIATE) {
      const unsigned shift = L->shift +
         (L->memory_index_is_bytes ? 0 : util_logbase2(bytes));
      const int64_t total = ((int64_t)L->src[1].value << shift) + off;

      if (total < INT16_MIN || total > INT16_MAX)
         return false;
   }

   *offset = off;
   return true;
}

#define AGX_REMAT_TREE_MAX_ALU   4
#define AGX_REPEAT_DAG_MAX       8
#define AGX_REPEAT_DAG_MAX_LOADS 3

struct repeat_plan {
   /* Repeatable DAG in topological order (root last). Each node in tree[] is
    * defined by ctx->repeat[tree[t]]; tree_remat_mask[t] marks SSA source
    * slots of ctx->repeat[tree[t]] that must be rematerialized via remat_to()
    * rather than read from regs or an earlier tree[] entry. */
   unsigned tree[AGX_REPEAT_DAG_MAX];
   uint32_t tree_remat_mask[AGX_REPEAT_DAG_MAX];
   uint8_t tree_len;
};

static bool
collect_repeat_dag_rec(const struct spill_ctx *ctx, unsigned node,
                       const BITSET_WORD *regs, bool in_loop,
                       unsigned tree[AGX_REPEAT_DAG_MAX],
                       uint32_t remat_mask[AGX_REPEAT_DAG_MAX],
                       uint8_t *len, unsigned *n_loads, unsigned depth)
{
   for (unsigned i = 0; i < *len; ++i) {
      if (tree[i] == node)
         return true;
   }

   /* All `depth` ancestors on the recursion stack and `node` itself are
    * distinct from each other and from the `*len` already-completed nodes in
    * `tree`, so recursing further cannot stay within AGX_REPEAT_DAG_MAX.
    */
   if (*len + depth >= AGX_REPEAT_DAG_MAX)
      return false;

   const agx_instr *I = ctx->repeat[node];
   if (!I)
      return false;

   const bool is_load = I->op == AGX_OPCODE_DEVICE_LOAD;
   if (is_load) {
      int16_t off;
      /* Allow up to AGX_REPEAT_DAG_MAX_LOADS reorderable device_loads outside
       * loops (e.g. a 64-bit descriptor load pair collected into a dependent
       * device_load). Inside loops, allow at most one reorderable device_load
       * in the DAG (whether directly at the root or feeding pure repeatable
       * ALU/collect/split ops) so nested or multi-load chains stay spilled. */
      const unsigned max_loads = in_loop ? 1u : AGX_REPEAT_DAG_MAX_LOADS;
      if (*n_loads >= max_loads || !I->memory_can_reorder ||
          I->memory_is_packed || ctx->shader->uniforms_written ||
          !remat_load_offset(I, ctx->repeat_comp[node], &off))
         return false;
      (*n_loads)++;
   }

   uint32_t mask = 0;
   agx_foreach_ssa_src(I, s) {
      unsigned v = I->src[s].value;
      if (BITSET_TEST(regs, v))
         continue;
      if (ctx->remat[v]) {
         if (s >= AGX_MAX_NORMAL_SOURCES)
            return false;
         mask |= BITFIELD_BIT(s);
         continue;
      }
      if (!collect_repeat_dag_rec(ctx, v, regs, in_loop, tree, remat_mask, len,
                                  n_loads, depth + 1))
         return false;
   }

   if (*len >= AGX_REPEAT_DAG_MAX)
      return false;

   tree[*len] = node;
   remat_mask[*len] = mask;
   (*len)++;
   return true;
}

static bool
plan_repeat_dag(const struct spill_ctx *ctx, unsigned node,
                const BITSET_WORD *regs, unsigned room, bool in_loop,
                struct repeat_plan *plan)
{
   uint8_t len = 0;
   unsigned n_loads = 0;
   if (!collect_repeat_dag_rec(ctx, node, regs, in_loop, plan->tree,
                               plan->tree_remat_mask, &len, &n_loads, 0) ||
       len == 0)
      return false;

   /* Track exact liveness of intermediate DAG temporaries across every step
    * t = 0..len-1. The final result `node` (tree[len-1]) is already accounted
    * for in W, so its registers are free while computing intermediates
    * (avail = room + size(node)). */
   unsigned last_use[AGX_REPEAT_DAG_MAX];
   for (unsigned t = 0; t < len; ++t)
      last_use[t] = t;
   for (unsigned t = 0; t < len; ++t) {
      const agx_instr *T = ctx->repeat[plan->tree[t]];
      agx_foreach_ssa_src(T, s) {
         if (plan->tree_remat_mask[t] & BITFIELD_BIT(s))
            continue;
         unsigned sv = T->src[s].value;
         for (unsigned p = 0; p < t; ++p) {
            if (plan->tree[p] == sv)
               last_use[p] = t;
         }
      }
   }

   const unsigned avail = room + node_size(ctx, node);
   for (unsigned t = 0; t < len; ++t) {
      unsigned live = 0;
      for (unsigned p = 0; p < t; ++p) {
         if (last_use[p] >= t)
            live += node_size(ctx, plan->tree[p]);
      }

      const agx_instr *T = ctx->repeat[plan->tree[t]];
      unsigned remat_sz = 0;
      agx_foreach_ssa_src(T, s) {
         if (!(plan->tree_remat_mask[t] & BITFIELD_BIT(s)))
            continue;
         unsigned sv = T->src[s].value;
         bool dupe = false;
         for (unsigned q = 0; q < s; ++q) {
            if ((plan->tree_remat_mask[t] & BITFIELD_BIT(q)) &&
                T->src[q].value == sv) {
               dupe = true;
               break;
            }
         }
         if (!dupe)
            remat_sz += node_size(ctx, sv);
      }

      if (live + remat_sz + node_size(ctx, plan->tree[t]) > avail)
         return false;
   }

   plan->tree_len = len;
   return true;
}

/* Follow original SSA definitions through a pure-ALU tree rooted strictly in
 * source-free rematerializable values. Used both to prioritize register-free
 * repeat reloads and by eviction/loop-room heuristics.
 */

static bool
collect_remat_alu_tree_rec(const struct spill_ctx *ctx, unsigned node,
                           unsigned tree[AGX_REMAT_TREE_MAX_ALU],
                           uint8_t *len, unsigned *leaf_peak, unsigned depth)
{
   for (unsigned i = 0; i < *len; ++i) {
      if (tree[i] == node)
         return true;
   }

   /* All `depth` ancestors on the recursion stack and `node` itself are
    * distinct from each other and from the `*len` already-completed nodes in
    * `tree`, so recursing further cannot stay within AGX_REMAT_TREE_MAX_ALU.
    */
   if (*len + depth >= AGX_REMAT_TREE_MAX_ALU)
      return false;

   const agx_instr *I = ctx->repeat[node];
   if (!I || I->op == AGX_OPCODE_DEVICE_LOAD || I->op == AGX_OPCODE_COLLECT ||
       (I->op == AGX_OPCODE_SPLIT &&
        (!ctx->remat[I->src[0].value] ||
         node_size(ctx, I->src[0].value) > 4)))
      return false;

   unsigned remat_leaves = 0;
   agx_foreach_ssa_src(I, s) {
      unsigned v = I->src[s].value;
      bool dupe = false;
      for (unsigned p = 0; p < s; ++p) {
         if (I->src[p].type == AGX_INDEX_NORMAL && !I->src[p].memory &&
             I->src[p].value == v) {
            dupe = true;
            break;
         }
      }
      if (dupe)
         continue;

      if (ctx->remat[v]) {
         remat_leaves += node_size(ctx, v);
      } else if (!collect_remat_alu_tree_rec(ctx, v, tree, len, leaf_peak,
                                             depth + 1)) {
         return false;
      }
   }

   if (*len >= AGX_REMAT_TREE_MAX_ALU)
      return false;

   tree[(*len)++] = node;
   *leaf_peak = MAX2(*leaf_peak, remat_leaves);
   return true;
}

static bool
plan_remat_alu_tree(const struct spill_ctx *ctx, unsigned node, unsigned room,
                    unsigned tree[AGX_REMAT_TREE_MAX_ALU], uint8_t *out_len)
{
   uint8_t len = 0;
   unsigned leaf_peak = 0;
   if (!collect_remat_alu_tree_rec(ctx, node, tree, &len, &leaf_peak, 0) ||
       len == 0)
      return false;

   unsigned non_root_sz = 0;
   for (unsigned i = 0; i + 1 < len; ++i)
      non_root_sz += node_size(ctx, tree[i]);

   unsigned root_in_sz = 0;
   const agx_instr *root = ctx->repeat[node];
   agx_foreach_ssa_src(root, s) {
      unsigned v = root->src[s].value;
      bool dupe = false;
      for (unsigned p = 0; p < s; ++p) {
         if (root->src[p].type == AGX_INDEX_NORMAL && !root->src[p].memory &&
             root->src[p].value == v) {
            dupe = true;
            break;
         }
      }
      if (!dupe)
         root_in_sz += node_size(ctx, v);
   }

   const unsigned intermediate_room = room + node_size(ctx, node);
   if (root_in_sz > room || non_root_sz + leaf_peak > intermediate_room)
      return false;

   *out_len = len;
   return true;
}

static bool
is_remat_alu_tree(const struct spill_ctx *ctx, unsigned node)
{
   unsigned tree[AGX_REMAT_TREE_MAX_ALU];
   uint8_t len = 0;
   unsigned leaf_peak = 0;
   return collect_remat_alu_tree_rec(ctx, node, tree, &len, &leaf_peak, 0) &&
          len > 0;
}

static bool
can_reload_by_repeat(struct spill_ctx *ctx, unsigned node,
                     const BITSET_WORD *regs, unsigned room,
                     bool in_loop, struct repeat_plan *plan)
{
   const agx_instr *L = ctx->repeat[node];
   int16_t offset;

   *plan = (struct repeat_plan){0};
   if (!L || !remat_load_offset(L, ctx->repeat_comp[node], &offset))
      return false;

   /* Prefer a purely rematerializable ALU tree first so reloads that need no
    * live register leaves never introduce ordering dependencies on sibling
    * reloads. */
   if (L->op != AGX_OPCODE_DEVICE_LOAD && L->op != AGX_OPCODE_COLLECT &&
       plan_remat_alu_tree(ctx, node, room, plan->tree, &plan->tree_len)) {
      for (unsigned t = 0; t < plan->tree_len; ++t) {
         const agx_instr *T = ctx->repeat[plan->tree[t]];
         uint32_t mask = 0;
         agx_foreach_ssa_src(T, s) {
            if (ctx->remat[T->src[s].value]) {
               assert(s < AGX_MAX_NORMAL_SOURCES);
               mask |= BITFIELD_BIT(s);
            }
         }
         plan->tree_remat_mask[t] = mask;
      }
      return true;
   }

   return plan_repeat_dag(ctx, node, regs, room, in_loop, plan);
}

/* Whether the plan reads v from the existing register file. */
static bool
repeat_reads(const struct spill_ctx *ctx, unsigned node,
             const struct repeat_plan *plan, unsigned v)
{
   for (unsigned t = 0; t < plan->tree_len; ++t) {
      const agx_instr *T = ctx->repeat[plan->tree[t]];
      agx_foreach_ssa_src(T, s) {
         if (T->src[s].value != v ||
             (plan->tree_remat_mask[t] & BITFIELD_BIT(s)))
            continue;
         bool in_tree = false;
         for (unsigned p = 0; p < t; ++p) {
            if (plan->tree[p] == v) {
               in_tree = true;
               break;
            }
         }
         if (!in_tree)
            return true;
      }
   }

   return false;
}

static agx_instr *
repeat_to(agx_builder *b, const agx_instr *L, agx_index dst, unsigned comp)
{
   if (L->op == AGX_OPCODE_SPLIT) {
      agx_instr *I = agx_alloc_instr(b, AGX_OPCODE_SPLIT, L->nr_dests, 1);
      for (unsigned d = 0; d < L->nr_dests; ++d)
         I->dest[d] = (d == comp) ? dst : agx_null();
      I->src[0] = L->src[0];
      agx_builder_insert(&b->cursor, I);
      return I;
   }

   agx_instr *I = agx_alloc_instr(b, L->op, 1, L->nr_srcs);
   agx_index *dest = I->dest, *src = I->src;
   memcpy(I, L, sizeof(*I));
   I->dest = dest;
   I->src = src;
   I->nr_dests = 1;
   memcpy(src, L->src, sizeof(*src) * L->nr_srcs);

   /* Sources are renamed to their reaching copies by SSA repair */
   dest[0] = dst;
   agx_builder_insert(&b->cursor, I);
   return I;
}

static void
repeat_replace_src(agx_instr *I, unsigned node, agx_index new_src)
{
   agx_foreach_ssa_src(I, s) {
      if (I->src[s].value == node)
         I->src[s].value = new_src.value;
   }
}

static void
reload_by_repeat(agx_builder *b, struct spill_ctx *ctx, unsigned node,
                 const struct repeat_plan *plan)
{
   const agx_index dst = reconstruct_index(ctx, node);
   assert(plan->tree_len > 0 && plan->tree_len <= AGX_REPEAT_DAG_MAX);

   agx_index vals[AGX_REPEAT_DAG_MAX];
   for (unsigned t = 0; t < plan->tree_len; ++t) {
      const unsigned tn = plan->tree[t];
      const agx_instr *T = ctx->repeat[tn];
      vals[t] = (t + 1 == plan->tree_len)
                   ? dst
                   : agx_temp_like(ctx->shader, reconstruct_index(ctx, tn));

      unsigned remat_ids[AGX_MAX_NORMAL_SOURCES];
      agx_index remat_tmps[AGX_MAX_NORMAL_SOURCES];
      unsigned n_remat = 0;
      agx_foreach_ssa_src(T, src) {
         const unsigned sv = T->src[src].value;
         if (!(plan->tree_remat_mask[t] & BITFIELD_BIT(src)))
            continue;
         bool seen = false;
         for (unsigned r = 0; r < n_remat; ++r) {
            if (remat_ids[r] == sv) {
               seen = true;
               break;
            }
         }
         if (!seen) {
            assert(n_remat < ARRAY_SIZE(remat_ids));
            remat_ids[n_remat] = sv;
            remat_tmps[n_remat] =
               agx_temp_like(ctx->shader, reconstruct_index(ctx, sv));
            remat_to(b, remat_tmps[n_remat], ctx, sv);
            n_remat++;
         }
      }

      agx_instr *emitted = repeat_to(b, T, vals[t], ctx->repeat_comp[tn]);
      for (unsigned r = 0; r < n_remat; ++r)
         repeat_replace_src(emitted, remat_ids[r], remat_tmps[r]);
      for (unsigned prev = 0; prev < t; ++prev)
         repeat_replace_src(emitted, plan->tree[prev], vals[prev]);

      if (emitted->op == AGX_OPCODE_DEVICE_LOAD) {
         int16_t toff;
         ASSERTED bool tok = remat_load_offset(T, ctx->repeat_comp[tn], &toff);
         assert(tok);
         emitted->mask = BITFIELD_MASK(agx_channels(vals[t]));
         emitted->memory_byte_offset = toff;

         /* Fragment loads at immediate indices may need reordering after RA */
         ctx->shader->spilled_by_load = true;
      }
   }
}

static void
record_spill(struct spill_ctx *ctx)
{
   if (!ctx->shader->key->has_scratch)
      ctx->shader->ra_failed = true;
   if (ctx->remat_only)
      ctx->shader->remat_fallback_spilled = true;
   ctx->shader->has_spill_pcopy_reserved = true;
}

static void
insert_spill(agx_builder *b, struct spill_ctx *ctx, unsigned node)
{
   if (!ctx->remat[node]) {
      /* Values that cannot be rematerialized go to scratch. Only the full
       * spill pass evicts them: the remat-only pass keeps them in registers
       * (keep_in_registers()). */
      record_spill(ctx);

      agx_index idx = reconstruct_index(ctx, node);
      agx_mov_to(b, agx_index_as_mem(idx, ctx->spill_base), idx);
   }
}

static void
insert_reload_at(agx_builder *b, struct spill_ctx *ctx, unsigned node,
                 bool by_repeat, const struct repeat_plan *plan)
{
   agx_index idx = reconstruct_index(ctx, node);

   /* Reloading breaks SSA, but agx_repair_ssa will repair */
   if (ctx->remat[node]) {
      remat_to(b, idx, ctx, node);
   } else if (by_repeat) {
      reload_by_repeat(b, ctx, node, plan);
   } else {
      agx_mov_to(b, idx, agx_index_as_mem(idx, ctx->spill_base));
   }
}

static void
insert_reload(struct spill_ctx *ctx, agx_block *block, agx_cursor cursor,
              unsigned node, bool by_repeat, const struct repeat_plan *plan)
{
   agx_builder b = agx_init_builder(ctx->shader, cursor);
   insert_reload_at(&b, ctx, node, by_repeat, plan);
}

/* Insert into the register file */
static void
insert_W(struct spill_ctx *ctx, unsigned v)
{
   assert(v < ctx->n);
   assert(!BITSET_TEST(ctx->W, v));

   BITSET_SET(ctx->W, v);
   ctx->nW += node_size(ctx, v);
}

/* Remove from the register file */
static void
remove_W(struct spill_ctx *ctx, unsigned v)
{
   assert(v < ctx->n);
   assert(BITSET_TEST(ctx->W, v));

   BITSET_CLEAR(ctx->W, v);
   ctx->nW -= node_size(ctx, v);
}

static void
remove_W_if_present(struct spill_ctx *ctx, unsigned v)
{
   assert(v < ctx->n);

   if (BITSET_TEST(ctx->W, v))
      remove_W(ctx, v);
}

struct candidate {
   unsigned node;
   dist_t dist;
   uint8_t tier;
};

/*
 * The remat-only pass is an occupancy optimization: it lowers pressure towards
 * a smaller budget by rematerializing constants, but the program already fits
 * the full register file without it. Its budget is only an estimate, so it may
 * be unreachable by rematerialization alone. Never move a value that cannot be
 * rematerialized out of the register file to meet it: keep the value and let
 * W exceed k. Register allocation measures the result and allocates it under
 * the full budget when the estimate was missed (agx_ra()). The pressure of the
 * result never exceeds the original program's, since every rematerialized
 * value is recreated inside the live range of the value it replaces.
 *
 * Any other choice introduces scratch traffic that the program without
 * rematerialization does not need.
 */
static bool
keep_in_registers(const struct spill_ctx *ctx, unsigned node)
{
   return ctx->remat_only && !ctx->remat[node];
}

static bool
is_remat_only_alu(const struct spill_ctx *ctx, unsigned node)
{
   const agx_instr *I = ctx->repeat[node];
   if (!I || I->op == AGX_OPCODE_DEVICE_LOAD || I->op == AGX_OPCODE_COLLECT ||
       (I->op == AGX_OPCODE_SPLIT &&
        (!ctx->remat[I->src[0].value] ||
         node_size(ctx, I->src[0].value) > 4)))
      return false;

   unsigned remat_src = ~0u;
   agx_foreach_ssa_src(I, s) {
      unsigned v = I->src[s].value;
      if (!ctx->remat[v])
         return false;
      if (remat_src != ~0u && remat_src != v)
         return false;
      remat_src = v;
   }
   return true;
}

static inline dist_t
candidate_next_use_dist(const struct spill_ctx *ctx, bool use_entry_nu,
                        unsigned v)
{
   if (use_entry_nu)
      return search_next_uses(&ctx->blocks[ctx->block->index].next_use_in, v);

   assert(ctx->next_uses != NULL);
   const dist_t nu = ctx->next_uses[v];
   if (nu == DIST_INFINITY)
      return DIST_INFINITY;
   return nu >= ctx->ip ? nu - ctx->ip : 0;
}

static bool
is_cheap_repeat_candidate(const struct spill_ctx *ctx, unsigned node,
                          dist_t node_dist, bool use_entry_nu)
{
   if (ctx->remat_only || node_dist == 0)
      return false;

   const agx_instr *I = ctx->repeat[node];
   if (!I)
      return false;

   const bool is_load = I->op == AGX_OPCODE_DEVICE_LOAD;
   const struct spill_block *sb = &ctx->blocks[ctx->block->index];
   const bool in_loop = sb->in_loop;
   const bool cross_block = node_dist >= sb->cycles - ctx->ip;
   if ((!in_loop || node_dist >= AGX_SPILL_LOOP_EXIT_PENALTY) &&
       !is_load && I->op != AGX_OPCODE_COLLECT &&
       is_remat_alu_tree(ctx, node))
      return true;

   if (is_load) {
      int16_t offset;
      if (!ctx->allow_repeat_load_evict ||
          (in_loop && node_dist < AGX_SPILL_LOOP_EXIT_PENALTY) ||
          !I->memory_can_reorder || I->memory_is_packed ||
          ctx->shader->uniforms_written ||
          !remat_load_offset(I, ctx->repeat_comp[node], &offset))
         return false;
   }

   /* Prefer evicting a repeatable pure ALU or reorderable load over spilling a
    * non-repeatable value when every non-remat SSA source is either itself
    * remat-derived (for ALU) or a single live register in W with a closer next
    * use so reload_by_repeat can recompute it without scratch. */
   unsigned non_remat_srcs = 0;
   unsigned remat_alu_srcs = 0;
   unsigned repeated_alu_srcs = 0;
   unsigned remat_srcs = 0;
   unsigned remat_seen[2] = {~0u, ~0u};
   agx_foreach_ssa_src(I, s) {
      unsigned v = I->src[s].value;
      if (ctx->remat[v]) {
         if (v != remat_seen[0] && v != remat_seen[1]) {
            if (remat_srcs == ARRAY_SIZE(remat_seen))
               return false;
            remat_seen[remat_srcs++] = v;
         }
         continue;
      }
      if (!is_load && is_remat_only_alu(ctx, v)) {
         remat_alu_srcs++;
         continue;
      }
      if (!BITSET_TEST(ctx->W, v)) {
         const agx_instr *J =
            !is_load && I->op != AGX_OPCODE_COLLECT &&
               I->op != AGX_OPCODE_SPLIT
               ? ctx->repeat[v]
               : NULL;
         if (!J || J->op == AGX_OPCODE_DEVICE_LOAD ||
             J->op == AGX_OPCODE_COLLECT || J->op == AGX_OPCODE_SPLIT)
            return false;
         unsigned j_live = ~0u;
         unsigned j_remat = ~0u;
         bool j_uses_k = false;
         bool j_ok = true;
         agx_foreach_ssa_src(J, js) {
            unsigned jv = J->src[js].value;
            if (ctx->remat[jv]) {
               if (j_uses_k || (j_remat != ~0u && j_remat != jv)) {
                  j_ok = false;
                  break;
               }
               j_remat = jv;
               continue;
            }
            if (j_live != ~0u && j_live != jv) {
               j_ok = false;
               break;
            }
            if (!BITSET_TEST(ctx->W, jv)) {
               if (j_remat != ~0u) {
                  j_ok = false;
                  break;
               }
               /* Also allow 2-hop pure ALU J -> K -> leaf in W (matches plan->inner). */
               const agx_instr *K = !in_loop ? ctx->repeat[jv] : NULL;
               if (!K || K->op == AGX_OPCODE_DEVICE_LOAD ||
                   K->op == AGX_OPCODE_COLLECT || K->op == AGX_OPCODE_SPLIT) {
                  j_ok = false;
                  break;
               }
               unsigned k_live = ~0u;
               unsigned k_remat = ~0u;
               bool k_ok = true;
               agx_foreach_ssa_src(K, ks) {
                  unsigned kv = K->src[ks].value;
                  if (ctx->remat[kv]) {
                     if (k_remat != ~0u && k_remat != kv) {
                        k_ok = false;
                        break;
                     }
                     k_remat = kv;
                     continue;
                  }
                  if (k_live != ~0u && k_live != kv) {
                     k_ok = false;
                     break;
                  }
                  const dist_t kv_dist =
                     candidate_next_use_dist(ctx, use_entry_nu, kv);
                  const bool k_nearby =
                     node_dist < 256 &&
                     kv_dist < 256 &&
                     kv_dist < node_dist + 96;
                  if (!BITSET_TEST(ctx->W, kv) ||
                      (cross_block && ctx->last_use_blk[kv] < ctx->last_use_blk[node]) ||
                      (kv_dist >= node_dist && !k_nearby)) {
                     k_ok = false;
                     break;
                  }
                  k_live = kv;
               }
               if (!k_ok || k_live == ~0u) {
                  j_ok = false;
                  break;
               }
               j_uses_k = true;
               j_live = k_live;
               continue;
            }
            const dist_t jv_dist =
               candidate_next_use_dist(ctx, use_entry_nu, jv);
            const bool j_nearby =
               !in_loop && node_dist < 256 &&
               jv_dist < node_dist + 32 &&
               jv_dist < 256;
            if ((cross_block && ctx->last_use_blk[jv] < ctx->last_use_blk[node]) ||
                (jv_dist >= node_dist && !j_nearby)) {
               j_ok = false;
               break;
            }
            j_live = jv;
         }
         if (!j_ok || j_live == ~0u)
            return false;
         repeated_alu_srcs++;
         non_remat_srcs++;
         continue;
      }
      const dist_t v_dist = candidate_next_use_dist(ctx, use_entry_nu, v);
      const bool v_nearby =
         !in_loop && !is_load && I->op != AGX_OPCODE_COLLECT &&
         node_dist < 256 &&
         v_dist < node_dist + 32 &&
         v_dist < 256;
      if ((cross_block && ctx->last_use_blk[v] < ctx->last_use_blk[node]) ||
          (v_dist >= node_dist && !v_nearby))
         return false;
      non_remat_srcs++;
   }

   if (is_load && non_remat_srcs > 0)
      return false;

   /* can_reload_by_repeat supports at most one repeated ALU operand; a binary
    * ALU op may combine one live register source with one repeated ALU or
    * second live source outside loops. */
   const unsigned max_alu_srcs =
      (!in_loop && !is_load && I->op == AGX_OPCODE_FADD &&
       node_dist < 256 && ctx->k <= 144) ? 2u : 1u;
   return non_remat_srcs <= max_alu_srcs &&
          (remat_alu_srcs + repeated_alu_srcs) <= 1 &&
          (non_remat_srcs + remat_alu_srcs) <= max_alu_srcs &&
          (remat_srcs + remat_alu_srcs + repeated_alu_srcs) <= 2;
}

/*
 * On AGX3, a read-only device_load outside loops whose address operands are
 * strictly uniform/immediate (zero SSA sources) can always be reloaded by
 * repeating the load without any temporary register room or register-source
 * dependency. Prefer evicting such loads (with dist > 0) ahead of values that
 * must spill to scratch, while still evicting source-free remats first.
 */
static uint8_t
is_source_free_repeat_load(struct spill_ctx *ctx, unsigned v, dist_t dist)
{
   if (!ctx->allow_repeat_load_evict || dist == 0 || dist == DIST_INFINITY ||
       ctx->remat[v] != NULL)
      return 0;

   const agx_instr *L = ctx->repeat[v];
   if (!L)
      return 0;

   const struct spill_block *sb = spill_block(ctx, ctx->block);
   if ((!sb->in_loop || dist >= AGX_SPILL_LOOP_EXIT_PENALTY) &&
       L->op != AGX_OPCODE_DEVICE_LOAD && L->op != AGX_OPCODE_COLLECT &&
       is_remat_alu_tree(ctx, v))
      return 1;

   if (sb->in_loop)
      return 0;

   if (L->op == AGX_OPCODE_DEVICE_LOAD) {
      int16_t off;
      if (!remat_load_offset(L, ctx->repeat_comp[v], &off))
         return 0;
      agx_foreach_ssa_src(L, s)
         return 0;
      return 1;
   }

   if (L->op == AGX_OPCODE_COLLECT) {
      unsigned load_src = ~0u;
      unsigned remat_src = ~0u;
      agx_foreach_ssa_src(L, s) {
         unsigned sv = L->src[s].value;
         if (ctx->remat[sv]) {
            if (remat_src != ~0u && remat_src != sv)
               return 0;
            remat_src = sv;
            continue;
         }
         if (load_src == sv)
            continue;
         if (load_src != ~0u)
            return 0;
         const agx_instr *J = ctx->repeat[sv];
         if (!J)
            return 0;
         if (J->op == AGX_OPCODE_DEVICE_LOAD) {
            int16_t joff;
            if (!J->memory_can_reorder || J->memory_is_packed ||
                ctx->shader->uniforms_written ||
                !remat_load_offset(J, ctx->repeat_comp[sv], &joff))
               return 0;
            agx_foreach_ssa_src(J, js)
               return 0;
            load_src = sv;
         } else {
            if (J->op == AGX_OPCODE_COLLECT || J->op == AGX_OPCODE_SPLIT)
               return 0;
            unsigned missing = ~0u;
            unsigned nssa = 0;
            agx_foreach_ssa_src(J, js) {
               missing = J->src[js].value;
               nssa++;
            }
            if (nssa != 1 || ctx->remat[missing])
               return 0;
            const agx_instr *K = ctx->repeat[missing];
            int16_t koff;
            if (!K || K->op != AGX_OPCODE_DEVICE_LOAD ||
                !K->memory_can_reorder || K->memory_is_packed ||
                ctx->shader->uniforms_written ||
                !remat_load_offset(K, ctx->repeat_comp[missing], &koff))
               return 0;
            agx_foreach_ssa_src(K, ks)
               return 0;
            load_src = sv;
         }
      }
      return load_src != ~0u ? 2 : 0;
   }

   return 0;
}

static uint8_t
candidate_eviction_tier(struct spill_ctx *ctx, unsigned node, dist_t dist,
                        bool use_entry_nu)
{
   if (ctx->remat[node] != NULL && dist > 0)
      return 3;

   const uint8_t repeat_load = is_source_free_repeat_load(ctx, node, dist);
   if (repeat_load == 1)
      return 2;
   if (repeat_load == 2 ||
       is_cheap_repeat_candidate(ctx, node, dist, use_entry_nu))
      return 1;

   return 0;
}

static int
cmp_dist(const void *left_, const void *right_, void *ctx_)
{
   const struct candidate *left = left_;
   const struct candidate *right = right_;

   /* We assume that rematerializing - even before every instruction - is
    * cheaper than spilling. As long as one of the nodes is rematerializable
    * (with distance > 0), we choose it over spilling. Within a class of nodes
    * (rematerializable or not), compare by next-use-distance, breaking ties
    * deterministically by descending SSA index so spilling decisions do not
    * depend on hash-table iteration order or qsort instability and prefer
    * keeping more recently defined inner values over older outer values.
    */
   if (left->tier != right->tier)
      return (left->tier > right->tier) - (left->tier < right->tier);
   else if (left->dist != right->dist)
      return (left->dist > right->dist) - (left->dist < right->dist);
   else
      return (right->node > left->node) - (right->node < left->node);
}

static agx_cursor agx_before_instr_logical(const agx_context *ctx,
                                           agx_block *block, agx_instr *I);

/*
 * Limit the register file W to maximum size m by evicting registers.
 */
static ATTRIBUTE_NOINLINE void
limit(struct spill_ctx *ctx, agx_instr *I, unsigned m)
{
   /* Nothing to do if we're already below the limit */
   if (ctx->nW <= m)
      return;

   /* Gather candidates for eviction. Note that next_uses gives IPs whereas
    * cmp_dist expects relative distances. This requires us to subtract ctx->ip
    * to ensure that cmp_dist works properly. Even though logically it shouldn't
    * affect the sorted order, practically this matters for correctness with
    * rematerialization. See the dist=0 test in cmp_dist.
    */
   struct candidate *candidates = alloca(ctx->nW * sizeof(struct candidate));
   unsigned j = 0;

   int i;
   BITSET_FOREACH_SET(i, ctx->W, ctx->n) {
      assert(j < ctx->nW);

      const dist_t raw_dist = ctx->next_uses[i] - ctx->ip;
      const uint8_t tier = candidate_eviction_tier(ctx, i, raw_dist, false);
      dist_t dist = raw_dist;

      /* Evicting a value that is already in S is a clean eviction (no stack
       * store and no new spill slot), whereas evicting a non-S value emits a
       * spill store now. Within tier 0 (ordinary spillable values), add a
       * modest distance bias to already-spilled live values so a nearby
       * unspilled value is kept over an already-spilled value whose next use
       * is only slightly closer. Cap below DIST_INFINITY so live values never
       * appear dead to the eviction loop below.
       */
      if (!ctx->remat_only && tier == 0 && BITSET_TEST(ctx->S, i) &&
          raw_dist > 0 && raw_dist < DIST_INFINITY) {
         dist = MIN2(dist_sum(raw_dist, AGX_SPILL_CLEAN_EVICT_BIAS),
                     DIST_INFINITY - 1);
      }

      candidates[j++] = (struct candidate){
         .node = i,
         .dist = dist,
         .tier = tier,
      };
   }

   /* Sort by next-use distance */
   util_qsort_r(candidates, j, sizeof(struct candidate), cmp_dist, ctx);

   /* Evict what doesn't fit */
   unsigned new_weight = 0;

   for (i = 0; i < j; ++i) {
      unsigned v = candidates[i].node;
      unsigned comps = node_size(ctx, v);

      if ((new_weight + comps) <= m) {
         new_weight += comps;
      } else if (candidates[i].dist == 0 ||
                 (keep_in_registers(ctx, v) &&
                  candidates[i].dist < DIST_INFINITY)) {
         new_weight += comps;
      } else {
         /* Insert a spill if we haven't spilled before and there is
          * another use
          */
         if (!BITSET_TEST(ctx->S, v) && candidates[i].dist < DIST_INFINITY) {
            if (!ctx->dry_run) {
               agx_builder b = agx_init_builder(
                  ctx->shader,
                  agx_before_instr_logical(ctx->shader, ctx->block, I));
               insert_spill(&b, ctx, v);
            }
            BITSET_SET(ctx->S, v);
         }

         remove_W(ctx, v);

         /* We keep going in case we can pack in a scalar */
      }
   }
}

/* Whether any still-pending repeatable edge reload transitively depends on
 * `cand` through its repeat DAG (within AGX_REPEAT_DAG_MAX nodes). Used to
 * schedule prerequisite non-repeatable/remat reloads before unrelated fills
 * consume edge room.
 */
static bool
pending_repeat_needs_node(const struct spill_ctx *ctx, unsigned cand,
                          const BITSET_WORD *edge_regs,
                          const unsigned *pending, const bool *done,
                          unsigned n_pending)
{
   for (unsigned m = 0; m < n_pending; ++m) {
      if (done[m])
         continue;
      unsigned root = pending[m];
      if (root == cand || ctx->remat[root] || !ctx->repeat[root])
         continue;

      unsigned stack[AGX_REPEAT_DAG_MAX];
      unsigned visited[AGX_REPEAT_DAG_MAX];
      unsigned sp = 0, nv = 0;
      stack[sp++] = root;
      visited[nv++] = root;

      while (sp > 0) {
         unsigned u = stack[--sp];
         const agx_instr *U = ctx->repeat[u];
         if (!U)
            continue;
         agx_foreach_ssa_src(U, src) {
            unsigned v = U->src[src].value;
            if (v == cand)
               return true;
            if (v >= ctx->n || BITSET_TEST(edge_regs, v) || ctx->remat[v] ||
                !ctx->repeat[v])
               continue;
            bool seen = false;
            for (unsigned j = 0; j < nv; ++j) {
               if (visited[j] == v) {
                  seen = true;
                  break;
               }
            }
            if (!seen && nv < ARRAY_SIZE(visited)) {
               visited[nv++] = v;
               stack[sp++] = v;
            }
         }
      }
   }

   return false;
}

/*
 * Insert coupling code on block boundaries. This must ensure:
 *
 *    - anything live-in we expect to have spilled is spilled
 *    - anything live-in we expect to have filled is filled
 *    - phi sources are spilled if the destination is spilled
 *    - phi sources are filled if the destination is not spilled
 *
 * The latter two requirements ensure correct pressure calculations for phis.
 */
static ATTRIBUTE_NOINLINE void
insert_coupling_code(struct spill_ctx *ctx, agx_block *pred, agx_block *succ)
{
   struct spill_block *sp = spill_block(ctx, pred);
   struct spill_block *ss = spill_block(ctx, succ);

   BITSET_WORD *pred_W = ctx->pred_W;
   BITSET_WORD *pred_S = ctx->pred_S;
   BITSET_WORD *phi_any_dests = ctx->phi_any_dests;
   BITSET_WORD *phi_raw_dests = ctx->phi_raw_dests;
   BITSET_WORD *edge_regs = ctx->W;
   BITSET_WORD *succ_S_entry = ctx->S;
   BITSET_WORD *phi_mem_srcs = ctx->phi_mem_srcs;
   BITSET_WORD *edge_live_gpr = ctx->edge_live_gpr;

   for (unsigned i = 0; i < sp->nW_exit; ++i)
      BITSET_SET(pred_W, sp->W_exit[i]);

   for (unsigned i = 0; i < sp->nS_exit; ++i)
      BITSET_SET(pred_S, sp->S_exit[i]);

   for (unsigned i = 0; i < ss->nS_entry; ++i)
      BITSET_SET(succ_S_entry, ss->S_entry[i]);

   agx_foreach_phi_in_block(succ, phi) {
      unsigned chased = chase_mem_index(phi->dest[0], ctx->spill_base);
      if (chased < ctx->n)
         BITSET_SET(phi_any_dests, chased);
      if (phi->dest[0].value < ctx->n)
         BITSET_SET(phi_raw_dests, phi->dest[0].value);
   }

   unsigned s = agx_predecessor_index(succ, pred);

   /* Values live in GPRs across the edge reload sequence (entry values in W,
    * GPR phi sources, and direct-GPR spilled-phi sources). Track edge_regs as
    * the subset already resident in GPRs right now (starting with those in
    * pred_W), so repeatable reloads can read them without extending live ranges
    * and use not-yet-emitted sibling reload registers as temporary DAG room.
    */
   unsigned edge_live_size = 0;
   for (unsigned j = 0; j < ss->nW_entry; ++j) {
      unsigned v = ss->W_entry[j];
      if (!BITSET_TEST(phi_raw_dests, v)) {
         BITSET_SET(edge_live_gpr, v);
         edge_live_size += node_size(ctx, v);
         if (BITSET_TEST(pred_W, v))
            BITSET_SET(edge_regs, v);
      }
   }

   bool gpr_phi_reads_preloaded = false;
   agx_foreach_phi_in_block(succ, phi) {
      if (phi->dest[0].memory || phi->src[s].type != AGX_INDEX_NORMAL)
         continue;
      unsigned v = phi->src[s].value;
      if (BITSET_TEST(ctx->preloaded, v))
         gpr_phi_reads_preloaded = true;
      if (!BITSET_TEST(edge_live_gpr, v)) {
         BITSET_SET(edge_live_gpr, v);
         edge_live_size += node_size(ctx, v);
      }
      if (BITSET_TEST(pred_W, v))
         BITSET_SET(edge_regs, v);
   }

   agx_foreach_phi_in_block(succ, I) {
      if (!I->dest[0].memory)
         continue;

      agx_builder b =
         agx_init_builder(ctx->shader, agx_before_function(ctx->shader));

      /* An immediate or uniform phi source needs no memory variable of its
       * own: parallel copy lowering writes it to the phi's slot on the edge,
       * through the scratch register a memory-memory copy uses
       * (agx_lower_parallel_copy.c do_copy()). A variable made at the start
       * of the program would instead stay live, in a slot of its own, until
       * the phi, and the edge would copy it from memory to memory. That is
       * a fill per traversal of the edge where a uniform read suffices.
       *
       * A uniform the program writes must still be read at the start.
       */
      if (I->src[s].type == AGX_INDEX_IMMEDIATE ||
          (I->src[s].type == AGX_INDEX_UNIFORM &&
           !ctx->shader->uniforms_written)) {
         record_spill(ctx);
         continue;
      }

      /* Copy other uniform phi sources to memory variables at the start of
       * the program, where pressure is zero and hence the copy is legal.
       */
      if (I->src[s].type != AGX_INDEX_NORMAL) {
         assert(I->src[s].type == AGX_INDEX_UNIFORM);

         agx_index mem = agx_temp_like(ctx->shader, I->dest[0]);
         assert(mem.memory);

         agx_index gpr = agx_temp_like(ctx->shader, I->dest[0]);
         gpr.memory = false;

         if (I->src[s].type == AGX_INDEX_IMMEDIATE)
            agx_mov_imm_to(&b, gpr, I->src[s].value);
         else
            agx_mov_to(&b, gpr, I->src[s]);

         agx_mov_to(&b, mem, gpr);
         record_spill(ctx);
         I->src[s] = mem;
         continue;
      }

      unsigned src_node = I->src[s].value;
      const agx_instr *remat = ctx->remat[src_node];

      /* Rematerializable small immediates and non-written uniform moves can be
       * written directly into the phi's spill slot on the edge by parallel copy
       * lowering, avoiding a function-entry spill store and live stack slot. */
      if (remat && agx_channels(I->dest[0]) == 1) {
         if (remat->op == AGX_OPCODE_MOV_IMM &&
             (remat->imm < 256 ||
              (I->dest[0].size == AGX_SIZE_16 && remat->imm <= UINT16_MAX) ||
              (I->dest[0].size == AGX_SIZE_32 && remat->imm <= UINT32_MAX))) {
            record_spill(ctx);
            if (remat->imm < 256) {
               I->src[s] = agx_immediate(remat->imm);
            } else {
               I->src[s] = (agx_index){
                  .value = remat->imm,
                  .size = I->dest[0].size,
                  .type = AGX_INDEX_IMMEDIATE,
               };
            }
            continue;
         }
         if (remat->op == AGX_OPCODE_MOV &&
             remat->src[0].type == AGX_INDEX_UNIFORM &&
             !ctx->shader->uniforms_written &&
             remat->src[0].size == I->dest[0].size &&
             agx_channels(remat->src[0]) == 1) {
            record_spill(ctx);
            I->src[s] = remat->src[0];
            continue;
         }
      }

      bool spilled = BITSET_TEST(pred_S, src_node);

      /* If the source is already resident in a GPR at the end of pred (and not
       * a preload that could occupy the reserved parallel-copy scratch prefix),
       * parallel copy lowering can store it directly into the phi's spill slot
       * (1 store, 0 fills, 0 extra stack slot). Prefer this whenever:
       *  - it has not been spilled yet (avoiding a separate m[src_node] spill
       *    slot that would also incur a fill + store when coalescing fails), or
       *  - it is already spilled, but m[src_node] cannot coalesce with m[phi]
       *    anyway because it is live-in to succ or already feeds another
       *    spilled phi on this edge.
       * When m[src_node] is already spilled and free to coalesce with m[phi],
       * keep the memory source so RA can eliminate the edge store altogether.
       */
      const bool live_mem_in_succ =
         BITSET_TEST(succ_S_entry, src_node) &&
         !BITSET_TEST(phi_any_dests, src_node);
      const bool already_edge_live = BITSET_TEST(edge_live_gpr, src_node);
      const unsigned extra_gpr = already_edge_live ? 0 : node_size(ctx, src_node);
      if (!ctx->remat_only && !remat && !gpr_phi_reads_preloaded &&
          BITSET_TEST(pred_W, src_node) &&
          !BITSET_TEST(ctx->preloaded, src_node) && !I->src[s].abs &&
          !I->src[s].neg &&
          edge_live_size + extra_gpr <= ctx->k &&
          (!spilled || live_mem_in_succ ||
           BITSET_TEST(phi_mem_srcs, src_node))) {
         if (!already_edge_live) {
            BITSET_SET(edge_live_gpr, src_node);
            edge_live_size += extra_gpr;
         }
         BITSET_SET(edge_regs, src_node);
         record_spill(ctx);
         continue;
      }

      if (!spilled && !remat) {
         /* Spill the phi source once at the end of pred and record it in
          * pred_S / sp->S_exit so shared phis, ss->S_entry, and sibling
          * successors reuse the same spill store. */
         agx_builder sb =
            agx_init_builder(ctx->shader, agx_after_block_logical(pred));

         insert_spill(&sb, ctx, src_node);
         BITSET_SET(pred_S, src_node);
         sp->S_exit = reralloc(ctx->memctx, sp->S_exit, unsigned,
                               sp->nS_exit + 1);
         sp->S_exit[sp->nS_exit++] = src_node;
      }

      if (remat && !BITSET_TEST(ctx->remat_spilled, src_node)) {
         agx_index idx = reconstruct_index(ctx, src_node);
         agx_index tmp = agx_temp_like(ctx->shader, idx);

         remat_to(&b, tmp, ctx, src_node);
         agx_mov_to(&b, agx_index_as_mem(idx, ctx->spill_base), tmp);
         record_spill(ctx);
         BITSET_SET(ctx->remat_spilled, src_node);
      }

      BITSET_SET(phi_mem_srcs, src_node);

      /* Use the spilled version */
      I->src[s] = agx_index_as_mem(I->src[s], ctx->spill_base);
   }

   /* Remember the first PHI in succ before inserting any edge spills/reloads:
    * on a single-predecessor edge, agx_along_edge(pred, succ) inserts at the
    * start of succ (before its PHIs), which would otherwise stop
    * agx_foreach_phi_in_block() before reaching succ's PHIs. */
   agx_instr *first_phi = NULL;
   agx_foreach_phi_in_block(succ, phi) {
      first_phi = phi;
      break;
   }

   /* Use a single forward-advancing edge builder so edge spills always precede
    * edge reloads (freeing spilled-only pred_W values on succ-entry edges
    * before reloads run) and reloads stay in emission order. Initialize lazily
    * so no-op edges never touch agx_edge_to_block().
    */
   agx_block *edge_block = NULL;
   bool eb_init = false;
   agx_builder eb;

   /* Anything assumed to be spilled at the start of succ must be spilled along
    * all edges.
    */
   for (unsigned i = 0; i < ss->nS_entry; ++i) {
      unsigned v = ss->S_entry[i];

      /* We handle spilling phi destinations separately */
      if (BITSET_TEST(pred_S, v) || BITSET_TEST(phi_any_dests, v) ||
          ctx->remat[v])
         continue;

      if (!eb_init) {
         edge_block = agx_edge_to_block(pred, succ);
         eb = agx_init_builder(ctx->shader, agx_along_edge(pred, succ));
         eb_init = true;
      }
      insert_spill(&eb, ctx, v);
   }

   /* Variables in W at the start of succ and GPR phi sources must be defined
    * along the edge. Collect all pending reloads first so each repeatable
    * reload sees the exact live register demand before unemitted sibling
    * reloads occupy registers, and schedule prerequisite non-repeatable/remat
    * reloads ahead of unrelated fills.
    */
   {
      unsigned pending[AGX_NUM_REGS];
      unsigned n_pending = 0;
      unsigned cur_live_size = edge_live_size;

      for (unsigned i = 0; i < ss->nW_entry; ++i) {
         unsigned node = ss->W_entry[i];

         /* Variables live at the end of the predecessor and phis are defined
          * along the edge. */
         if (BITSET_TEST(pred_W, node) || BITSET_TEST(phi_raw_dests, node))
            continue;

         if (!eb_init) {
            edge_block = agx_edge_to_block(pred, succ);
            eb = agx_init_builder(ctx->shader, agx_along_edge(pred, succ));
            eb_init = true;
         }

         if (n_pending < ARRAY_SIZE(pending)) {
            pending[n_pending++] = node;
            cur_live_size -= node_size(ctx, node);
         } else {
            struct repeat_plan plan = {0};
            insert_reload_at(&eb, ctx, node, false, &plan);
            BITSET_SET(edge_regs, node);
         }
      }

      if (first_phi) {
         agx_foreach_instr_in_block_from(succ, I, &first_phi->link) {
            if (I->op == AGX_OPCODE_ELSE_ICMP || I->op == AGX_OPCODE_ELSE_FCMP)
               continue;
            if (I->op != AGX_OPCODE_PHI)
               break;
            if (I->dest[0].memory)
               continue;

            /* Treat immediate/uniform phi sources as registers for pressure
             * accounting and phi lowering purposes. Parallel copy lowering can
             * handle a copy from a immediate/uniform to a register, but not
             * from an immediate/uniform directly to memory.
             */
            if (I->src[s].type != AGX_INDEX_NORMAL) {
               assert(I->src[s].type == AGX_INDEX_IMMEDIATE ||
                      I->src[s].type == AGX_INDEX_UNIFORM);

               continue;
            }

            /* Leave as-is for the GPR version */
            assert(!I->src[s].memory);

            unsigned node = I->src[s].value;
            if (BITSET_TEST(pred_W, node) || BITSET_TEST(edge_regs, node))
               continue;

            bool dup = false;
            for (unsigned k = 0; k < n_pending; ++k) {
               if (pending[k] == node) {
                  dup = true;
                  break;
               }
            }
            if (dup)
               continue;

            if (!eb_init) {
               edge_block = agx_edge_to_block(pred, succ);
               eb = agx_init_builder(ctx->shader, agx_along_edge(pred, succ));
               eb_init = true;
            }

            if (n_pending < ARRAY_SIZE(pending)) {
               pending[n_pending++] = node;
               cur_live_size -= node_size(ctx, node);
            } else {
               struct repeat_plan plan = {0};
               insert_reload_at(&eb, ctx, node, false, &plan);
               BITSET_SET(edge_regs, node);
            }
         }
      }

      /* When inserting at pred's logical end, any SSA sources consumed by
       * control-flow terminators after the logical end remain live across the
       * edge reloads and must be counted against available temporary room.
       */
      unsigned cf_extra_size = 0;
      if (n_pending > 0 && edge_block == pred) {
         unsigned cf_seen[AGX_MAX_NORMAL_SOURCES * 2];
         unsigned n_cf_seen = 0;
         agx_foreach_instr_in_block_rev(pred, I) {
            if (!instr_after_logical_end(I))
               break;
            agx_foreach_ssa_src(I, s_cf) {
               unsigned v = I->src[s_cf].value;
               if (v >= ctx->n || BITSET_TEST(edge_live_gpr, v))
                  continue;
               bool dup = false;
               for (unsigned c = 0; c < n_cf_seen; ++c) {
                  if (cf_seen[c] == v) {
                     dup = true;
                     break;
                  }
               }
               if (!dup) {
                  if (n_cf_seen < ARRAY_SIZE(cf_seen))
                     cf_seen[n_cf_seen++] = v;
                  cf_extra_size += node_size(ctx, v);
               }
            }
         }
         cur_live_size += cf_extra_size;
      }

      const bool reload_in_loop =
         n_pending > 0 ? spill_block(ctx, edge_block)->in_loop : false;

      bool done[AGX_NUM_REGS] = {false};
      unsigned n_emitted = 0;
      while (n_emitted < n_pending) {
         /* 1. Schedule any ready repeatable reload using the exact temporary
          * room left by unemitted sibling reloads, preferring plans that do
          * not duplicate another unemitted sibling reload. */
         bool progress = false;
         for (unsigned pass = 0; pass < 2 && !progress; ++pass) {
            for (unsigned k = 0; k < n_pending; ++k) {
               if (done[k])
                  continue;
               unsigned node = pending[k];
               if (ctx->remat[node] || !ctx->repeat[node])
                  continue;
               const unsigned rsz = node_size(ctx, node);
               const unsigned cur_room =
                  cur_live_size + rsz < ctx->k ? ctx->k - (cur_live_size + rsz)
                                               : 0;
               struct repeat_plan plan;
               if (!can_reload_by_repeat(ctx, node, edge_regs, cur_room,
                                         reload_in_loop, &plan))
                  continue;
               if (pass == 0) {
                  bool dups_sibling = false;
                  for (unsigned t = 0;
                       t + 1 < plan.tree_len && !dups_sibling; ++t) {
                     for (unsigned j = 0; j < n_pending; ++j) {
                        if (!done[j] && j != k && pending[j] == plan.tree[t]) {
                           dups_sibling = true;
                           break;
                        }
                     }
                  }
                  if (dups_sibling)
                     continue;
               }
               insert_reload_at(&eb, ctx, node, true, &plan);
               BITSET_SET(edge_regs, node);
               cur_live_size += rsz;
               done[k] = true;
               n_emitted++;
               progress = true;
               break;
            }
         }
         if (progress)
            continue;

         /* 2. Emit one non-repeatable / remat / fallback reload so dependent
          * repeatable reloads can fire while edge room is still large. Prefer
          * reloads that transitively feed a remaining repeatable reload
          * (smallest first), then remaining non-repeatable/remat reloads, then
          * fallback repeatable reloads. */
         unsigned pick = n_pending;
         unsigned best_prio = 4;
         unsigned best_sz = UINT32_MAX;
         for (unsigned k = 0; k < n_pending; ++k) {
            if (done[k])
               continue;
            unsigned node = pending[k];
            const bool is_non_rep = ctx->remat[node] || !ctx->repeat[node];
            const bool feeds = pending_repeat_needs_node(
               ctx, node, edge_regs, pending, done, n_pending);
            unsigned prio = feeds ? (is_non_rep ? 0u : 1u)
                                  : (is_non_rep ? 2u : 3u);
            unsigned sz = node_size(ctx, node);
            if (prio < best_prio || (prio == best_prio && sz < best_sz)) {
               best_prio = prio;
               best_sz = sz;
               pick = k;
            }
         }
         assert(pick < n_pending);
         struct repeat_plan plan = {0};
         insert_reload_at(&eb, ctx, pending[pick], false, &plan);
         BITSET_SET(edge_regs, pending[pick]);
         cur_live_size += node_size(ctx, pending[pick]);
         done[pick] = true;
         n_emitted++;
      }

      assert(cur_live_size == edge_live_size + cf_extra_size);
   }

   /* Restore scratch bitsets sparsely for the next edge. */
   for (unsigned i = 0; i < sp->nW_exit; ++i)
      BITSET_CLEAR(pred_W, sp->W_exit[i]);

   for (unsigned i = 0; i < sp->nS_exit; ++i)
      BITSET_CLEAR(pred_S, sp->S_exit[i]);

   for (unsigned j = 0; j < ss->nW_entry; ++j)
      BITSET_CLEAR(edge_regs, ss->W_entry[j]);

   for (unsigned i = 0; i < ss->nW_entry; ++i)
      BITSET_CLEAR(edge_live_gpr, ss->W_entry[i]);

   for (unsigned i = 0; i < ss->nS_entry; ++i)
      BITSET_CLEAR(succ_S_entry, ss->S_entry[i]);

   if (first_phi) {
      agx_foreach_instr_in_block_from(succ, phi, &first_phi->link) {
         if (phi->op == AGX_OPCODE_ELSE_ICMP ||
             phi->op == AGX_OPCODE_ELSE_FCMP)
            continue;
         if (phi->op != AGX_OPCODE_PHI)
            break;
         unsigned chased = chase_mem_index(phi->dest[0], ctx->spill_base);
         if (chased < ctx->n)
            BITSET_CLEAR(phi_any_dests, chased);
         if (phi->dest[0].value < ctx->n)
            BITSET_CLEAR(phi_raw_dests, phi->dest[0].value);
         if (phi->src[s].type == AGX_INDEX_NORMAL) {
            if (!phi->src[s].memory) {
               if (phi->src[s].value < ctx->n)
                  BITSET_CLEAR(edge_regs, phi->src[s].value);
               BITSET_CLEAR(edge_live_gpr, phi->src[s].value);
            } else if (phi->dest[0].memory) {
               unsigned m = chase_mem_index(phi->src[s], ctx->spill_base);
               if (m < ctx->n)
                  BITSET_CLEAR(phi_mem_srcs, m);
            }
         }
      }
   }
}

/*
 * Produce an array of next-use IPs relative to the start of the block. This is
 * an array of dist_t scalars, representing the next-use IP of each SSA dest
 * (right-to-left) and SSA source (left-to-right) of each instruction in the
 * block (bottom-to-top). Its size equals the # of SSA sources in the block.
 */
static ATTRIBUTE_NOINLINE void
calculate_local_next_use(struct spill_ctx *ctx, struct util_dynarray *out)
{
   struct spill_block *sb = spill_block(ctx, ctx->block);
   unsigned ip = sb->cycles;
   dist_t *nu = ctx->local_nu;

   *out = UTIL_DYNARRAY_INIT;

   foreach_next_use(&sb->next_use_out, i, dist) {
      assert(i < ctx->n);
      nu[i] = dist_sum(ip, dist);
   }

   agx_foreach_instr_in_block_rev(ctx->block, I) {
      ip -= instr_cycles(I);

      if (I->op != AGX_OPCODE_PHI) {
         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;
            assert(v < ctx->n);

            util_dynarray_append(out, nu[v]);
            nu[v] = ip;
         }

         agx_foreach_ssa_dest_rev(I, d) {
            unsigned v = I->dest[d].value;
            assert(v < ctx->n);

            util_dynarray_append(out, nu[v]);
         }
      }
   }

   assert(ip == 0 && "cycle counting is consistent");

   /* Restore touched entries to DIST_INFINITY for the next block. */
   foreach_next_use(&sb->next_use_out, i, _) {
      nu[i] = DIST_INFINITY;
   }
   agx_foreach_instr_in_block(ctx->block, I) {
      if (I->op != AGX_OPCODE_PHI) {
         agx_foreach_ssa_src(I, s) {
            nu[I->src[s].value] = DIST_INFINITY;
         }
      }
   }
}

static bool
agx_spill_hoist_st_tile(const agx_context *ctx, const agx_instr *I)
{
   /* Ordered single-sample MRT fragments require all terminal ST_TILE
    * instructions to remain contiguous right before STOP, with no intervening
    * spills, reloads, or rematerialized ALU. */
   return ctx->agx3_mrt_tile_ops_ordered && I->op == AGX_OPCODE_ST_TILE &&
          ctx->key->fs.nr_samples <= 1 && !ctx->key->g17p_emrt;
}

static agx_cursor
agx_before_instr_logical(const agx_context *ctx, agx_block *block, agx_instr *I)
{
   if (I->op == AGX_OPCODE_EXPORT || agx_spill_hoist_st_tile(ctx, I)) {
      enum agx_opcode op = I->op;
      agx_instr *first = agx_first_instr(block);

      while (I != first && I->op == op) {
         I = agx_prev_op(I);
      }

      if (I == first && first->op == op) {
         return agx_before_block(block);
      } else {
         return agx_after_instr(I);
      }
   } else {
      return agx_before_instr(I);
   }
}

/*
 * Insert spills/fills for a single basic block, following Belady's algorithm.
 * Corresponds to minAlgorithm from the paper.
 */
static ATTRIBUTE_NOINLINE void
min_algorithm(struct spill_ctx *ctx)
{
   struct spill_block *sblock = spill_block(ctx, ctx->block);
   struct util_dynarray local_next_ip;
   calculate_local_next_use(ctx, &local_next_ip);

   /* next_uses gives the distance from the start of the block, so prepopulate
    * with next_use_in.
    */
   foreach_next_use(&sblock->next_use_in, key, dist) {
      assert(key < ctx->n);
      ctx->next_uses[key] = dist;
   }

   dist_t *next_ips = util_dynarray_element(&local_next_ip, dist_t, 0);
   unsigned next_use_cursor =
      util_dynarray_num_elements(&local_next_ip, dist_t);

   /* Iterate each instruction in forward order */
   agx_foreach_instr_in_block(ctx->block, I) {
      assert((ctx->nW <= ctx->k ||
              (ctx->remat_only && ctx->nW <= AGX_NUM_REGS)) &&
             "invariant");

      /* Debug to check against our RA demand calculations */
      if (0) {
         printf("%u: ", ctx->nW);
         agx_print_instr(I, stdout);
      }

      /* Phis are special since they happen along the edge. When we initialized
       * W and S, we implicitly chose which phis are spilled. So, here we just
       * need to rewrite the phis to write into memory.
       *
       * Phi sources are handled later.
       */
      if (I->op == AGX_OPCODE_PHI) {
         if (!BITSET_TEST(ctx->W, I->dest[0].value) && !ctx->dry_run) {
            I->dest[0] = agx_index_as_mem(I->dest[0], ctx->spill_base);
         }

         ctx->ip += instr_cycles(I);
         continue;
      }

      /* Any source that is not in W needs to be reloaded. Gather the set R of
       * such values.
       */
      unsigned R[AGX_MAX_NORMAL_SOURCES];
      unsigned nR = 0;

      agx_foreach_ssa_src(I, s) {
         unsigned node = I->src[s].value;
         if (BITSET_TEST(ctx->W, node))
            continue;

         /* Mark this variable as needing a reload. */
         assert(node < ctx->n);
         assert(BITSET_TEST(ctx->S, node) && "must have been spilled");
         assert(nR < ARRAY_SIZE(R) && "maximum source count");
         R[nR++] = node;

         /* The inserted reload will add the value to the register file. */
         insert_W(ctx, node);
      }

      /* Limit W to make space for the sources we just added */
      limit(ctx, I, ctx->k);

      agx_foreach_ssa_dest(I, d) {
         assert(next_use_cursor >= 1);
         unsigned next_ip = next_ips[--next_use_cursor];

         if (next_ip == DIST_INFINITY)
            remove_W_if_present(ctx, I->dest[d].value);
         else
            ctx->next_uses[I->dest[d].value] = next_ip;
      }

      /* Count how many registers we need for destinations. Because of
       * SSA form, destinations are unique.
       */
      unsigned dest_size = 0;
      agx_foreach_ssa_dest(I, d) {
         dest_size += node_size(ctx, I->dest[d].value);
      }

      /* RA can coalesce a killed split with its source. Keep the operand
       * resident for reload planning without reserving its registers twice.
       */
      if (agx_trial_coalesces_split(ctx->shader, I))
         dest_size -= MIN2(dest_size, node_size(ctx, I->src[0].value));

      /* Limit W to make space for the destinations. */
      limit(ctx, I, ctx->k > dest_size ? ctx->k - dest_size : 0);

      /* W now holds what is in registers at I. Repeated reloads that read
       * another repeated reload of I are emitted in topological order so each
       * operand is defined before its consumer without falling back to scratch.
       * The room left for I's destinations is free until I, so an operand
       * computed again for a repeat may use it. Reloads for an export are
       * hoisted above every export of the group, whose sources are all live
       * there, so they do not get that room, and there is none while W
       * exceeds k, which a remat-only pass allows.
       */
      bool by_repeat[AGX_MAX_NORMAL_SOURCES] = {false};
      struct repeat_plan plan[AGX_MAX_NORMAL_SOURCES];
      uint8_t emit_order[AGX_MAX_NORMAL_SOURCES];
      unsigned n_emit_order = 0;
      if (!ctx->dry_run && nR > 0) {
         const bool hoist_group =
            I->op == AGX_OPCODE_EXPORT ||
            agx_spill_hoist_st_tile(ctx->shader, I);
         if (hoist_group || ctx->remat_only) {
            const unsigned room =
               hoist_group || ctx->nW >= ctx->k ? 0 : ctx->k - ctx->nW;
            for (unsigned i = 0; i < nR; ++i) {
               by_repeat[i] =
                  can_reload_by_repeat(ctx, R[i], ctx->W, room,
                                       sblock->in_loop, &plan[i]);
            }

            bool scheduled[AGX_MAX_NORMAL_SOURCES] = {false};
            for (unsigned i = 0; i < nR; ++i) {
               if (!by_repeat[i]) {
                  scheduled[i] = true;
                  emit_order[n_emit_order++] = i;
               }
            }
            for (unsigned step = 0; step < nR; ++step) {
               bool progress = false;
               for (unsigned i = 0; i < nR; ++i) {
                  if (!by_repeat[i] || scheduled[i])
                     continue;
                  bool blocked = false;
                  for (unsigned j = 0; j < nR; ++j) {
                     if (j != i && by_repeat[j] && !scheduled[j] &&
                         repeat_reads(ctx, R[i], &plan[i], R[j])) {
                        blocked = true;
                        break;
                     }
                  }
                  if (!blocked) {
                     scheduled[i] = true;
                     emit_order[n_emit_order++] = i;
                     progress = true;
                  }
               }
               if (!progress)
                  break;
            }
            for (unsigned i = 0; i < nR; ++i) {
               if (!scheduled[i]) {
                  by_repeat[i] = false;
                  emit_order[n_emit_order++] = i;
               }
            }
         } else {
            /* Remove unemitted reloads from W while scheduling so each reload
             * sees the exact live set before it and can use registers belonging
             * to not-yet-emitted sibling reloads as temporary DAG room. */
            for (unsigned i = 0; i < nR; ++i)
               remove_W(ctx, R[i]);

            bool scheduled[AGX_MAX_NORMAL_SOURCES] = {false};
            while (n_emit_order < nR) {
               /* 1. Schedule any repeatable reload that fits in current room,
                * preferring plans that do not duplicate another still-pending
                * sibling reload R[j]. */
               bool progress = false;
               for (unsigned pass = 0; pass < 2 && !progress; ++pass) {
                  for (unsigned i = 0; i < nR; ++i) {
                     if (scheduled[i] || ctx->remat[R[i]] || !ctx->repeat[R[i]])
                        continue;
                     const unsigned rsz = node_size(ctx, R[i]);
                     const unsigned room =
                        ctx->nW + rsz < ctx->k ? ctx->k - (ctx->nW + rsz) : 0;
                     struct repeat_plan cand;
                     if (!can_reload_by_repeat(ctx, R[i], ctx->W, room,
                                               sblock->in_loop, &cand))
                        continue;
                     if (pass == 0) {
                        bool dups_sibling = false;
                        for (unsigned t = 0;
                             t + 1 < cand.tree_len && !dups_sibling; ++t) {
                           for (unsigned j = 0; j < nR; ++j) {
                              if (!scheduled[j] && j != i &&
                                  cand.tree[t] == R[j]) {
                                 dups_sibling = true;
                                 break;
                              }
                           }
                        }
                        if (dups_sibling)
                           continue;
                     }
                     plan[i] = cand;
                     by_repeat[i] = true;
                     scheduled[i] = true;
                     insert_W(ctx, R[i]);
                     emit_order[n_emit_order++] = i;
                     progress = true;
                     break;
                  }
               }
               if (progress)
                  continue;

               /* 2. If a repeatable reload fails only for temporary room,
                * evict farthest-next-use rematerializable values first, then
                * far-next-use values already in S (zero spill-store cost),
                * then unused source-free repeatable values (whose temporary
                * spill store DCE removes once reloaded by repeat), not needed
                * by I or the candidate DAG. */
               for (unsigned i = 0; i < nR; ++i) {
                  if (scheduled[i] || ctx->remat[R[i]] || !ctx->repeat[R[i]])
                     continue;
                  const unsigned rsz = node_size(ctx, R[i]);
                  const unsigned room =
                     ctx->nW + rsz < ctx->k ? ctx->k - (ctx->nW + rsz) : 0;
                  const unsigned max_try = room + 8;
                  struct repeat_plan try_plan;
                  if (!can_reload_by_repeat(ctx, R[i], ctx->W, max_try,
                                            sblock->in_loop, &try_plan))
                     continue;
                  bool dups_sibling = false;
                  for (unsigned t = 0;
                       t + 1 < try_plan.tree_len && !dups_sibling; ++t) {
                     for (unsigned j = 0; j < nR; ++j) {
                        if (!scheduled[j] && j != i &&
                            try_plan.tree[t] == R[j]) {
                           dups_sibling = true;
                           break;
                        }
                     }
                  }
                  if (dups_sibling)
                     continue;
                  unsigned needed = max_try;
                  for (unsigned tr = room + 1; tr <= max_try; ++tr) {
                     if (can_reload_by_repeat(ctx, R[i], ctx->W, tr,
                                              sblock->in_loop, &try_plan)) {
                        needed = tr;
                        break;
                     }
                  }
                  unsigned evict_cand[16];
                  uint8_t evict_prio[16];
                  dist_t evict_dist[16];
                  unsigned n_cand = 0;
                  int w;
                  BITSET_FOREACH_SET(w, ctx->W, ctx->n) {
                     const bool is_rem = ctx->remat[w] != NULL;
                     const dist_t wd =
                        ctx->next_uses[w] >= ctx->ip ? ctx->next_uses[w] - ctx->ip
                                                     : 0;
                     uint8_t prio = 0;
                     if (is_rem) {
                        prio = 3;
                     } else if (!ctx->remat_only && !keep_in_registers(ctx, w)) {
                        if (BITSET_TEST(ctx->S, w) && wd >= 16)
                           prio = 2;
                        else if (!BITSET_TEST(ctx->S, w) &&
                                 is_source_free_repeat_load(ctx, w, wd) == 1)
                           prio = 1;
                     }
                     if (!prio)
                        continue;
                     bool used_by_I = false;
                     agx_foreach_ssa_src(I, s_i) {
                        if (I->src[s_i].value == (unsigned)w) {
                           used_by_I = true;
                           break;
                        }
                     }
                     if (used_by_I || repeat_reads(ctx, R[i], &try_plan, w))
                        continue;
                     dist_t d = ctx->next_uses[w];
                     unsigned pos = n_cand;
                     if (pos == ARRAY_SIZE(evict_cand)) {
                        if (prio < evict_prio[pos - 1] ||
                            (prio == evict_prio[pos - 1] &&
                             d <= evict_dist[pos - 1]))
                           continue;
                        pos--;
                     } else {
                        n_cand++;
                     }
                     while (pos > 0 &&
                            (prio > evict_prio[pos - 1] ||
                             (prio == evict_prio[pos - 1] &&
                              d > evict_dist[pos - 1]))) {
                        evict_cand[pos] = evict_cand[pos - 1];
                        evict_prio[pos] = evict_prio[pos - 1];
                        evict_dist[pos] = evict_dist[pos - 1];
                        pos--;
                     }
                     evict_cand[pos] = w;
                     evict_prio[pos] = prio;
                     evict_dist[pos] = d;
                  }
                  unsigned freed = 0, take = 0;
                  while (take < n_cand && room + freed < needed)
                     freed += node_size(ctx, evict_cand[take++]);
                  if (room + freed >= needed) {
                     for (unsigned e = 0; e < take; ++e) {
                        unsigned ew = evict_cand[e];
                        if (evict_prio[e] == 3) {
                           BITSET_SET(ctx->S, ew);
                        } else if (evict_prio[e] == 1 &&
                                   !BITSET_TEST(ctx->S, ew)) {
                           agx_builder sb = agx_init_builder(
                              ctx->shader,
                              agx_before_instr_logical(ctx->shader, ctx->block,
                                                       I));
                           insert_spill(&sb, ctx, ew);
                           BITSET_SET(ctx->S, ew);
                        }
                        assert(BITSET_TEST(ctx->S, ew));
                        remove_W(ctx, ew);
                     }
                     const unsigned new_room =
                        ctx->nW + rsz < ctx->k ? ctx->k - (ctx->nW + rsz) : 0;
                     if (can_reload_by_repeat(ctx, R[i], ctx->W, new_room,
                                              sblock->in_loop, &plan[i])) {
                        by_repeat[i] = true;
                        scheduled[i] = true;
                        insert_W(ctx, R[i]);
                        emit_order[n_emit_order++] = i;
                        progress = true;
                        break;
                     }
                  }
               }
               if (progress)
                  continue;

               /* 3. Emit one non-repeatable / remat / fallback reload so any
                * dependent repeatable reload can reuse it on the next pass. */
               unsigned pick = nR;
               for (unsigned i = 0; i < nR; ++i) {
                  if (!scheduled[i] &&
                      (ctx->remat[R[i]] || !ctx->repeat[R[i]])) {
                     pick = i;
                     break;
                  }
               }
               if (pick == nR) {
                  for (unsigned i = 0; i < nR; ++i) {
                     if (!scheduled[i]) {
                        pick = i;
                        break;
                     }
                  }
               }
               by_repeat[pick] = false;
               scheduled[pick] = true;
               insert_W(ctx, R[pick]);
               emit_order[n_emit_order++] = pick;
            }
         }
      }

      /* Destinations are now in the register file */
      agx_foreach_ssa_dest(I, d) {
         insert_W(ctx, I->dest[d].value);
      }

      /* The M5 query entry's result may be unread; it then dies immediately
       * and must not occupy W or be spilled.
       */
      if (I->op == AGX_OPCODE_ENTER_QUERY_M5 && I->nr_dests == 1 &&
          ctx->next_uses[I->dest[0].value] == DIST_INFINITY)
         remove_W_if_present(ctx, I->dest[0].value);

      /* Update next-use distances for this instruction. Unlike the paper, we
       * prune dead values from W as we go. This doesn't affect correctness, but
       * it speeds up limit() on average.
       *
       * This happens after the above limit() calls to model sources as
       * late-kill. This is conservative and could be improved, but it matches
       * how we currently estimate register demand.
       */
      agx_foreach_ssa_src_rev(I, s) {
         assert(next_use_cursor >= 1);

         unsigned next_ip = next_ips[--next_use_cursor];
         assert((next_ip == DIST_INFINITY) == I->src[s].kill);

         if (I->src[s].kill) {
            remove_W_if_present(ctx, I->src[s].value);
         } else {
            ctx->next_uses[I->src[s].value] = next_ip;
         }
      }

      /* Add reloads for the sources in front of the instruction. We need to be
       * careful around exports, hoisting the reloads to before all exports.
       *
       * This is legal since all exports happen in parallel and all registers
       * are dead after the exports. The register file
       * must be big enough for everything exported, so it must be big enough
       * for all the reloaded values right before the parallel exports.
       */
      if (!ctx->dry_run) {
         for (unsigned k = 0; k < n_emit_order; ++k) {
            unsigned i = emit_order[k];
            insert_reload(ctx, ctx->block,
                          agx_before_instr_logical(ctx->shader, ctx->block, I),
                          R[i], by_repeat[i], &plan[i]);
         }
      }

      ctx->ip += instr_cycles(I);
   }

   assert(next_use_cursor == 0 && "exactly sized");

   int i;
   BITSET_FOREACH_SET(i, ctx->W, ctx->n)
      sblock->W_exit[sblock->nW_exit++] = i;

   unsigned nS = __bitset_count(ctx->S, BITSET_WORDS(ctx->n));
   sblock->S_exit = ralloc_array(ctx->memctx, unsigned, nS);

   BITSET_FOREACH_SET(i, ctx->S, ctx->n)
      sblock->S_exit[sblock->nS_exit++] = i;

   assert(nS == sblock->nS_exit);
   util_dynarray_fini(&local_next_ip);
}

/*
 * Section 4.2 of the paper. A value live into a loop that nothing in the loop
 * reads only needs a register again after the loop. Keeping it in one at the
 * header pays off only if the loop never needs that register: once the body
 * runs out of registers it spills the value, and the back edge then has to
 * reload it into the register the header expects, so the value is spilled and
 * reloaded on every iteration instead of once around the loop.
 *
 * Structured control flow lays a loop out contiguously from its header to its
 * last back edge. Mark the values read in the loop and return the registers
 * the loop's own peak pressure leaves for the others, which are live through
 * the loop. Rematerializable values are evicted first, so they count only
 * where an instruction reads or writes them.
 */

static bool
is_evictable_post_loop_repeat(const struct spill_ctx *ctx, unsigned v,
                              dist_t next_use_out)
{
   if (!ctx->allow_repeat_load_evict ||
       next_use_out < AGX_SPILL_LOOP_EXIT_PENALTY)
      return false;

   unsigned tree[AGX_REMAT_TREE_MAX_ALU];
   uint8_t len = 0;
   if (plan_remat_alu_tree(ctx, v, 0, tree, &len))
      return true;

   const agx_instr *L = ctx->repeat[v];
   if (!L || L->op != AGX_OPCODE_DEVICE_LOAD)
      return false;
   int16_t off;
   if (!L->memory_can_reorder || L->memory_is_packed ||
       ctx->shader->uniforms_written ||
       !remat_load_offset(L, ctx->repeat_comp[v], &off))
      return false;
   agx_foreach_ssa_src(L, s)
      return false;
   return true;
}

static unsigned
loop_room_for_live_through(struct spill_ctx *ctx, BITSET_WORD *used)
{
   agx_block *header = ctx->block;
   unsigned last = header->index;
   agx_foreach_predecessor(header, pred) {
      last = MAX2(last, (*pred)->index);
   }

   agx_foreach_block_from(ctx->shader, header, block) {
      if (block->index > last)
         break;

      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_src(I, s) {
            /* Header phis read their entry sources before the loop */
            if (I->op == AGX_OPCODE_PHI && block == header) {
               agx_block **pred = util_dynarray_element(
                  &header->predecessors, agx_block *, s);
               if ((*pred)->index < header->index)
                  continue;
            }

            if (I->src[s].value < ctx->n)
               BITSET_SET(used, I->src[s].value);
         }
      }
   }

   BITSET_WORD *through = BITSET_CALLOC(ctx->n);
   U_SPARSE_BITSET_FOREACH_SET(&header->live_in, v) {
      if (v < ctx->n && !BITSET_TEST(used, v))
         BITSET_SET(through, v);
   }

   BITSET_WORD *live = BITSET_CALLOC(ctx->n);
   unsigned peak = 0;

   agx_foreach_block_from(ctx->shader, header, block) {
      if (block->index > last)
         break;

      const struct spill_block *sb = spill_block(ctx, block);
      memset(live, 0, BITSET_BYTES(ctx->n));
      unsigned count = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
         if (v < ctx->n && !BITSET_TEST(through, v) && !ctx->remat[v] &&
             !is_evictable_post_loop_repeat(
                ctx, v, search_next_uses(&sb->next_use_out, v))) {
            BITSET_SET(live, v);
            count += node_size(ctx, v);
         }
      }

      agx_foreach_instr_in_block_rev(block, I) {
         unsigned here = count;
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (v >= ctx->n)
               continue;

            if (BITSET_TEST(live, v)) {
               BITSET_CLEAR(live, v);
               count -= node_size(ctx, v);
            } else {
               here += node_size(ctx, v);
            }
         }

         if (I->op != AGX_OPCODE_PHI) {
            agx_foreach_ssa_src(I, s) {
               const unsigned v = I->src[s].value;
               if (v >= ctx->n || BITSET_TEST(live, v) ||
                   BITSET_TEST(through, v))
                  continue;

               here += node_size(ctx, v);
               if (!ctx->remat[v]) {
                  BITSET_SET(live, v);
                  count += node_size(ctx, v);
               }
            }
         }

         if (agx_trial_coalesces_split(ctx->shader, I) &&
             I->src[0].value < ctx->n) {
            unsigned split_dests = 0;
            agx_foreach_ssa_dest(I, d) {
               if (I->dest[d].value < ctx->n)
                  split_dests += node_size(ctx, I->dest[d].value);
            }
            here -= MIN2(split_dests, node_size(ctx, I->src[0].value));
         }

         peak = MAX2(peak, here);
      }
   }

   free(live);
   free(through);
   return ctx->k > peak ? ctx->k - peak : 0;
}

/*
 * Hack's thesis sorts the live-in set (+ destinations of phis) by next-use
 * distance and takes as much as fits. On G17P and M5, values read in the loop
 * are taken first that way, and values live through the loop then fill only
 * the room the loop leaves them (section 4.2 of the paper). A remat-only pass
 * must not spill, so it keeps the thesis heuristic.
 */
static ATTRIBUTE_NOINLINE void
compute_w_entry_loop_header(struct spill_ctx *ctx)
{
   agx_block *block = ctx->block;
   struct spill_block *sb = spill_block(ctx, block);

   unsigned nP = u_sparse_bitset_count(&block->live_in);
   struct candidate *candidates = ctx->candidates;
   unsigned j = 0;

   foreach_next_use(&sb->next_use_in, i, dist) {
      assert(j < nP);
      candidates[j++] = (struct candidate){
         .node = i,
         .dist = dist,
         .tier = candidate_eviction_tier(ctx, i, dist, true),
      };
   }

   assert(j == nP);

   /* Sort by next-use distance */
   util_qsort_r(candidates, j, sizeof(struct candidate), cmp_dist, ctx);

   BITSET_WORD *used = NULL;
   BITSET_WORD *pre_W = NULL;
   unsigned room = 0;
   if (!ctx->remat_only) {
      used = BITSET_CALLOC(ctx->n);
      room = loop_room_for_live_through(ctx, used);
      /* Carry a value not read inside the loop only if it is already resident
       * on entry from a forward predecessor; filling an already-spilled
       * live-through value on the preheader edge wastes a fill and ties up
       * registers across the loop. */
      agx_foreach_predecessor(block, P) {
         if ((*P)->index < block->index) {
            if (!pre_W)
               pre_W = BITSET_CALLOC(ctx->n);
            struct spill_block *sp = spill_block(ctx, *P);
            for (unsigned k = 0; k < sp->nW_exit; ++k)
               BITSET_SET(pre_W, sp->W_exit[k]);
         }
      }
      /* Header PHI destinations are defined at the header rather than carried
       * under the same SSA name from a forward predecessor; keep their
       * existing selection rule so register-resident header PHIs read only
       * after loop exit are not forced to spill. */
      if (pre_W) {
         agx_foreach_phi_in_block(block, phi) {
            if (!phi->dest[0].memory && phi->dest[0].value < ctx->n)
               BITSET_SET(pre_W, phi->dest[0].value);
         }
      }
   }

   /* Take as much as we can, values read in the loop first */
   unsigned through = 0;
   for (unsigned pass = 0; pass < (used ? 2 : 1); ++pass) {
      for (unsigned i = 0; i < j; ++i) {
         unsigned node = candidates[i].node;
         unsigned comps = node_size(ctx, node);

         if (used && BITSET_TEST(used, node) != (pass == 0))
            continue;

         if (used && pass == 1) {
            if (pre_W && !ctx->remat[node] && !BITSET_TEST(pre_W, node) &&
                !keep_in_registers(ctx, node))
               continue;

            if (through + comps > room)
               continue;
         }

         if (ctx->hdr_keep && !BITSET_TEST(ctx->hdr_keep, node) &&
             !keep_in_registers(ctx, node))
            continue;

         if ((ctx->nW + comps) <= ctx->k || keep_in_registers(ctx, node)) {
            if (used && pass == 1)
               through += comps;
            insert_W(ctx, node);
            sb->W_entry[sb->nW_entry++] = node;
         }
      }
   }

   assert(ctx->nW <= ctx->k ||
          (ctx->remat_only && ctx->nW <= AGX_NUM_REGS));
   free(pre_W);
   free(used);
}

/*
 * Compute W_entry for a block. Section 4.2 in the paper.
 */
static ATTRIBUTE_NOINLINE void
compute_w_entry(struct spill_ctx *ctx)
{
   agx_block *block = ctx->block;
   struct spill_block *sb = spill_block(ctx, block);

   /* Nothing to do for start blocks */
   if (agx_num_predecessors(block) == 0)
      return;

   /* Loop headers have a different heuristic */
   if (block->loop_header) {
      compute_w_entry_loop_header(ctx);
      return;
   }

   /* Usual blocks follow */
   unsigned *freq = ctx->freq;
   unsigned *sfreq = ctx->sfreq;
   const unsigned n_preds = agx_num_predecessors(ctx->block);

   /* Record what's written at the end of each predecessor */
   agx_foreach_predecessor(ctx->block, P) {
      struct spill_block *sp = spill_block(ctx, *P);

      for (unsigned i = 0; i < sp->nW_exit; ++i) {
         unsigned v = sp->W_exit[i];
         freq[v]++;
      }
      if (sfreq) {
         for (unsigned i = 0; i < sp->nS_exit; ++i)
            sfreq[sp->S_exit[i]]++;
      }
   }

   struct candidate *candidates = ctx->candidates;
   unsigned j = 0;

   /* Variables that are in all predecessors are assumed in W_entry unless they
    * are not read in this block and can be dropped at zero spill cost (source-
    * free rematerializable values, or values already spilled on every
    * predecessor): demoting those into candidate order prevents them from
    * unconditionally crowding out merge-block phis and closer-use candidates.
    *
    * A partially-resident non-remat value that is already spilled on every
    * predecessor and not read in this block stays spilled instead of forcing
    * an eager merge-edge reload that can cascade across sequential branches.
    */
   foreach_next_use(&sb->next_use_in, i, dist) {
      if (freq[i] == n_preds) {
         if (dist >= sb->cycles &&
             (ctx->remat[i] || (sfreq && sfreq[i] == n_preds))) {
            candidates[j++] = (struct candidate){
               .node = i,
               .dist = dist,
            };
         } else {
            insert_W(ctx, i);
            sb->W_entry[sb->nW_entry++] = i;
         }
      } else if (freq[i]) {
         if (sfreq && !ctx->remat[i] && sfreq[i] == n_preds &&
             dist >= sb->cycles)
            continue;
         candidates[j++] = (struct candidate){
            .node = i,
            .dist = dist,
         };
      }
   }

   /* Compute candidate eviction tiers only after all all-predecessor values
    * have been inserted into ctx->W, so operand membership checks see the full
    * entry register set.
    */
   for (unsigned i = 0; i < j; ++i) {
      candidates[i].tier = candidate_eviction_tier(
         ctx, candidates[i].node, candidates[i].dist, true);
   }

   bool has_body_instr = false;
   agx_foreach_instr_in_block(ctx->block, BI) {
      if (BI->op != AGX_OPCODE_PHI && !instr_after_logical_end(BI)) {
         has_body_instr = true;
         break;
      }
   }

   agx_foreach_phi_in_block(ctx->block, I) {
      bool all_found = true;
      unsigned n_missing = 0;
      unsigned n_needs_store = 0;

      agx_foreach_predecessor(ctx->block, pred) {
         struct spill_block *sp = spill_block(ctx, *pred);
         bool found = false;

         agx_index src = I->src[agx_predecessor_index(ctx->block, *pred)];
         if (src.type != AGX_INDEX_NORMAL) {
            n_needs_store++;
            continue;
         }

         unsigned v = src.value;
         /* A source-free rematerializable value (immediate, read-only uniform,
          * or system register) is never spilled to memory: materializing it
          * along the incoming edge into the phi's register costs zero memory
          * traffic, so missing from pred->W_exit must not force the whole phi
          * into scratch. */
         if (ctx->remat[v]) {
            found = true;
         } else {
            for (unsigned i = 0; i < sp->nW_exit; ++i) {
               if (sp->W_exit[i] == v) {
                  found = true;
                  break;
               }
            }
         }

         all_found &= found;
         if (!found) {
            n_missing++;
         } else if (ctx->remat[v]) {
            n_needs_store++;
         } else {
            bool in_s = false;
            for (unsigned k = 0; k < sp->nS_exit; ++k) {
               if (sp->S_exit[k] == v) {
                  in_s = true;
                  break;
               }
            }
            if (!in_s)
               n_needs_store++;
         }
      }

      const dist_t dist =
         search_next_uses(&sb->next_use_in, I->dest[0].value);

      /* Heuristic: if any phi source is spilled, spill the whole phi. This is
       * suboptimal, but it massively reduces pointless fill/spill chains with
       * massive phi webs. A remat-only pass never spills: the missing sources
       * are constants, rematerialized along their edges.
       *
       * A phi this block reads is the exception. Spilled, it is filled before
       * that read on every path into the block, and its sources still in
       * registers are spilled on their edges. In registers, only its spilled
       * sources are filled, each on its own edge, so that costs no more
       * memory traffic and frees the slot. Whether it fits is left to the
       * next-use order below, like any other candidate.
       *
       * Likewise, on a non-loop pure merge block (no body instructions that
       * can evict values), or an in-loop non-header merge block whose phi is
       * consumed before exiting the loop (dist < AGX_SPILL_LOOP_EXIT_PENALTY),
       * a phi whose incoming edges would require at least as many spill stores
       * as missing fills can safely claim leftover entry registers (tier 4,
       * strictly after resident live-ins and normal phis), breaking
       * spilled-phi cascades across nested if/switch ladders without
       * displacing any resident live-in.
       */
      const bool spare_merge_phi =
         !all_found && !ctx->remat_only && dist >= sb->cycles &&
         ((!has_body_instr && !sb->in_loop) ||
          (sb->in_loop && dist < AGX_SPILL_LOOP_EXIT_PENALTY)) &&
         n_needs_store >= n_missing;
      if (!all_found && !ctx->remat_only && dist >= sb->cycles &&
          !spare_merge_phi)
         continue;

      candidates[j++] = (struct candidate){
         .node = I->dest[0].value,
         .dist = dist,
         .tier = spare_merge_phi ? 4 : 0,
      };
   }

   /* Sort by next-use distance */
   util_qsort_r(candidates, j, sizeof(struct candidate), cmp_dist, ctx);

   /* Take as much as we can */
   for (unsigned i = 0; i < j; ++i) {
      unsigned node = candidates[i].node;
      unsigned comps = node_size(ctx, node);

      if ((ctx->nW + comps) <= ctx->k || keep_in_registers(ctx, node)) {
         insert_W(ctx, node);
         sb->W_entry[sb->nW_entry++] = node;
      }
   }

   assert((ctx->nW <= ctx->k ||
           (ctx->remat_only && ctx->nW <= AGX_NUM_REGS)) &&
          "invariant");

   /* Restore touched freq[] and sfreq[] entries sparsely for the next block. */
   agx_foreach_predecessor(ctx->block, P) {
      struct spill_block *sp = spill_block(ctx, *P);

      for (unsigned i = 0; i < sp->nW_exit; ++i)
         freq[sp->W_exit[i]] = 0;
      if (sfreq) {
         for (unsigned i = 0; i < sp->nS_exit; ++i)
            sfreq[sp->S_exit[i]] = 0;
      }
   }
}

/*
 * We initialize S with the union of S at the exit of (forward edge)
 * predecessors and the complement of W, intersected with the live-in set. The
 * former propagates S forward. The latter ensures we spill along the edge when
 * a live value is not selected for the entry W.
 */
static ATTRIBUTE_NOINLINE void
compute_s_entry(struct spill_ctx *ctx)
{
   unsigned v;

   agx_foreach_predecessor(ctx->block, pred) {
      struct spill_block *sp = spill_block(ctx, *pred);

      for (unsigned i = 0; i < sp->nS_exit; ++i) {
         v = sp->S_exit[i];

         if (u_sparse_bitset_test(&ctx->block->live_in, v))
            BITSET_SET(ctx->S, v);
      }
   }

   U_SPARSE_BITSET_FOREACH_SET(&ctx->block->live_in, v) {
      if (!BITSET_TEST(ctx->W, v))
         BITSET_SET(ctx->S, v);
   }

   /* Copy ctx->S to S_entry for later look-ups with coupling code */
   struct spill_block *sb = spill_block(ctx, ctx->block);
   unsigned nS = __bitset_count(ctx->S, BITSET_WORDS(ctx->n));
   sb->S_entry = ralloc_array(ctx->memctx, unsigned, nS);

   int i;
   BITSET_FOREACH_SET(i, ctx->S, ctx->n)
      sb->S_entry[sb->nS_entry++] = i;

   assert(sb->nS_entry == nS);
}

struct block_local_defs {
   uint32_t *defined;
   unsigned n_defined;
};

/* Braun & Hack Section 4.1: penalize loop-exit edges so spilling inside a hot
 * loop evicts outer/post-loop values ahead of loop-carried inner values. */
#define AGX_SPILL_MAX_DIST (DIST_INFINITY / 2u)

static inline dist_t
dist_add_clamped(dist_t d, uint32_t penalty)
{
   if (d == DIST_INFINITY)
      return DIST_INFINITY;
   dist_t sum = dist_sum(d, penalty);
   return MIN2(sum, AGX_SPILL_MAX_DIST);
}

static ATTRIBUTE_NOINLINE void
global_next_use_distances(agx_context *ctx, void *memctx,
                          struct spill_block *blocks)
{
   u_worklist worklist;
   u_worklist_init(&worklist, ctx->num_blocks, NULL);

   /* Compute structured loop-nesting depth per block: for each loop header h,
    * find its furthest back-edge predecessor and count the loop once even when
    * multiple continue edges target the same header. */
   uint32_t *loop_depth = calloc(MAX2(ctx->num_blocks, 1), sizeof(*loop_depth));
   uint32_t *loop_end = calloc(MAX2(ctx->num_blocks, 1), sizeof(*loop_end));
   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (succ->loop_header && succ->index <= block->index &&
             block->index < ctx->num_blocks) {
            loop_end[succ->index] = MAX2(loop_end[succ->index],
                                         (uint32_t)block->index + 1u);
         }
      }
   }
   for (unsigned h = 0; h < ctx->num_blocks; ++h) {
      for (unsigned i = h; i < loop_end[h]; ++i)
         loop_depth[i]++;
   }
   free(loop_end);

   BITSET_WORD *defined = BITSET_CALLOC(ctx->alloc);
   BITSET_WORD *phi_dests = BITSET_CALLOC(ctx->alloc);
   struct block_local_defs *local_defs =
      calloc(ctx->num_blocks, sizeof(*local_defs));
   struct util_dynarray def_scratch = UTIL_DYNARRAY_INIT;

   /* Precompute each block's local first uses (seeded directly into
    * next_use_in) and defined variable list once before the worklist loop. */
   agx_foreach_block(ctx, block) {
      struct spill_block *sb = &blocks[block->index];
      sb->in_loop = loop_depth[block->index] != 0;

      init_next_uses(&sb->next_use_in, memctx);
      init_next_uses(&sb->next_use_out, memctx);

      util_dynarray_clear(&def_scratch);
      uint32_t cycle = 0;

      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_PHI) {
            cycle += instr_cycles(I);
            continue;
         }

         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;
            assert(v < ctx->alloc);
            if (!BITSET_TEST(defined, v))
               set_next_use_min(&sb->next_use_in, v, cycle);
         }

         agx_foreach_ssa_dest(I, d) {
            uint32_t v = I->dest[d].value;
            assert(v < ctx->alloc);
            if (!BITSET_TEST(defined, v)) {
               BITSET_SET(defined, v);
               util_dynarray_append(&def_scratch, v);
            }
         }

         cycle += instr_cycles(I);
      }

      sb->cycles = cycle;
      unsigned n_def = util_dynarray_num_elements(&def_scratch, uint32_t);
      if (n_def) {
         local_defs[block->index].n_defined = n_def;
         local_defs[block->index].defined = malloc(n_def * sizeof(uint32_t));
         memcpy(local_defs[block->index].defined,
                util_dynarray_begin(&def_scratch), n_def * sizeof(uint32_t));
         for (unsigned i = 0; i < n_def; ++i)
            BITSET_CLEAR(defined, local_defs[block->index].defined[i]);
      }

      agx_worklist_push_head(&worklist, block);
   }

   util_dynarray_fini(&def_scratch);

   /* Iterate the work list in reverse order since liveness is backwards */
   while (!u_worklist_is_empty(&worklist)) {
      agx_block *blk = agx_worklist_pop_head(&worklist);
      struct spill_block *sb = &blocks[blk->index];
      const struct block_local_defs *ld = &local_defs[blk->index];

      for (unsigned i = 0; i < ld->n_defined; ++i)
         BITSET_SET(defined, ld->defined[i]);

      /* Apply transfer function: local first uses are already in next_use_in
       * with cycle < sb->cycles, so taking the minimum preserves them while
       * incorporating monotonically decreasing next_use_out distances. */
      foreach_next_use(&sb->next_use_out, node, dist) {
         if (!BITSET_TEST(defined, node)) {
            dist_t d = dist_sum(dist, sb->cycles);
            if (d != DIST_INFINITY)
               set_next_use_min(&sb->next_use_in, node, d);
         }
      }

      for (unsigned i = 0; i < ld->n_defined; ++i)
         BITSET_CLEAR(defined, ld->defined[i]);

      /* Propagate the live in of the successor (blk) to the live out of
       * predecessors.
       *
       * Phi nodes are logically on the control flow edge and act in parallel.
       * Skip phi destinations from next_use_in and make each predecessor's
       * corresponding phi source live with distance 0.
       */
      bool has_phis = false;
      agx_foreach_phi_in_block(blk, I) {
         assert(I->dest[0].type == AGX_INDEX_NORMAL);
         BITSET_SET(phi_dests, I->dest[0].value);
         has_phis = true;
      }

      agx_foreach_predecessor(blk, pred) {
         struct spill_block *sp = &blocks[(*pred)->index];
         bool progress = false;
         uint32_t exit_penalty = 0;
         if (loop_depth[(*pred)->index] > loop_depth[blk->index]) {
            const uint32_t delta =
               MIN2(loop_depth[(*pred)->index] - loop_depth[blk->index], 100u);
            exit_penalty = delta * AGX_SPILL_LOOP_EXIT_PENALTY;
         }

         if (has_phis) {
            foreach_next_use(&sb->next_use_in, node, dist) {
               if (!BITSET_TEST(phi_dests, node) &&
                   set_next_use_min(&sp->next_use_out, node,
                                    dist_add_clamped(dist, exit_penalty)))
                  progress = true;
            }

            unsigned pred_idx = agx_predecessor_index(blk, *pred);
            agx_foreach_phi_in_block(blk, I) {
               agx_index operand = I->src[pred_idx];
               if (operand.type == AGX_INDEX_NORMAL &&
                   set_next_use_min(&sp->next_use_out, operand.value,
                                    exit_penalty))
                  progress = true;
            }
         } else {
            foreach_next_use(&sb->next_use_in, node, dist) {
               if (set_next_use_min(&sp->next_use_out, node,
                                    dist_add_clamped(dist, exit_penalty)))
                  progress = true;
            }
         }

         if (progress)
            agx_worklist_push_tail(&worklist, *pred);
      }

      if (has_phis) {
         agx_foreach_phi_in_block(blk, I)
            BITSET_CLEAR(phi_dests, I->dest[0].value);
      }
   }

   for (unsigned i = 0; i < ctx->num_blocks; ++i)
      free(local_defs[i].defined);
   free(local_defs);
   free(loop_depth);
   free(phi_dests);
   free(defined);
   u_worklist_fini(&worklist);
}

static ATTRIBUTE_NOINLINE void
validate_next_use_info(UNUSED agx_context *ctx,
                       UNUSED struct spill_block *blocks)
{
#ifndef NDEBUG
   agx_foreach_block(ctx, blk) {
      struct spill_block *sb = &blocks[blk->index];

      /* Invariant: next-use distance is finite iff the node is live */
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_in, i)
         assert(search_next_uses(&sb->next_use_in, i) < DIST_INFINITY);

      U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, i)
         assert(search_next_uses(&sb->next_use_out, i) < DIST_INFINITY);

      foreach_next_use(&sb->next_use_in, i, _)
         assert(u_sparse_bitset_test(&blk->live_in, i));

      foreach_next_use(&sb->next_use_out, i, _)
         assert(u_sparse_bitset_test(&blk->live_out, i));
   }
#endif
}

/* SSA repair after rematerialization may merge different register copies of
 * one literal. Prove the entire scalar PHI/MOV web, including loop backedges,
 * before replacing a PHI. No partially-known input is assumed constant. */
struct constant_phi_edge {
   unsigned parent;
   int next;
};

static bool
constant_phi_scalar(agx_index x)
{
   return x.type == AGX_INDEX_NORMAL && !x.memory && !x.has_reg &&
          !x.abs && !x.neg && agx_channels(x) == 1 &&
          (x.size == AGX_SIZE_16 || x.size == AGX_SIZE_32 ||
           x.size == AGX_SIZE_64);
}

static bool
constant_phi_is_leaf(const agx_context *ctx, const agx_instr *I)
{
   if (I->op == AGX_OPCODE_MOV_IMM) {
      return I->nr_srcs == 0 &&
             (I->dest[0].size == AGX_SIZE_16 ||
              I->dest[0].size == AGX_SIZE_32);
   }

   if (I->op == AGX_OPCODE_GET_SR) {
      return I->nr_srcs == 0 &&
             (I->dest[0].size == AGX_SIZE_16 ||
              I->dest[0].size == AGX_SIZE_32);
   }

   return agx_can_rematerialize_uniform(ctx, I);
}

static bool
constant_phi_transparent(const agx_context *ctx, const agx_instr *I)
{
   if (!I || I->nr_dests != 1 || !constant_phi_scalar(I->dest[0]) ||
       I->saturate || I->invert_cond)
      return false;

   if (constant_phi_is_leaf(ctx, I))
      return true;

   if ((I->op != AGX_OPCODE_MOV || I->nr_srcs != 1) &&
       (I->op != AGX_OPCODE_PHI || I->nr_srcs == 0))
      return false;

   agx_foreach_src(I, s) {
      if (!constant_phi_scalar(I->src[s]) ||
          I->src[s].size != I->dest[0].size)
         return false;
   }

   return true;
}

static bool
constant_phi_leaves_match(const agx_instr *a, const agx_instr *b,
                          enum agx_size size)
{
   if (a->op != b->op)
      return false;

   switch (a->op) {
   case AGX_OPCODE_MOV_IMM: {
      uint64_t mask =
         size == AGX_SIZE_16 ? UINT64_C(0xffff) : UINT64_C(0xffffffff);
      return (a->imm & mask) == (b->imm & mask);
   }
   case AGX_OPCODE_GET_SR:
      return a->sr == b->sr;
   case AGX_OPCODE_MOV:
      return agx_is_equiv(a->src[0], b->src[0]) &&
             a->src[0].size == b->src[0].size;
   default:
      return false;
   }
}

static bool
constant_phi_prove(const agx_context *ctx, agx_instr **defs, const int *parents,
                   const struct constant_phi_edge *edges, unsigned n,
                   unsigned start, BITSET_WORD *visited, BITSET_WORD *grounded,
                   unsigned *nodes, unsigned *work, const agx_instr **root_leaf)
{
   memset(visited, 0, BITSET_BYTES(n));
   memset(grounded, 0, BITSET_BYTES(n));
   unsigned count = 1, read = 0, roots = 0;
   const agx_instr *leaf = NULL;
   enum agx_size size = defs[start]->dest[0].size;
   nodes[0] = start;
   BITSET_SET(visited, start);

   while (read < count) {
      unsigned v = nodes[read++];
      const agx_instr *I = defs[v];
      if (!constant_phi_transparent(ctx, I) || I->dest[0].size != size)
         return false;

      if (constant_phi_is_leaf(ctx, I)) {
         if (leaf && !constant_phi_leaves_match(leaf, I, size))
            return false;
         leaf = I;
         BITSET_SET(grounded, v);
         work[roots++] = v;
         continue;
      }

      agx_foreach_src(I, s) {
         unsigned src = I->src[s].value;
         if (src >= n || !defs[src])
            return false;
         if (!BITSET_TEST(visited, src)) {
            BITSET_SET(visited, src);
            nodes[count++] = src;
         }
      }
   }

   if (!leaf)
      return false;

   /* Every node must have a path to a proven leaf. Otherwise a root-free cycle
    * could have contributed an unknown input beside a known leaf. Traverse
    * reverse edges from the actual leaf definitions, rather than guessing
    * that an unresolved PHI input agrees with an already-known one. */
   unsigned proven = roots;
   read = 0;
   while (read < proven) {
      unsigned v = work[read++];
      for (int e = parents[v]; e >= 0; e = edges[e].next) {
         unsigned parent = edges[e].parent;
         if (BITSET_TEST(visited, parent) &&
             !BITSET_TEST(grounded, parent)) {
            BITSET_SET(grounded, parent);
            work[proven++] = parent;
         }
      }
   }

   if (proven != count)
      return false;

   *root_leaf = leaf;
   return true;
}

bool
agx_fold_agx3_spill_constant_phis(agx_context *ctx)
{
   if (!ctx->key || !agx_isa_is_agx3(ctx->key->dev.encoding) ||
       ctx->is_preamble || !ctx->alloc)
      return false;

   void *memctx = ralloc_context(NULL);
   unsigned n = ctx->alloc;
   agx_instr **defs = rzalloc_array(memctx, agx_instr *, n);
   int *parents = ralloc_array(memctx, int, n);
   memset(parents, 0xff, n * sizeof(*parents));
   struct util_dynarray edges;
   util_dynarray_init(&edges, memctx);

   agx_foreach_instr_global(ctx, I) {
      if (I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
          !I->dest[0].memory && !I->dest[0].has_reg)
         defs[I->dest[0].value] = I;

      if (!constant_phi_transparent(ctx, I) || constant_phi_is_leaf(ctx, I))
         continue;

      agx_foreach_src(I, s) {
         unsigned src = I->src[s].value;
         if (src >= n)
            continue;
         struct constant_phi_edge edge = {
            .parent = I->dest[0].value, .next = parents[src],
         };
         parents[src] = util_dynarray_num_elements(&edges, struct constant_phi_edge);
         util_dynarray_append(&edges, edge);
      }
   }

   BITSET_WORD *visited = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *grounded = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   unsigned *nodes = ralloc_array(memctx, unsigned, n);
   unsigned *work = ralloc_array(memctx, unsigned, n);
   bool progress = false;

   agx_foreach_block(ctx, block) {
      /* Preserve the ELSE/PHI prefix: literals execute after all surviving
       * parallel PHIs, never between them. */
      agx_cursor cursor = agx_after_block(block);
      agx_foreach_instr_in_block(block, I) {
         if (I->op != AGX_OPCODE_PHI && I->op != AGX_OPCODE_ELSE_ICMP &&
             I->op != AGX_OPCODE_ELSE_FCMP) {
            cursor = agx_before_instr(I);
            break;
         }
      }
      agx_builder b = agx_init_builder(ctx, cursor);
      agx_foreach_phi_in_block_safe(block, phi) {
         const agx_instr *leaf = NULL;
         if (constant_phi_transparent(ctx, phi) &&
             constant_phi_prove(ctx, defs, parents, util_dynarray_begin(&edges),
                                n, phi->dest[0].value, visited, grounded, nodes,
                                work, &leaf)) {
            if (leaf->op == AGX_OPCODE_MOV_IMM) {
               uint64_t mask = phi->dest[0].size == AGX_SIZE_16
                                  ? UINT64_C(0xffff)
                                  : UINT64_C(0xffffffff);
               agx_mov_imm_to(&b, phi->dest[0], leaf->imm & mask);
            } else if (leaf->op == AGX_OPCODE_GET_SR) {
               agx_get_sr_to(&b, phi->dest[0], leaf->sr);
            } else {
               agx_mov_to(&b, phi->dest[0], leaf->src[0]);
            }
            agx_remove_instruction(phi);
            progress = true;
         }
      }
   }

   ralloc_free(memctx);
   return progress;
}

/*
 * Reachability-based dead code elimination after spilling.
 *
 * Unlike agx_dce(), this removes dead loop-header PHIs and dead PHI cycles.
 * Spilling with repeatable ALU/load rematerialization or constant-PHI folding
 * can eliminate every fill of a spilled value, making its spill store dead and
 * leaving a loop-header PHI inserted by agx_repair_ssa() with zero uses. Such
 * a dead loop-header PHI is excluded from liveness and demand accounting, yet
 * RA still assigns it a register that is never killed, causing register leaks
 * and spurious RA failures.
 */
static void
agx_spill_dce(agx_context *ctx)
{
   if (!ctx->alloc)
      return;

   agx_instr **defs = calloc(ctx->alloc, sizeof(*defs));
   uint32_t *worklist = malloc(ctx->alloc * sizeof(*worklist));
   BITSET_WORD *live = BITSET_CALLOC(ctx->alloc);
   unsigned head = 0, tail = 0;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         assert(I->dest[d].value < ctx->alloc);
         defs[I->dest[d].value] = I;
      }
   }

   agx_foreach_instr_global(ctx, I) {
      const bool rt_completion =
         (I->op == AGX_OPCODE_SCS_LOAD_REGISTER_INDEXED_AGX3 ||
          I->op == AGX_OPCODE_SCS_LOAD_REGISTER_BASE_AGX3) &&
         I->scs_rt_completion;
      if (agx_opcodes_info[I->op].can_eliminate &&
          !I->agx3_tex_coord_stage && !rt_completion)
         continue;

      agx_foreach_ssa_src(I, s) {
         unsigned v = I->src[s].value;
         if (!BITSET_TEST(live, v)) {
            BITSET_SET(live, v);
            worklist[tail++] = v;
         }
      }
   }

   while (head < tail) {
      unsigned v = worklist[head++];
      agx_instr *I = defs[v];
      if (!I)
         continue;

      agx_foreach_ssa_dest(I, d) {
         defs[I->dest[d].value] = NULL;
      }

      agx_foreach_ssa_src(I, s) {
         unsigned src = I->src[s].value;
         if (!BITSET_TEST(live, src)) {
            BITSET_SET(live, src);
            worklist[tail++] = src;
         }
      }
   }

   agx_foreach_instr_global_safe(ctx, I) {
      const bool rt_completion =
         (I->op == AGX_OPCODE_SCS_LOAD_REGISTER_INDEXED_AGX3 ||
          I->op == AGX_OPCODE_SCS_LOAD_REGISTER_BASE_AGX3) &&
         I->scs_rt_completion;
      if (!agx_opcodes_info[I->op].can_eliminate ||
          I->agx3_tex_coord_stage || rt_completion)
         continue;

      bool needed = false;
      agx_foreach_ssa_dest(I, d) {
         if (BITSET_TEST(live, I->dest[d].value)) {
            needed = true;
            break;
         }
      }

      if (!needed)
         agx_remove_instruction(I);
   }

   free(defs);
   free(worklist);
   free(live);
}

static bool
is_direct_spill_mov(const agx_instr *I, unsigned n)
{
   return I->op == AGX_OPCODE_MOV && I->dest[0].type == AGX_INDEX_NORMAL &&
          I->dest[0].memory && I->dest[0].value >= n &&
          I->dest[0].value < 2 * n && I->src[0].type == AGX_INDEX_NORMAL &&
          !I->src[0].memory && I->src[0].value == I->dest[0].value - n &&
          !I->src[0].abs && !I->src[0].neg;
}

static void
compute_spill_availability(agx_context *ctx, agx_block **idx_to_blk,
                           const BITSET_WORD *gen_any, const BITSET_WORD *kill,
                           BITSET_WORD *avail_in, BITSET_WORD *avail_out,
                           unsigned nb, unsigned words)
{
   for (unsigned b = 0; b < nb; ++b) {
      agx_block *block = idx_to_blk[b];
      if (!block)
         continue;
      BITSET_WORD *av_out = avail_out + (size_t)b * words;
      if (agx_num_predecessors(block) == 0)
         memcpy(av_out, gen_any + (size_t)b * words, words * sizeof(BITSET_WORD));
      else
         memset(av_out, 0xff, words * sizeof(BITSET_WORD));
   }

   bool changed = true;
   while (changed) {
      changed = false;
      agx_foreach_block(ctx, block) {
         unsigned b = block->index;
         BITSET_WORD *av_in = avail_in + (size_t)b * words;
         BITSET_WORD *av_out = avail_out + (size_t)b * words;
         const BITSET_WORD *ga = gen_any + (size_t)b * words;
         const BITSET_WORD *k = kill + (size_t)b * words;

         if (agx_num_predecessors(block) == 0) {
            memset(av_in, 0, words * sizeof(BITSET_WORD));
         } else {
            bool first = true;
            agx_foreach_predecessor(block, pred) {
               const BITSET_WORD *po =
                  avail_out + (size_t)(*pred)->index * words;
               if (first) {
                  memcpy(av_in, po, words * sizeof(BITSET_WORD));
                  first = false;
               } else {
                  for (unsigned w = 0; w < words; ++w)
                     av_in[w] &= po[w];
               }
            }
         }

         for (unsigned w = 0; w < words; ++w) {
            BITSET_WORD nv = (av_in[w] & ~k[w]) | ga[w];
            if (nv != av_out[w]) {
               av_out[w] = nv;
               changed = true;
            }
         }
      }
   }
}

/*
 * Hoist anticipated spill stores out of diverging control flow and loops.
 *
 * When a value v is resident in a GPR at the exit of a forward-branching block
 * B (or a unique forward loop preheader), is not yet available on the stack at
 * B's exit, and every path leaving B spills m[v] = mov v before exiting or
 * redefining v, inserting one m[v] = mov v at the logical end of B and deleting
 * the now-redundant dominated stores replaces O(branches) or O(iterations)
 * duplicate stores with a single converged store while adding zero GPR pressure
 * (v is already in W_exit(B)).
 */
static void
hoist_anticipated_spills(agx_context *ctx, void *memctx,
                         struct spill_block *blocks, const uint8_t *channels,
                         const enum agx_size *sizes, const uint32_t *def_blk,
                         unsigned n)
{
   unsigned nb = ctx->num_blocks;
   if (nb < 3 || n == 0)
      return;

   void *tmpctx = ralloc_context(memctx);

   /* Compact the analysis to SSA values that actually have at least one direct
    * spill store m[v] = mov v, keeping memory and dataflow sweeps proportional
    * to spilled values rather than total SSA count. */
   BITSET_WORD *is_cand = rzalloc_array(tmpctx, BITSET_WORD, BITSET_WORDS(n));
   unsigned num_cands = 0;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (is_direct_spill_mov(I, n)) {
            unsigned v = I->src[0].value;
            if (!BITSET_TEST(is_cand, v)) {
               BITSET_SET(is_cand, v);
               num_cands++;
            }
         }
      }
   }

   if (num_cands == 0) {
      ralloc_free(tmpctx);
      return;
   }

   unsigned words = BITSET_WORDS(num_cands);
   if ((uint64_t)nb * words > 262144) {
      ralloc_free(tmpctx);
      return;
   }

   unsigned *cand_to_ssa = ralloc_array(tmpctx, unsigned, num_cands);
   unsigned *ssa_to_cand = ralloc_array(tmpctx, unsigned, n);
   memset(ssa_to_cand, 0xff, n * sizeof(unsigned));
   {
      unsigned c = 0;
      int v;
      BITSET_FOREACH_SET(v, is_cand, n) {
         cand_to_ssa[c] = v;
         ssa_to_cand[v] = c;
         c++;
      }
   }

   BITSET_WORD *gen = rzalloc_array(tmpctx, BITSET_WORD, (size_t)nb * words);
   BITSET_WORD *gen_any =
      rzalloc_array(tmpctx, BITSET_WORD, (size_t)nb * words);
   BITSET_WORD *kill = rzalloc_array(tmpctx, BITSET_WORD, (size_t)nb * words);
   BITSET_WORD *antic_in =
      rzalloc_array(tmpctx, BITSET_WORD, (size_t)nb * words);
   BITSET_WORD *antic_out =
      rzalloc_array(tmpctx, BITSET_WORD, (size_t)nb * words);
   BITSET_WORD *avail_in =
      rzalloc_array(tmpctx, BITSET_WORD, (size_t)nb * words);
   BITSET_WORD *avail_out =
      rzalloc_array(tmpctx, BITSET_WORD, (size_t)nb * words);
   BITSET_WORD *w_exit = rzalloc_array(tmpctx, BITSET_WORD, words);
   BITSET_WORD *w_succ_entry = rzalloc_array(tmpctx, BITSET_WORD, words);
   BITSET_WORD *tmp = rzalloc_array(tmpctx, BITSET_WORD, words);
   agx_block **idx_to_blk = rzalloc_array(tmpctx, agx_block *, nb);

   for (unsigned c = 0; c < num_cands; ++c) {
      unsigned v = cand_to_ssa[c];
      if (def_blk[v] < nb)
         BITSET_SET(kill + (size_t)def_blk[v] * words, c);
   }

   agx_foreach_block(ctx, block) {
      unsigned b = block->index;
      idx_to_blk[b] = block;
      BITSET_WORD *g = gen + (size_t)b * words;
      BITSET_WORD *ga = gen_any + (size_t)b * words;
      const BITSET_WORD *k = kill + (size_t)b * words;

      agx_foreach_instr_in_block(block, I) {
         if (is_direct_spill_mov(I, n)) {
            unsigned c = ssa_to_cand[I->src[0].value];
            BITSET_SET(ga, c);
            if (!BITSET_TEST(k, c))
               BITSET_SET(g, c);
         }
      }
   }

   /* Backwards fixed-point: spills anticipated along every path out of B. */
   bool changed = true;
   while (changed) {
      changed = false;
      for (int bi = (int)nb - 1; bi >= 0; --bi) {
         agx_block *block = idx_to_blk[bi];
         if (!block)
            continue;
         BITSET_WORD *ao = antic_out + (size_t)bi * words;
         BITSET_WORD *ai = antic_in + (size_t)bi * words;
         const BITSET_WORD *g = gen + (size_t)bi * words;
         const BITSET_WORD *k = kill + (size_t)bi * words;

         unsigned nsucc = 0;
         agx_foreach_successor(block, succ) {
            const BITSET_WORD *si = antic_in + (size_t)succ->index * words;
            if (nsucc == 0)
               memcpy(tmp, si, words * sizeof(BITSET_WORD));
            else {
               for (unsigned w = 0; w < words; ++w)
                  tmp[w] &= si[w];
            }
            nsucc++;
         }
         if (nsucc == 0)
            memset(tmp, 0, words * sizeof(BITSET_WORD));

         memcpy(ao, tmp, words * sizeof(BITSET_WORD));
         for (unsigned w = 0; w < words; ++w) {
            BITSET_WORD nv = g[w] | (ao[w] & ~k[w]);
            if (nv != ai[w]) {
               ai[w] = nv;
               changed = true;
            }
         }
      }
   }

   compute_spill_availability(ctx, idx_to_blk, gen_any, kill, avail_in,
                              avail_out, nb, words);

   /* Hoist into the earliest forward split or unique loop preheader where v is
    * resident in W_exit and not yet available on the stack. Propagating
    * avail_out forward in block order ensures nested if/else chains hoist once
    * to the outermost dominating split. */
   bool hoisted_any = false;
   agx_foreach_block(ctx, block) {
      unsigned b = block->index;
      BITSET_WORD *av_in = avail_in + (size_t)b * words;
      BITSET_WORD *av_out = avail_out + (size_t)b * words;
      BITSET_WORD *ga = gen_any + (size_t)b * words;
      const BITSET_WORD *k = kill + (size_t)b * words;

      if (agx_num_predecessors(block) > 0) {
         bool first = true;
         agx_foreach_predecessor(block, pred) {
            if (block->loop_header && (*pred)->index >= b)
               continue;
            const BITSET_WORD *po = avail_out + (size_t)(*pred)->index * words;
            if (first) {
               memcpy(av_in, po, words * sizeof(BITSET_WORD));
               first = false;
            } else {
               for (unsigned w = 0; w < words; ++w)
                  av_in[w] &= po[w];
            }
         }
      }

      for (unsigned w = 0; w < words; ++w)
         av_out[w] = (av_in[w] & ~k[w]) | ga[w];

      unsigned nsucc = agx_num_successors(block);
      bool can_hoist_here = nsucc >= 2;
      agx_block *preheader_succ = NULL;
      if (nsucc == 1) {
         agx_foreach_successor(block, succ) {
            if (succ->loop_header && succ->index > b) {
               unsigned fwd_preds = 0;
               agx_foreach_predecessor(succ, spred) {
                  if ((*spred)->index < succ->index)
                     fwd_preds++;
               }
               if (fwd_preds == 1) {
                  can_hoist_here = true;
                  preheader_succ = succ;
               }
            }
         }
      }
      agx_foreach_successor(block, succ) {
         if (succ->index <= b)
            can_hoist_here = false;
      }
      if (!can_hoist_here)
         continue;

      const BITSET_WORD *ao = antic_out + (size_t)b * words;
      bool any_cand = false;
      for (unsigned w = 0; w < words; ++w) {
         tmp[w] = ao[w] & ~av_out[w];
         if (tmp[w])
            any_cand = true;
      }
      if (!any_cand)
         continue;

      struct spill_block *sb = &blocks[b];
      for (unsigned i = 0; i < sb->nW_exit; ++i) {
         unsigned v = sb->W_exit[i];
         if (v < n && ssa_to_cand[v] != UINT32_MAX)
            BITSET_SET(w_exit, ssa_to_cand[v]);
      }

      /* For a unique loop preheader (nsucc == 1), insert_coupling_code() has
       * already appended any edge reloads for W_entry(succ) \ W_exit(block) at
       * agx_after_block_logical(block). Require v to also be in W_entry(succ)
       * so placing m[v] = mov v after those reloads cannot extend v's live
       * range across them and exceed the k-register budget. */
      struct spill_block *succ_sb =
         preheader_succ ? &blocks[preheader_succ->index] : NULL;
      if (succ_sb) {
         for (unsigned i = 0; i < succ_sb->nW_entry; ++i) {
            unsigned v = succ_sb->W_entry[i];
            if (v < n && ssa_to_cand[v] != UINT32_MAX)
               BITSET_SET(w_succ_entry, ssa_to_cand[v]);
         }
      }

      agx_builder bld = agx_init_builder(ctx, agx_after_block_logical(block));
      int c;
      BITSET_FOREACH_SET(c, tmp, num_cands) {
         if (!BITSET_TEST(w_exit, c))
            continue;
         if (succ_sb && !BITSET_TEST(w_succ_entry, c))
            continue;
         unsigned v = cand_to_ssa[c];
         agx_index idx = agx_get_index(v, sizes[v]);
         idx.channels_m1 = channels[v] - 1;
         agx_mov_to(&bld, agx_index_as_mem(idx, n), idx);
         BITSET_SET(av_out, c);
         BITSET_SET(ga, c);
         hoisted_any = true;
      }

      for (unsigned i = 0; i < sb->nW_exit; ++i) {
         unsigned v = sb->W_exit[i];
         if (v < n && ssa_to_cand[v] != UINT32_MAX)
            BITSET_CLEAR(w_exit, ssa_to_cand[v]);
      }
      if (succ_sb) {
         for (unsigned i = 0; i < succ_sb->nW_entry; ++i) {
            unsigned v = succ_sb->W_entry[i];
            if (v < n && ssa_to_cand[v] != UINT32_MAX)
               BITSET_CLEAR(w_succ_entry, ssa_to_cand[v]);
         }
      }
   }

   if (!hoisted_any) {
      ralloc_free(tmpctx);
      return;
   }

   /* Recompute exact availability and delete all redundant m[v] = mov v. */
   compute_spill_availability(ctx, idx_to_blk, gen_any, kill, avail_in,
                              avail_out, nb, words);

   agx_foreach_block(ctx, block) {
      unsigned b = block->index;
      const BITSET_WORD *av_in = avail_in + (size_t)b * words;
      const BITSET_WORD *k = kill + (size_t)b * words;
      for (unsigned w = 0; w < words; ++w)
         tmp[w] = av_in[w] & ~k[w];

      agx_foreach_instr_in_block_safe(block, I) {
         if (!is_direct_spill_mov(I, n))
            continue;
         unsigned c = ssa_to_cand[I->src[0].value];
         if (BITSET_TEST(tmp, c))
            agx_remove_instruction(I);
         else
            BITSET_SET(tmp, c);
      }
   }

   ralloc_free(tmpctx);
}

static unsigned
instr_min_spill_k(const agx_context *ctx, const agx_instr *I,
                  const uint8_t *widths)
{
   if (I->op == AGX_OPCODE_PHI)
      return 0;

   unsigned src_size = 0;
   agx_foreach_ssa_src(I, s) {
      if (I->src[s].memory)
         continue;
      unsigned v = I->src[s].value;
      bool dup = false;
      for (unsigned prev = 0; prev < s; ++prev) {
         if (I->src[prev].type == AGX_INDEX_NORMAL && !I->src[prev].memory &&
             I->src[prev].value == v) {
            dup = true;
            break;
         }
      }
      if (!dup)
         src_size += widths[v];
   }

   unsigned dest_size = 0;
   agx_foreach_ssa_dest(I, d) {
      if (!I->dest[d].memory)
         dest_size += widths[I->dest[d].value];
   }
   if (ctx->key && agx_trial_coalesces_split(ctx, I) &&
       I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory)
      dest_size -= MIN2(dest_size, widths[I->src[0].value]);

   return src_size + dest_size;
}

unsigned
agx_spill_min_registers(const agx_context *ctx)
{
   uint8_t stack_widths[1024];
   uint8_t *widths =
      ctx->alloc <= 1024 ? stack_widths : calloc(ctx->alloc, sizeof(uint8_t));
   if (ctx->alloc <= 1024)
      memset(widths, 0, ctx->alloc * sizeof(uint8_t));

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;
         assert(v < ctx->alloc);
         widths[v] = util_next_power_of_two(agx_index_size_16(I->dest[d]));
      }
   }

   unsigned max_k = 0;
   agx_foreach_instr_global(ctx, I) {
      max_k = MAX2(max_k, instr_min_spill_k(ctx, I, widths));
   }

   if (widths != stack_widths)
      free(widths);

   return max_k + MAX2(agx_reserved_registers(ctx), 8);
}

void
agx_spill(agx_context *ctx, unsigned k, bool remat_only)
{
   /* Spilling needs extra registers for memory-memory swaps, plus enough
    * register budget to hold every instruction's simultaneous late-kill
    * sources and destinations without evicting an operand of the current
    * instruction. Rematerializing inserts no swaps, but must still leave room
    * for the registers RA reserves at the bottom of the file, which is four
    * for an AGX3 divergent shuffle.
    */
   const unsigned reserved = remat_only ? MAX2(agx_reserved_registers(ctx), 2)
                                        : MAX2(agx_reserved_registers(ctx), 8);
   if (!remat_only && k < agx_spill_min_registers(ctx)) {
      ctx->ra_failed = true;
      return;
   }
   k = k > reserved ? k - reserved : 0;

   ctx->uniforms_written = agx_has_uniform_store(ctx);
   void *memctx = ralloc_context(NULL);

   uint8_t *channels = rzalloc_array(memctx, uint8_t, ctx->alloc);
   dist_t *next_uses = rzalloc_array(memctx, dist_t, ctx->alloc);
   enum agx_size *sizes = rzalloc_array(memctx, enum agx_size, ctx->alloc);
   agx_instr **remat = rzalloc_array(memctx, agx_instr *, ctx->alloc);
   agx_instr **uniform_vec = rzalloc_array(memctx, agx_instr *, ctx->alloc);
   agx_instr **repeat = rzalloc_array(memctx, agx_instr *, ctx->alloc);
   uint8_t *repeat_comp = rzalloc_array(memctx, uint8_t, ctx->alloc);
   uint32_t *last_use_blk = rzalloc_array(memctx, uint32_t, ctx->alloc);
   uint32_t *def_blk = ralloc_array(memctx, uint32_t, ctx->alloc);
   memset(def_blk, 0xff, ctx->alloc * sizeof(*def_blk));
   BITSET_WORD *preloaded =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_PRELOAD && I->dest[0].type == AGX_INDEX_NORMAL) {
         BITSET_SET(preloaded, I->dest[0].value);
      } else if (I->op == AGX_OPCODE_SPLIT &&
                 I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
                 BITSET_TEST(preloaded, I->src[0].value)) {
         /* Killed splits reuse their source registers in place during RA
          * (agx_register_allocate.c), so components split from a preload
          * (including chained splits) can still occupy the reserved
          * parallel-copy scratch prefix r2..r7. */
         agx_foreach_ssa_dest(I, d) {
            if (!I->dest[d].memory)
               BITSET_SET(preloaded, I->dest[d].value);
         }
      }

      if (can_remat(ctx, I))
         remat[I->dest[0].value] = I;

      if (is_uniform_mov(I) && agx_channels(I->dest[0]) > 1)
         uniform_vec[I->dest[0].value] = I;
      else if (I->op == AGX_OPCODE_SPLIT &&
               I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
               uniform_vec[I->src[0].value])
         record_uniform_split(ctx, memctx, I, uniform_vec[I->src[0].value], remat);

      /* Definitions precede uses in block order, so a split of a load sees
       * the load first.
       */
      if (can_remat_load(ctx, I) || can_repeat_alu(ctx, I) || can_repeat_collect(ctx, I)) {
         repeat[I->dest[0].value] = I;
      } else if (can_repeat_split(ctx, I)) {
         const bool is_load_split =
            repeat[I->src[0].value] &&
            repeat[I->src[0].value]->op == AGX_OPCODE_DEVICE_LOAD &&
            repeat[I->src[0].value]->dest[0].value == I->src[0].value;
         agx_foreach_ssa_dest(I, d) {
            if (is_load_split && I->dest[d].size == I->src[0].size &&
                agx_channels(I->dest[d]) == 1) {
               repeat[I->dest[d].value] = repeat[I->src[0].value];
               repeat_comp[I->dest[d].value] = d;
            } else if (!I->dest[d].memory && agx_channels(I->dest[d]) == 1 &&
                       !remat[I->dest[d].value] &&
                       (remat[I->src[0].value] || repeat[I->src[0].value])) {
               repeat[I->dest[d].value] = I;
               repeat_comp[I->dest[d].value] = d;
            }
         }
      }

      /* Measure vectors */
      agx_foreach_ssa_dest(I, d) {
         assert(sizes[I->dest[d].value] == 0 && "broken SSA");
         assert(channels[I->dest[d].value] == 0 && "broken SSA");

         sizes[I->dest[d].value] = I->dest[d].size;
         channels[I->dest[d].value] = agx_channels(I->dest[d]);
      }
   }

   struct spill_block *blocks =
      rzalloc_array(memctx, struct spill_block, ctx->num_blocks);

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value < ctx->alloc)
               def_blk[I->dest[d].value] = block->index;
         }
         agx_foreach_ssa_src(I, src) {
            unsigned v = I->src[src].value;
            if (v < ctx->alloc)
               last_use_blk[v] = MAX2(last_use_blk[v], (uint32_t)block->index);
         }
      }
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, lv) {
         if (lv < ctx->alloc)
            last_use_blk[lv] = MAX2(last_use_blk[lv], (uint32_t)block->index);
      }
   }

   /* Step 1. Compute global next-use distances */
   global_next_use_distances(ctx, memctx, blocks);
   validate_next_use_info(ctx, blocks);

   /* Reserve a memory variable for every regular variable */
   unsigned n = ctx->alloc;
   ctx->alloc *= 2;

   BITSET_WORD *W = ralloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *S = ralloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   dist_t *local_nu = ralloc_array(memctx, dist_t, n);
   memset(local_nu, 0xff, n * sizeof(dist_t));
   unsigned *freq = rzalloc_array(memctx, unsigned, n);
   unsigned *sfreq = !remat_only ? rzalloc_array(memctx, unsigned, n) : NULL;
   struct candidate *candidates = ralloc_array(memctx, struct candidate, n);

   bool has_loop = false;
   agx_foreach_block(ctx, block)
      has_loop |= block->loop_header;

   BITSET_WORD *hdr_keep =
      (!remat_only && has_loop) ? rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n)) : NULL;
   BITSET_WORD *be_surv =
      (!remat_only && has_loop) ? rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n)) : NULL;
   BITSET_WORD *hdr_phis =
      (!remat_only && has_loop) ? rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n)) : NULL;

   /* On AGX3, prefer evicting source-free repeatable device_loads ahead of
    * values that must spill to scratch. Skip vertex shaders (whose no-preamble
    * path relies on spills to trigger preamble retry) and optional looped
    * sampled-compute caps (which fall back to 0 spills when capped spills are
    * excessive).
    */
   const bool allow_repeat_load_evict =
      ctx->key && agx_isa_is_agx3(ctx->key->dev.encoding) && !remat_only &&
      ctx->stage != MESA_SHADER_VERTEX &&
      (!ctx->sampled_cap_applied || !has_loop);

   agx_foreach_block(ctx, block) {
      bool use_hdr_keep = false;
      if (hdr_keep && block->loop_header) {
         unsigned last = block->index;
         bool has_backedge = false;
         agx_foreach_predecessor(block, P) {
            if ((*P)->index >= block->index) {
               has_backedge = true;
               last = MAX2(last, (*P)->index);
            }
         }

         /* Dry-run the loop body without mutating IR to see which values in
          * W_entry(header) actually survive to at least one backedge. Values
          * evicted before every backedge would otherwise be reloaded on every
          * iteration's backedge even if they are only used conditionally or
          * evicted again before reuse.
          */
         if (has_backedge) {
            agx_foreach_block_from(ctx, block, b2) {
               if (b2->index > last)
                  break;
               blocks[b2->index].nW_entry = 0;
               blocks[b2->index].nW_exit = 0;
               blocks[b2->index].nS_entry = 0;
               blocks[b2->index].nS_exit = 0;
               memset(W, 0, BITSET_BYTES(n));
               memset(S, 0, BITSET_BYTES(n));
               struct spill_ctx dctx = {
                  .memctx = memctx,
                  .shader = ctx,
                  .n = n,
                  .channels = channels,
                  .size = sizes,
                  .remat = remat,
                  .repeat = repeat,
                  .repeat_comp = repeat_comp,
                  .last_use_blk = last_use_blk,
                  .local_nu = local_nu,
                  .freq = freq,
                  .sfreq = sfreq,
                  .candidates = candidates,
                  .block = b2,
                  .blocks = blocks,
                  .k = k,
                  .W = W,
                  .S = S,
                  .spill_base = n,
                  .remat_only = remat_only,
                  .allow_repeat_load_evict = allow_repeat_load_evict,
                  .dry_run = true,
               };
               compute_w_entry(&dctx);
               compute_s_entry(&dctx);
               dctx.next_uses = next_uses;
               min_algorithm(&dctx);
            }

            memset(hdr_keep, 0, BITSET_BYTES(n));
            memset(be_surv, 0, BITSET_BYTES(n));
            memset(hdr_phis, 0, BITSET_BYTES(n));
            agx_foreach_phi_in_block(block, phi) {
               if (phi->dest[0].value < n)
                  BITSET_SET(hdr_phis, phi->dest[0].value);
            }
            agx_foreach_predecessor(block, P) {
               if ((*P)->index >= block->index) {
                  struct spill_block *psp = &blocks[(*P)->index];
                  for (unsigned wi = 0; wi < psp->nW_exit; ++wi)
                     BITSET_SET(be_surv, psp->W_exit[wi]);
               }
            }

            struct spill_block *hsb = &blocks[block->index];
            for (unsigned wi = 0; wi < hsb->nW_entry; ++wi) {
               unsigned v = hsb->W_entry[wi];
               if (BITSET_TEST(be_surv, v) || BITSET_TEST(hdr_phis, v) ||
                   remat[v]) {
                  BITSET_SET(hdr_keep, v);
               } else {
                  use_hdr_keep = true;
               }
            }

            agx_foreach_block_from(ctx, block, b2) {
               if (b2->index > last)
                  break;
               struct spill_block *sb2 = &blocks[b2->index];
               ralloc_free(sb2->S_entry);
               ralloc_free(sb2->S_exit);
               sb2->S_entry = NULL;
               sb2->S_exit = NULL;
               sb2->nW_entry = 0;
               sb2->nW_exit = 0;
               sb2->nS_entry = 0;
               sb2->nS_exit = 0;
            }
         }
      }

      memset(W, 0, BITSET_BYTES(n));
      memset(S, 0, BITSET_BYTES(n));

      struct spill_ctx sctx = {
         .memctx = memctx,
         .shader = ctx,
         .n = n,
         .channels = channels,
         .size = sizes,
         .remat = remat,
         .repeat = repeat,
         .repeat_comp = repeat_comp,
         .last_use_blk = last_use_blk,
         .next_uses = NULL,
         .local_nu = local_nu,
         .freq = freq,
         .sfreq = sfreq,
         .candidates = candidates,
         .block = block,
         .blocks = blocks,
         .k = k,
         .W = W,
         .S = S,
         .spill_base = n,
         .remat_only = remat_only,
         .allow_repeat_load_evict = allow_repeat_load_evict,
         .hdr_keep = use_hdr_keep ? hdr_keep : NULL,
      };

      compute_w_entry(&sctx);
      compute_s_entry(&sctx);
      sctx.next_uses = next_uses;
      min_algorithm(&sctx);
   }

   /* Now that all blocks are processed separately, stitch it together */
   memset(W, 0, BITSET_BYTES(n));
   memset(S, 0, BITSET_BYTES(n));
   BITSET_WORD *pred_W = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *pred_S = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *phi_any_dests =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *phi_raw_dests =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *remat_spilled =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *phi_mem_srcs =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));
   BITSET_WORD *edge_live_gpr =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(n));

   agx_foreach_block(ctx, block) {
      struct spill_ctx sctx = {
         .memctx = memctx,
         .shader = ctx,
         .n = n,
         .channels = channels,
         .size = sizes,
         .remat = remat,
         .repeat = repeat,
         .repeat_comp = repeat_comp,
         .pred_W = pred_W,
         .pred_S = pred_S,
         .phi_any_dests = phi_any_dests,
         .phi_raw_dests = phi_raw_dests,
         .remat_spilled = remat_spilled,
         .preloaded = preloaded,
         .phi_mem_srcs = phi_mem_srcs,
         .edge_live_gpr = edge_live_gpr,
         .block = block,
         .blocks = blocks,
         .k = k,
         .W = W,
         .S = S,
         .spill_base = n,
         .remat_only = remat_only,
      };

      agx_foreach_predecessor(block, pred) {
         /* After spilling phi sources, insert coupling code */
         insert_coupling_code(&sctx, *pred, block);
      }
   }

   if (!remat_only)
      hoist_anticipated_spills(ctx, memctx, blocks, channels, sizes, def_blk,
                               n);

   ralloc_free(memctx);

   /* Spilling breaks SSA, so we need to repair before validating */
   agx_repair_ssa(ctx);
   agx_fold_agx3_spill_constant_phis(ctx);

   /* Remat and constant-PHI folding can leave dead spill stores and dead
    * loop-header PHIs whose backedge reloads are also dead. */
   agx_spill_dce(ctx);
   agx_validate(ctx, "Spilling");

   /* Remat can introduce dead code. When every reload of a spilled split
    * component repeats its device load, the spill store is dead, and with it
    * the only read of that split destination. The spiller stopped counting
    * the component at the store, but RA counts an unread destination until
    * the end of its block, so null unread destinations as the partial DCE
    * ahead of RA does, or the program can exceed the spill budget.
    */
   agx_dce(ctx, true);

   /* Any memory value that survives spilling is a stack slot: RA must keep
    * its parallel-copy scratch registers to lower memory copies after
    * allocation, and a remat-only pass that left one behind has spilled to
    * scratch. record_spill() sets both flags at each store this pass inserts
    * (cdfdf3baf3c added the phi-edge ones), so this normally changes nothing;
    * it makes the RA contract follow the program itself, not the bookkeeping
    * of every path that can create a memory value. That is generic register
    * allocation logic, so it holds on every generation.
    */
   bool memory = false;
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         memory |= I->dest[d].memory;
      agx_foreach_ssa_src(I, s)
         memory |= I->src[s].memory;
   }

   if (memory) {
      if (!ctx->key->has_scratch)
         ctx->ra_failed = true;
      ctx->has_spill_pcopy_reserved = true;
      ctx->remat_fallback_spilled |= remat_only;
   }
}
