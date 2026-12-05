/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "agx3_copy_core.h"
#include "agx_compiler.h"

/*
 * Loop-invariant motion of late-materialized operands.
 *
 * Backend lowerings after NIR's loop-invariant code motion create operands
 * per use: immediates the consuming instruction cannot encode become mov_imm
 * (agx_lower_agx3_immediates) and uniforms it cannot read in place become a
 * mov from the uniform (agx_lower_uniform_sources), both right before the
 * consumer. Inside a loop they then run every iteration.
 *
 * Register allocation calls this when the program fits its register budget
 * without spilling. It hoists the operands to the loop's preheader and merges
 * equal ones. A hoisted value is live through the whole loop, so a loop keeps
 * its hoisting only if register demand, measured as allocation measures it,
 * stays within max_demand, the demand allocation measured before: it then
 * assigns registers within the same occupancy step and has nothing to spill
 * or rematerialize back into the loop. Demand counts registers, not where
 * they are, so the loop must also leave room in the file_regs registers
 * allocation assigns from for its widest value: in a full file, a value live
 * through the loop sits where a vector needs to go, and allocation copies it
 * out of the way and back in every iteration.
 */

struct licm_loop {
   unsigned header, latch;
};

/* Where an instruction was: after `prev` in `block`, or first if NULL. */
struct licm_move {
   agx_instr *I;
   agx_block *block;
   agx_instr *prev;
   bool hoisted;
};

struct licm_rewrite {
   agx_instr *I;
   unsigned s;
   agx_index old;
};

struct licm_cand {
   agx_instr *I;
   agx_block *block;
};

struct licm_group {
   unsigned first;
   unsigned count;
   unsigned live_halves;
   struct licm_cand *items;
   unsigned nr_items;
   unsigned cap_items;
};

/* Whether I reads its sources as ordinary ALU operands. Vector construction
 * and phis want a value in a particular register, as do memory, texture and
 * export operands: defined right before such a use, allocation places the
 * value there directly, while a value live through the loop would need a copy
 * there every iteration. */
static bool
plain_use(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_COLLECT:
   case AGX_OPCODE_SPLIT:
   case AGX_OPCODE_PHI:
   case AGX_OPCODE_EXPORT:
      return false;
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_ELSE_FCMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
   case AGX_OPCODE_BREAK_IF_ICMP:
      return true;
   default:
      return agx_opcodes_info[I->op].schedule_class == AGX_SCHEDULE_CLASS_NONE;
   }
}

/* M5 unpacked 2D/3D scalar LOD/bias samples require their half-float source to
 * be discarded at the sample (agx3_pack_binary.c). Hoisting a loop-local copy
 * into the preheader makes it live across the back-edge and strips discard. */
static bool
m5_unpacked_scalar_lod(const agx_context *ctx, const agx_instr *I)
{
   return ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          !agx_is_g18g(&ctx->key->dev) &&
          I->op == AGX_OPCODE_TEXTURE_SAMPLE && !I->memory_is_packed &&
          (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_3D) &&
          (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS) &&
          I->src[1].type == AGX_INDEX_NORMAL &&
          I->src[1].size == AGX_SIZE_16;
}

static bool
hoistable(const agx_context *ctx, const agx_instr *I, const BITSET_WORD *pinned,
          const struct licm_loop *loop, const unsigned *def_block_idx)
{
   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory || BITSET_TEST(pinned, I->dest[0].value))
      return false;

   if (I->op == AGX_OPCODE_MOV_IMM)
      return true;

   /* A uniform is constant through the program unless the program writes
    * uniforms itself. */
   if (I->op == AGX_OPCODE_MOV && I->nr_srcs == 1 &&
       I->src[0].type == AGX_INDEX_UNIFORM && !I->src[0].memory &&
       !ctx->uniforms_written)
      return true;

   /* PACK_SAMPLER_LOD_AGX3 is pure and side-effect-free, and its packed 32-bit
    * destination has no discard constraint on consumers. Hoist it once its
    * single SSA source is defined before the loop. */
   if (I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 && I->nr_srcs == 1 &&
       I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
       !I->src[0].abs && !I->src[0].neg && !I->saturate &&
       I->src[0].value < ctx->alloc &&
       def_block_idx[I->src[0].value] < loop->header)
      return true;

   return false;
}

/* Compare two hoistable instructions for merging. PACK_SAMPLER_LOD_AGX3 reads
 * an SSA source whose liveness/cache hints (kill/cache/discard) can differ
 * across branches of a loop; ignore those hints when grouping. */
static bool
licm_instrs_equal(const agx_instr *a, const agx_instr *b)
{
   if (a->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 &&
       b->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3) {
      return a->nr_dests == 1 && b->nr_dests == 1 && a->nr_srcs == 1 &&
             b->nr_srcs == 1 && a->dest[0].type == b->dest[0].type &&
             a->dest[0].size == b->dest[0].size &&
             a->dest[0].channels_m1 == b->dest[0].channels_m1 &&
             agx_is_equiv(a->src[0], b->src[0]) &&
             a->src[0].size == b->src[0].size &&
             a->src[0].channels_m1 == b->src[0].channels_m1 &&
             a->src[0].memory == b->src[0].memory &&
             a->src[0].abs == b->src[0].abs && a->src[0].neg == b->src[0].neg &&
             a->saturate == b->saturate;
   }

   return agx_instrs_equal_for_cse(a, b);
}

static int
cmp_loop_size(const void *a, const void *b)
{
   const struct licm_loop *x = a, *y = b;
   const unsigned sx = x->latch - x->header, sy = y->latch - y->header;
   return sx < sy ? -1 : sx > sy ? 1 : (int)x->header - (int)y->header;
}

enum ssa_bank_flags {
   SSA_BANK_LOW_GPR = 1 << 0,
   SSA_BANK_TEX_GPR = 1 << 1,
   SSA_BANK_HIGH_GPR = 1 << 2,
};

static void
cap_ssa_limit(uint16_t *limits, uint8_t *flags, unsigned alloc, agx_index idx,
              unsigned lim, uint8_t flag, bool *any)
{
   if (idx.type == AGX_INDEX_NORMAL && !idx.memory && idx.value < alloc) {
      if (flags && flag)
         flags[idx.value] |= flag;
      if (lim < limits[idx.value]) {
         limits[idx.value] = (uint16_t)lim;
         *any = true;
      }
   }
}

static void
cap_ssa_with_split(uint16_t *limits, uint8_t *flags,
                   const unsigned *split_source, unsigned alloc, agx_index idx,
                   unsigned lim, uint8_t flag, bool *any)
{
   cap_ssa_limit(limits, flags, alloc, idx, lim, flag, any);
   if (split_source && idx.type == AGX_INDEX_NORMAL && !idx.memory &&
       idx.value < alloc && split_source[idx.value]) {
      unsigned sv = split_source[idx.value] - 1;
      if (flags && flag)
         flags[sv] |= flag;
      if (lim < limits[sv]) {
         limits[sv] = (uint16_t)lim;
         *any = true;
      }
   }
}

static bool
phi_reads_uniform(const agx_instr *I)
{
   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_UNIFORM)
         return true;
   }
   return false;
}

/* Compute per-SSA upper GPR bank limits and high_gpr floor flags mirroring
 * dest_limit(), dest_minimum(), and the low/texture/log2 constraints in
 * agx_register_allocate.c. Returns true if any SSA value has a bank limit. */
static bool
compute_ssa_bank_limits(const agx_context *ctx, uint16_t *limits,
                        uint8_t *flags, const uint8_t *widths, unsigned alloc)
{
   for (unsigned i = 0; i < alloc; ++i) {
      limits[i] = UINT16_MAX;
      flags[i] = 0;
   }

   if (!ctx->key || !agx_isa_is_agx3(ctx->key->dev.encoding) || !alloc)
      return false;

   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   const bool is_agx3b = enc == AGX_ISA_ENCODING_AGX3B;
   const bool is_agx3c = enc == AGX_ISA_ENCODING_AGX3C;
   const bool is_g18g = agx_is_g18g(&ctx->key->dev);
   const unsigned tex_limit = is_g18g ? 64u : 128u;
   const unsigned tile_limit =
      is_agx3b ? agx3_tile_store_bank((agx_context *)ctx) : UINT16_MAX;

   unsigned stack_split[1024];
   unsigned *split_source =
      alloc <= 1024 ? stack_split : calloc(alloc, sizeof(*split_source));
   if (alloc <= 1024)
      memset(split_source, 0, alloc * sizeof(*split_source));

   bool any = false;
   agx_foreach_instr_global(ctx, I) {
      if (split_source && I->op == AGX_OPCODE_SPLIT &&
          I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
          I->src[0].value < alloc) {
         agx_foreach_ssa_dest(I, d) {
            if (!I->dest[d].memory && I->dest[d].value < alloc)
               split_source[I->dest[d].value] = I->src[0].value + 1;
         }
      }

      if ((is_agx3b &&
           (I->op == AGX_OPCODE_SINC_AGX3 ||
            I->op == AGX_OPCODE_BITTEST_SELECT_AGX3 ||
            (I->op == AGX_OPCODE_TRUNC && I->nr_dests == 1 &&
             I->dest[0].size == AGX_SIZE_32) ||
            I->op == AGX_OPCODE_DFDX || I->op == AGX_OPCODE_DFDY)) ||
          (is_agx3c && I->op == AGX_OPCODE_SINC_AGX3)) {
         agx_foreach_ssa_src(I, s)
            cap_ssa_with_split(limits, flags, split_source, alloc, I->src[s],
                               tex_limit, SSA_BANK_TEX_GPR, &any);
         agx_foreach_ssa_dest(I, d)
            cap_ssa_limit(limits, flags, alloc, I->dest[d], tex_limit,
                          SSA_BANK_TEX_GPR, &any);
      }

      if (is_agx3b && I->op == AGX_OPCODE_ST_TILE &&
          I->src[0].type == AGX_INDEX_NORMAL)
         cap_ssa_with_split(limits, flags, split_source, alloc, I->src[0],
                            tile_limit, SSA_BANK_LOW_GPR, &any);

      if ((is_agx3b || is_agx3c) && agx_is_texture_publication(I)) {
         bool wide_scalar = is_agx3c && ctx->stage == MESA_SHADER_FRAGMENT &&
                            I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 &&
                            I->nr_srcs == 3 && !agx_is_null(I->src[2]);
         for (unsigned s = 0; s < I->nr_srcs && wide_scalar; ++s)
            wide_scalar &= !agx_is_null(I->src[s]) &&
                           I->src[s].size == AGX_SIZE_32;
         if (!wide_scalar) {
            agx_foreach_ssa_src(I, s)
               cap_ssa_limit(limits, flags, alloc, I->src[s], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
         }
      }

      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD) {
         if ((is_agx3b || is_g18g) && I->nr_dests >= 1)
            cap_ssa_limit(limits, flags, alloc, I->dest[0], 128u, 0, &any);
         if (is_g18g && I->nr_srcs >= 1)
            cap_ssa_limit(limits, flags, alloc, I->src[0], 64u,
                          SSA_BANK_TEX_GPR, &any);
         if (is_agx3b || is_agx3c) {
            if (I->nr_srcs >= 1 && (!I->agx3_split_coords || is_agx3b))
               cap_ssa_limit(limits, flags, alloc, I->src[0], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->agx3_cube_scalar_coords) {
               for (unsigned s = 6; s < 8 && s < I->nr_srcs; ++s)
                  cap_ssa_limit(limits, flags, alloc, I->src[s], tex_limit,
                                SSA_BANK_TEX_GPR, &any);
            }
            if (I->agx3_split_coords && is_agx3b && I->nr_srcs > 6)
               cap_ssa_limit(limits, flags, alloc, I->src[6], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->agx3_split_coords && I->nr_srcs > 7)
               cap_ssa_limit(limits, flags, alloc, I->src[7], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->nr_srcs > 1 &&
                (is_agx3c ||
                 (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                  (I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
                   I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN ||
                   I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN ||
                   I->dim == AGX_DIM_CUBE ||
                   I->dim == AGX_DIM_CUBE_ARRAY))))
               cap_ssa_limit(limits, flags, alloc, I->src[1], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->shadow &&
                I->nr_srcs > 5)
               cap_ssa_limit(limits, flags, alloc, I->src[5], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                I->dim == AGX_DIM_CUBE_ARRAY && I->nr_srcs == 7)
               cap_ssa_limit(limits, flags, alloc, I->src[6], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
         }
      }

      if (is_agx3c && I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 &&
          I->nr_srcs >= 1)
         cap_ssa_limit(limits, flags, alloc, I->src[0], tex_limit,
                       SSA_BANK_TEX_GPR, &any);

      if ((is_agx3b || is_agx3c) && I->op == AGX_OPCODE_IMAGE_WRITE) {
         for (unsigned s = 0; s < I->nr_srcs; ++s) {
            if (s == 0 || s == 1 || s == 4)
               cap_ssa_limit(limits, flags, alloc, I->src[s], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
         }
      }

      if ((is_agx3b || is_g18g) && I->op == AGX_OPCODE_MOV &&
          I->nr_dests >= 1 && I->nr_srcs >= 1 &&
          I->src[0].type == AGX_INDEX_UNIFORM)
         cap_ssa_limit(limits, flags, alloc, I->dest[0],
                       AGX3_COPY_REG16_DEST_HALVES, 0, &any);

      if (I->op == AGX_OPCODE_PHI && I->nr_dests >= 1 && phi_reads_uniform(I) &&
          (is_g18g || (is_agx3b && I->dest[0].size == AGX_SIZE_16)))
         cap_ssa_limit(limits, flags, alloc, I->dest[0],
                       AGX3_COPY_REG16_DEST_HALVES, 0, &any);

      if (is_agx3b && I->op == AGX_OPCODE_LOG2) {
         if (I->nr_dests >= 1)
            cap_ssa_limit(limits, flags, alloc, I->dest[0], 192u, 0, &any);
         if (I->nr_srcs >= 1)
            cap_ssa_limit(limits, flags, alloc, I->src[0], 192u, 0, &any);
      }

      if (is_agx3b && I->op == AGX_OPCODE_CONVERT && I->nr_dests == 1 &&
          I->nr_srcs == 2 && I->src[0].type == AGX_INDEX_IMMEDIATE &&
          I->src[1].size == AGX_SIZE_16 &&
          (I->src[0].value == AGX_CONVERT_U8_TO_F ||
           I->src[0].value == AGX_CONVERT_S8_TO_F ||
           (I->dest[0].size == AGX_SIZE_16 &&
            (I->src[0].value == AGX_CONVERT_U16_TO_F ||
             I->src[0].value == AGX_CONVERT_S16_TO_F)))) {
         cap_ssa_limit(limits, flags, alloc, I->dest[0], 192u, 0, &any);
         cap_ssa_with_split(limits, flags, split_source, alloc, I->src[1], 192u,
                            0, &any);
      }
   }

   /* Propagate bank limits and low/texture flags across phi webs (matching
    * union-find in RA). */
   if (any) {
      bool changed = true;
      while (changed) {
         changed = false;
         agx_foreach_block(ctx, block) {
            agx_foreach_phi_in_block(block, I) {
               if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
                   I->dest[0].memory || I->dest[0].value >= alloc)
                  continue;
               unsigned dv = I->dest[0].value;
               uint16_t lim = limits[dv];
               uint8_t fl = flags[dv];
               agx_foreach_ssa_src(I, s) {
                  if (!I->src[s].memory && I->src[s].value < alloc) {
                     lim = MIN2(lim, limits[I->src[s].value]);
                     fl |= flags[I->src[s].value];
                  }
               }
               if (lim == UINT16_MAX && !fl)
                  continue;
               if (lim < limits[dv] || fl != flags[dv]) {
                  limits[dv] = lim;
                  flags[dv] = fl;
                  changed = true;
               }
               agx_foreach_ssa_src(I, s) {
                  if (!I->src[s].memory && I->src[s].value < alloc) {
                     unsigned sv = I->src[s].value;
                     if (lim < limits[sv] || fl != flags[sv]) {
                        limits[sv] = lim;
                        flags[sv] = fl;
                        changed = true;
                     }
                  }
               }
            }
         }
      }

      /* Ordered AGX3 MRT shaders with >= 16 tile-store halves place non-tile
       * texture_gpr values above half 16 (agx_register_allocate.c high_gpr). */
      if (ctx->agx3_mrt_tile_ops_ordered) {
         unsigned tile_halfs = 0;
         for (unsigned v = 0; v < alloc; ++v) {
            if (flags[v] & SSA_BANK_LOW_GPR)
               tile_halfs += widths[v];
         }
         if (tile_halfs >= 16u) {
            for (unsigned v = 0; v < alloc; ++v) {
               if ((flags[v] & SSA_BANK_TEX_GPR) &&
                   !(flags[v] & SSA_BANK_LOW_GPR))
                  flags[v] |= SSA_BANK_HIGH_GPR;
            }
         }
      }
   }

   if (split_source != stack_split)
      free(split_source);
   return any;
}

static unsigned
bank_demand_in_block(const agx_block *block, const uint16_t *ssa_limit,
                     const uint8_t *ssa_flags, const uint8_t *widths,
                     unsigned alloc, unsigned floor, unsigned filter_cap,
                     uint8_t required_flag, unsigned *out_width)
{
   unsigned demand = floor;
   unsigned block_max = 0;
   unsigned max_w = 0;

   U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
      if (i < alloc && ssa_limit[i] <= filter_cap &&
          (!required_flag || (ssa_flags[i] & required_flag)) && widths[i]) {
         demand += widths[i];
         max_w = MAX2(max_w, widths[i]);
      }
   }
   block_max = MAX2(block_max, demand);

   unsigned late_kill = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_PHI)
         continue;

      demand -= late_kill;
      late_kill = 0;

      agx_foreach_src(I, s) {
         if (!I->src[s].kill || I->src[s].type != AGX_INDEX_NORMAL ||
             I->src[s].memory || I->src[s].value >= alloc)
            continue;
         unsigned v = I->src[s].value;
         if (ssa_limit[v] > filter_cap ||
             (required_flag && !(ssa_flags[v] & required_flag)))
            continue;

         bool skip = false;
         for (unsigned prev = 0; prev < s; ++prev) {
            if (agx_is_equiv(I->src[prev], I->src[s])) {
               skip = true;
               break;
            }
         }
         if (!skip)
            late_kill += widths[v];
      }

      agx_foreach_ssa_dest(I, d) {
         if (I->dest[d].memory || I->dest[d].value >= alloc)
            continue;
         unsigned v = I->dest[d].value;
         if (ssa_limit[v] > filter_cap ||
             (required_flag && !(ssa_flags[v] & required_flag)) || !widths[v])
            continue;

         unsigned real_w = widths[v];
         unsigned pot_w = util_next_power_of_two(real_w);
         demand += pot_w;
         late_kill += pot_w - real_w;
         max_w = MAX2(max_w, pot_w);
      }

      block_max = MAX2(block_max, demand);
   }

   *out_width = max_w;
   return block_max;
}

static bool
check_bank_range(agx_block *const *blocks, unsigned nr_blocks,
                 const unsigned *vals, unsigned nr_vals,
                 const struct licm_loop *loop, const agx_block *pre,
                 const uint16_t *ssa_limit, const uint8_t *ssa_flags,
                 const uint8_t *widths, unsigned alloc, unsigned floor,
                 unsigned cap, unsigned filter_cap, uint8_t required_flag)
{
   if (loop) {
      for (unsigned b = loop->header; b <= loop->latch && b < nr_blocks; ++b) {
         if (!blocks[b])
            continue;
         unsigned bw = 0;
         unsigned bd = bank_demand_in_block(blocks[b], ssa_limit, ssa_flags,
                                            widths, alloc, floor, filter_cap,
                                            required_flag, &bw);
         if (bd + bw > cap)
            return false;
      }
      if (pre) {
         unsigned pw = 0;
         unsigned pd = bank_demand_in_block(pre, ssa_limit, ssa_flags, widths,
                                            alloc, floor, filter_cap,
                                            required_flag, &pw);
         if (pd + pw > cap)
            return false;
      }
      return true;
   }

   for (unsigned b = 0; b < nr_blocks; ++b) {
      if (!blocks[b])
         continue;
      bool touches_cap = false;
      for (unsigned vi = 0; vi < nr_vals; ++vi) {
         unsigned v = vals[vi];
         if (v < alloc && ssa_limit[v] <= filter_cap &&
             (!required_flag || (ssa_flags[v] & required_flag)) &&
             (u_sparse_bitset_test(&blocks[b]->live_in, v) ||
              u_sparse_bitset_test(&blocks[b]->live_out, v))) {
            touches_cap = true;
            break;
         }
      }
      if (!touches_cap)
         continue;
      unsigned bw = 0;
      unsigned bd = bank_demand_in_block(blocks[b], ssa_limit, ssa_flags,
                                         widths, alloc, floor, filter_cap,
                                         required_flag, &bw);
      if (bd + bw > cap)
         return false;
   }
   return true;
}

/* Verify that extending the live ranges of `vals[0..nr_vals-1]` does not
 * overflow any AGX3 constrained register bank (including RA's 16-half high_gpr
 * floor in ordered MRT shaders). When `loop` is non-NULL (LICM), check the
 * loop blocks and `pre`; otherwise (dominator CSE), check every block where a
 * constrained value is live-in or live-out. */
static bool
ssa_bank_fits(const agx_context *ctx, agx_block *const *blocks,
              unsigned nr_blocks, const unsigned *vals, unsigned nr_vals,
              const struct licm_loop *loop, const agx_block *pre,
              unsigned file_regs)
{
   if (!ctx->key || !agx_isa_is_agx3(ctx->key->dev.encoding) || !ctx->alloc ||
       !nr_vals)
      return true;
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
       !agx_is_g18g(&ctx->key->dev) && !ctx->agx3_mrt_tile_ops_ordered &&
       file_regs <= 128u)
      return true;

   const unsigned alloc = ctx->alloc;
   uint8_t stack_widths[1024];
   uint8_t *widths =
      alloc <= 1024 ? stack_widths : calloc(alloc, sizeof(*widths));
   uint16_t stack_limits[1024];
   uint16_t *ssa_limit =
      alloc <= 1024 ? stack_limits : malloc(alloc * sizeof(*ssa_limit));
   uint8_t stack_flags[1024];
   uint8_t *ssa_flags =
      alloc <= 1024 ? stack_flags : malloc(alloc * sizeof(*ssa_flags));
   if (!widths || !ssa_limit || !ssa_flags) {
      if (widths && widths != stack_widths)
         free(widths);
      if (ssa_limit && ssa_limit != stack_limits)
         free(ssa_limit);
      if (ssa_flags && ssa_flags != stack_flags)
         free(ssa_flags);
      return false;
   }
   if (alloc <= 1024)
      memset(widths, 0, alloc * sizeof(*widths));

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         if (!I->dest[d].memory && I->dest[d].value < alloc) {
            widths[I->dest[d].value] =
               util_next_power_of_two(agx_index_size_16(I->dest[d]));
         }
      }
   }

   bool fits = true;
   if (!compute_ssa_bank_limits(ctx, ssa_limit, ssa_flags, widths, alloc))
      goto out_alloc;

   unsigned min_val_lim = UINT_MAX;
   bool any_high_gpr = false;
   for (unsigned vi = 0; vi < nr_vals; ++vi) {
      unsigned v = vals[vi];
      if (v < alloc) {
         min_val_lim = MIN2(min_val_lim, (unsigned)ssa_limit[v]);
         if (ssa_flags[v] & SSA_BANK_HIGH_GPR)
            any_high_gpr = true;
      }
   }
   if (min_val_lim >= file_regs && !any_high_gpr)
      goto out_alloc;

   /* A value constrained to `min_val_lim` also occupies every enclosing
    * constrained bank [0, cap) with `min_val_lim <= cap < file_regs`. */
   unsigned caps[8];
   unsigned nr_caps = 0;
   for (unsigned v = 0; v < alloc; ++v) {
      unsigned lim = ssa_limit[v];
      if (lim < min_val_lim || lim >= file_regs)
         continue;
      bool seen = false;
      for (unsigned i = 0; i < nr_caps; ++i) {
         if (caps[i] == lim) {
            seen = true;
            break;
         }
      }
      if (!seen && nr_caps < ARRAY_SIZE(caps))
         caps[nr_caps++] = lim;
   }

   const unsigned reserved = agx_reserved_registers(ctx);
   for (unsigned ci = 0; ci < nr_caps && fits; ++ci) {
      fits = check_bank_range(blocks, nr_blocks, vals, nr_vals, loop, pre,
                              ssa_limit, ssa_flags, widths, alloc, reserved,
                              caps[ci], caps[ci], 0);
   }

   /* Ordered AGX3 MRT shaders restrict high_gpr values to [16, cap). Check
    * every enclosing ceiling and the file ceiling itself. */
   if (fits && any_high_gpr) {
      const unsigned hi_floor = MAX2(reserved, 16u);
      for (unsigned ci = 0; ci < nr_caps && fits; ++ci) {
         fits = check_bank_range(blocks, nr_blocks, vals, nr_vals, loop, pre,
                                 ssa_limit, ssa_flags, widths, alloc, hi_floor,
                                 caps[ci], caps[ci], SSA_BANK_HIGH_GPR);
      }
      if (fits) {
         fits = check_bank_range(blocks, nr_blocks, vals, nr_vals, loop, pre,
                                 ssa_limit, ssa_flags, widths, alloc, hi_floor,
                                 file_regs, UINT16_MAX, SSA_BANK_HIGH_GPR);
      }
   }

out_alloc:
   if (ssa_flags != stack_flags)
      free(ssa_flags);
   if (ssa_limit != stack_limits)
      free(ssa_limit);
   if (widths != stack_widths)
      free(widths);
   return fits;
}

static bool
licm_bank_fits(const agx_context *ctx, agx_block *const *blocks,
               unsigned nr_blocks, const struct licm_loop *loop,
               const agx_block *pre, const struct util_dynarray *moves,
               unsigned file_regs)
{
   unsigned stack_vals[64];
   unsigned nr_moves = util_dynarray_num_elements(moves, struct licm_move);
   unsigned *vals =
      nr_moves <= 64 ? stack_vals : malloc(nr_moves * sizeof(*vals));
   if (!vals)
      return false;

   unsigned nr_vals = 0;
   util_dynarray_foreach(moves, const struct licm_move, m) {
      if (m->hoisted)
         vals[nr_vals++] = m->I->dest[0].value;
   }

   bool fits = ssa_bank_fits(ctx, blocks, nr_blocks, vals, nr_vals, loop, pre,
                             file_regs);
   if (vals != stack_vals)
      free(vals);
   return fits;
}

static bool
licm_hoist_fits(agx_context *ctx, agx_block *const *blocks, unsigned nr_blocks,
                const struct licm_loop *loop, const agx_block *pre,
                const struct util_dynarray *moves, unsigned width,
                unsigned max_demand, unsigned file_regs,
                const unsigned *orig_block_demand, unsigned *cur_block_demand)
{
   agx_compute_liveness(ctx);
   if (!ctx->has_spill_pcopy_reserved) {
      const unsigned demand = agx_calc_register_demand(ctx, false);
      if (demand > max_demand || demand + width > file_regs)
         return false;
      return licm_bank_fits(ctx, blocks, nr_blocks, loop, pre, moves,
                            file_regs);
   }

   const unsigned demand = agx_calc_register_demand_per_block(
      ctx, false, cur_block_demand, nr_blocks);
   if (demand > max_demand)
      return false;

   unsigned loop_demand = 0;
   for (unsigned b = loop->header; b <= loop->latch && b < nr_blocks; ++b) {
      if (blocks[b])
         loop_demand = MAX2(loop_demand, cur_block_demand[b]);
   }
   if (loop_demand + width > file_regs)
      return false;

   if (pre->index < nr_blocks &&
       cur_block_demand[pre->index] > orig_block_demand[pre->index] &&
       cur_block_demand[pre->index] + width > file_regs)
      return false;

   return licm_bank_fits(ctx, blocks, nr_blocks, loop, pre, moves, file_regs);
}

static int
cmp_group_priority(const void *a, const void *b)
{
   const struct licm_group *x = a, *y = b;
   if (x->count != y->count)
      return x->count > y->count ? -1 : 1;
   if (x->live_halves != y->live_halves)
      return x->live_halves < y->live_halves ? -1 : 1;
   return x->first < y->first ? -1 : x->first > y->first ? 1 : 0;
}

static void
hoist_group(agx_cursor *cursor, const struct licm_group *g, agx_index *replace,
            struct util_dynarray *moves, struct util_dynarray *merged)
{
   agx_instr *rep = g->items[0].I;

   for (unsigned i = 0; i < g->nr_items; ++i) {
      agx_instr *I = g->items[i].I;
      agx_block *blk = g->items[i].block;
      struct licm_move m = {
         .I = I,
         .block = blk,
         .prev = I->link.prev == &blk->instructions
                    ? NULL
                    : list_entry(I->link.prev, agx_instr, link),
         .hoisted = (i == 0),
      };
      util_dynarray_append(moves, m);
      agx_remove_instruction(I);

      if (i == 0) {
         agx_builder_insert(cursor, I);
      } else {
         replace[I->dest[0].value] = rep->dest[0];
         util_dynarray_append(merged, I->dest[0].value);
      }
   }
}

static void
apply_rewrites(agx_context *ctx, const agx_index *replace,
               const struct util_dynarray *merged,
               struct util_dynarray *rewrites)
{
   if (!util_dynarray_num_elements(merged, unsigned))
      return;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s) {
         agx_index r = replace[I->src[s].value];
         if (r.type != AGX_INDEX_NORMAL)
            continue;

         struct licm_rewrite rw = {I, s, I->src[s]};
         util_dynarray_append(rewrites, rw);
         agx_replace_src(I, s, r);
      }
   }
}

static void
clear_replace(agx_index *replace, struct util_dynarray *merged)
{
   util_dynarray_foreach(merged, unsigned, v)
      replace[*v] = agx_null();
   util_dynarray_clear(merged);
}

static void
free_groups(struct util_dynarray *groups)
{
   util_dynarray_foreach(groups, struct licm_group, g)
      free(g->items);
   util_dynarray_clear(groups);
}

static void
revert(struct util_dynarray *moves, struct util_dynarray *rewrites)
{
   util_dynarray_foreach(rewrites, struct licm_rewrite, r)
      r->I->src[r->s] = r->old;

   /* Each recorded predecessor is one the pass never moved, since any moved
    * before it was already gone: restoring in reverse removal order puts
    * instructions that were adjacent back in their order. */
   util_dynarray_foreach_reverse(moves, struct licm_move, m) {
      /* Hoisted instructions sit in the preheader; merged ones were only
       * removed. */
      if (m->I->link.next)
         list_del(&m->I->link);
      list_add(&m->I->link,
               m->prev ? &m->prev->link : &m->block->instructions);
   }
}

bool
agx_opt_licm(agx_context *ctx, unsigned max_demand, unsigned file_regs)
{
   /* Passes that delete blocks leave gaps in the indices. */
   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);

   agx_block **blocks = calloc(MAX2(nr_blocks, 1), sizeof(*blocks));
   struct licm_loop *loops = calloc(MAX2(nr_blocks, 1), sizeof(*loops));
   unsigned nr_loops = 0;
   bool progress = false;
   if (!blocks || !loops)
      goto out_loops;

   agx_foreach_block(ctx, block)
      blocks[block->index] = block;

   /* In structured control flow a loop spans the source-order interval from
    * its header to its last back edge. */
   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (!succ->loop_header || succ->index > block->index)
            continue;

         unsigned i;
         for (i = 0; i < nr_loops && loops[i].header != succ->index; ++i)
            ;
         if (i == nr_loops)
            loops[nr_loops++] = (struct licm_loop){succ->index, block->index};
         loops[i].latch = MAX2(loops[i].latch, block->index);
      }
   }

   if (!nr_loops)
      goto out_loops;

   /* Innermost first: an operand hoisted out of an inner loop lands in the
    * outer loop's body and is considered again there. */
   qsort(loops, nr_loops, sizeof(*loops), cmp_loop_size);

   agx_index *replace = calloc(MAX2(ctx->alloc, 1), sizeof(*replace));
   unsigned *def_block_idx = malloc(MAX2(ctx->alloc, 1) * sizeof(*def_block_idx));
   BITSET_WORD *pinned = BITSET_CALLOC(MAX2(ctx->alloc, 1));
   unsigned *orig_block_demand =
      ctx->has_spill_pcopy_reserved
         ? calloc(MAX2(nr_blocks, 1), sizeof(*orig_block_demand))
         : NULL;
   unsigned *cur_block_demand =
      ctx->has_spill_pcopy_reserved
         ? calloc(MAX2(nr_blocks, 1), sizeof(*cur_block_demand))
         : NULL;
   if (!replace || !def_block_idx || !pinned ||
       (ctx->has_spill_pcopy_reserved &&
        (!orig_block_demand || !cur_block_demand)))
      goto out_alloc;

   for (unsigned i = 0; i < MAX2(ctx->alloc, 1); ++i)
      def_block_idx[i] = UINT32_MAX;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value < ctx->alloc)
               def_block_idx[I->dest[d].value] = block->index;
         }
      }
   }
   bool liveness_valid = false;
   agx_foreach_instr_global(ctx, I) {
      if (!plain_use(I)) {
         agx_foreach_ssa_src(I, s)
            BITSET_SET(pinned, I->src[s].value);
      } else if (m5_unpacked_scalar_lod(ctx, I)) {
         BITSET_SET(pinned, I->src[1].value);
      }
   }
   struct util_dynarray groups, moves, rewrites, merged;
   util_dynarray_init(&groups, NULL);
   util_dynarray_init(&moves, NULL);
   util_dynarray_init(&rewrites, NULL);
   util_dynarray_init(&merged, NULL);
   unsigned shader_greedy_trials = 0;

   for (unsigned l = 0; l < nr_loops; ++l) {
      const struct licm_loop loop = loops[l];
      agx_block *header = blocks[loop.header];
      if (!header)
         continue;

      /* The one predecessor outside the loop, entering only the loop. */
      agx_block *pre = NULL;
      unsigned outside = 0;
      agx_foreach_predecessor(header, p) {
         if ((*p)->index < loop.header) {
            pre = *p;
            outside++;
         }
      }
      if (outside != 1 || agx_num_successors(pre) != 1)
         continue;

      /* Run up to two passes per loop: pass 0 hoists MOV_IMM, MOV u*, and any
       * PACK_SAMPLER_LOD_AGX3 whose source is already outside the loop; pass 1
       * runs only when pass 0 hoisted something and an unhoisted
       * PACK_SAMPLER_LOD_AGX3 remained, catching packs whose uniform/immediate
       * source moved to the preheader in pass 0. */
      for (unsigned pass = 0; pass < 2; ++pass) {
         free_groups(&groups);
         util_dynarray_clear(&moves);
         util_dynarray_clear(&rewrites);
         util_dynarray_clear(&merged);
         unsigned width = 0;
         unsigned order = 0;
         bool saw_unhoisted_pack = false;

         for (unsigned b = loop.header; b <= loop.latch; ++b) {
            if (!blocks[b])
               continue;

            /* Avoid hoisting outer-loop immediates/uniforms across an enclosed
             * inner loop that does not execute `blocks[b]`: doing so keeps the
             * constant live across every inner-loop iteration while saving at
             * most one execution per outer iteration. */
            bool outside_inner_loop = false;
            for (unsigned k = 0; k < l; ++k) {
               if (loop.header < loops[k].header && loops[k].latch <= loop.latch &&
                   (b < loops[k].header || b > loops[k].latch)) {
                  outside_inner_loop = true;
                  break;
               }
            }

            agx_foreach_instr_in_block(blocks[b], I) {
               agx_foreach_ssa_dest(I, d) {
                  width = MAX2(width, util_next_power_of_two(
                                         agx_index_size_16(I->dest[d])));
               }

               if (outside_inner_loop)
                  continue;

               if (!hoistable(ctx, I, pinned, &loop, def_block_idx)) {
                  if (I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 &&
                      I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
                      !I->dest[0].memory &&
                      !BITSET_TEST(pinned, I->dest[0].value) &&
                      I->nr_srcs == 1 && I->src[0].type == AGX_INDEX_NORMAL &&
                      !I->src[0].memory && !I->src[0].abs && !I->src[0].neg &&
                      !I->saturate)
                     saw_unhoisted_pack = true;
                  continue;
               }

               int same_idx = -1;
               unsigned nr_groups =
                  util_dynarray_num_elements(&groups, struct licm_group);
               for (unsigned gi = 0; gi < nr_groups; ++gi) {
                  struct licm_group *g =
                     util_dynarray_element(&groups, struct licm_group, gi);
                  if (licm_instrs_equal(g->items[0].I, I)) {
                     same_idx = (int)gi;
                     break;
                  }
               }

               if (same_idx < 0) {
                  /* A group always has an item, also when allocation fails. */
                  const unsigned cap = 4;
                  struct licm_group g = {
                     .first = order,
                     .count = 0,
                     .live_halves = agx_index_size_16(I->dest[0]),
                     .items = malloc(cap * sizeof(*g.items)),
                     .cap_items = cap,
                  };
                  if (!g.items)
                     continue;
                  order++;
                  same_idx = (int)nr_groups;
                  util_dynarray_append(&groups, g);
               }

               struct licm_group *g =
                  util_dynarray_element(&groups, struct licm_group, same_idx);
               if (g->nr_items == g->cap_items) {
                  unsigned next_cap = g->cap_items * 2;
                  struct licm_cand *next =
                     realloc(g->items, next_cap * sizeof(*next));
                  if (!next)
                     continue;
                  g->items = next;
                  g->cap_items = next_cap;
               }
               g->items[g->nr_items++] = (struct licm_cand){
                  .I = I,
                  .block = blocks[b],
               };
               g->count++;
            }
         }

         unsigned nr_groups =
            util_dynarray_num_elements(&groups, struct licm_group);
         if (!nr_groups)
            break;

         if (pass == 0 && ctx->has_spill_pcopy_reserved) {
            if (!liveness_valid) {
               agx_compute_liveness(ctx);
               liveness_valid = true;
            }
            agx_calc_register_demand_per_block(ctx, false, orig_block_demand,
                                               nr_blocks);
         }

         /* Fast path: batch-hoist every invariant group in the loop together. */
         bool pass_progress = false;
         agx_cursor cursor = agx_after_block_logical(pre);
         for (unsigned gi = 0; gi < nr_groups; ++gi) {
            struct licm_group *g =
               util_dynarray_element(&groups, struct licm_group, gi);
            hoist_group(&cursor, g, replace, &moves, &merged);
         }
         apply_rewrites(ctx, replace, &merged, &rewrites);

         if (licm_hoist_fits(ctx, blocks, nr_blocks, &loop, pre, &moves, width,
                             max_demand, file_regs, orig_block_demand,
                             cur_block_demand)) {
            liveness_valid = true;
            progress = true;
            pass_progress = true;
            for (unsigned gi = 0; gi < nr_groups; ++gi) {
               struct licm_group *g =
                  util_dynarray_element(&groups, struct licm_group, gi);
               def_block_idx[g->items[0].I->dest[0].value] = pre->index;
            }
            clear_replace(replace, &merged);
         } else {
            revert(&moves, &rewrites);
            liveness_valid = false;
            clear_replace(replace, &merged);

            /* Greedy fallback: when batch hoisting exceeds budget, try hoisting
             * the highest-frequency repeated (count >= 2) groups one by one
             * within the same budget. */
            if (shader_greedy_trials < 64) {
               qsort(groups.data, nr_groups, sizeof(struct licm_group),
                     cmp_group_priority);

               unsigned loop_trials = 0;
               for (unsigned gi = 0;
                    gi < nr_groups && loop_trials < 16 &&
                    shader_greedy_trials < 64;
                    ++gi) {
                  struct licm_group *g =
                     util_dynarray_element(&groups, struct licm_group, gi);
                  if (g->count < 2)
                     break;

                  loop_trials++;
                  shader_greedy_trials++;
                  util_dynarray_clear(&moves);
                  util_dynarray_clear(&rewrites);
                  util_dynarray_clear(&merged);

                  cursor = agx_after_block_logical(pre);
                  hoist_group(&cursor, g, replace, &moves, &merged);
                  apply_rewrites(ctx, replace, &merged, &rewrites);

                  if (licm_hoist_fits(ctx, blocks, nr_blocks, &loop, pre,
                                      &moves, width, max_demand, file_regs,
                                      orig_block_demand, cur_block_demand)) {
                     liveness_valid = true;
                     progress = true;
                     pass_progress = true;
                     def_block_idx[g->items[0].I->dest[0].value] = pre->index;
                  } else {
                     revert(&moves, &rewrites);
                     liveness_valid = false;
                  }
                  clear_replace(replace, &merged);
               }
            }
         }

         if (!pass_progress || !saw_unhoisted_pack)
            break;
      }
   }

   /* Leave liveness describing the final program. */
   agx_compute_liveness(ctx);

   free_groups(&groups);
   util_dynarray_fini(&groups);
   util_dynarray_fini(&merged);
   util_dynarray_fini(&rewrites);
   util_dynarray_fini(&moves);

out_alloc:
   free(cur_block_demand);
   free(orig_block_demand);
   free(pinned);
   free(def_block_idx);
   free(replace);
out_loops:
   free(loops);
   free(blocks);
   return progress;
}

static bool
is_dom_uniform_mov(const agx_instr *I, const BITSET_WORD *pinned)
{
   return I->op == AGX_OPCODE_MOV && I->nr_dests == 1 &&
          I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
          I->nr_srcs == 1 && I->src[0].type == AGX_INDEX_UNIFORM &&
          !I->src[0].memory && !I->src[0].abs && !I->src[0].neg &&
          !BITSET_TEST(pinned, I->dest[0].value);
}

static uint32_t
dom_uniform_key(const agx_instr *I)
{
   return ((uint32_t)I->dest[0].size << 24) |
          ((uint32_t)I->src[0].size << 16) |
          (uint32_t)I->src[0].value;
}

static unsigned
dom_intersect(const unsigned *idom, const unsigned *rpo_pos, unsigned a,
              unsigned b)
{
   while (a != b) {
      while (rpo_pos[a] > rpo_pos[b])
         a = idom[a];
      while (rpo_pos[b] > rpo_pos[a])
         b = idom[b];
   }
   return a;
}

struct dom_cse_item {
   agx_instr *I;
   agx_block *block;
};

struct dom_cse_group {
   agx_instr *dom;
   unsigned live_halves;
   unsigned order;
   struct dom_cse_item *items;
   unsigned nr_items;
   unsigned cap_items;
};

static int
cmp_dom_cse_group(const void *a, const void *b)
{
   const struct dom_cse_group *x = a, *y = b;
   if (x->nr_items != y->nr_items)
      return x->nr_items > y->nr_items ? -1 : 1;
   if (x->live_halves != y->live_halves)
      return x->live_halves < y->live_halves ? -1 : 1;
   return x->order < y->order ? -1 : x->order > y->order ? 1 : 0;
}

struct dom_active_entry {
   uint32_t key;
   agx_instr *dom;
   agx_block *block;
   int group_idx;
};

struct dom_walk_frame {
   unsigned bidx;
   unsigned next_child;
   unsigned saved_active;
};

static bool
dom_crosses_loop(unsigned def_idx, unsigned use_idx,
                 const struct licm_loop *loops, unsigned nr_loops)
{
   for (unsigned l = 0; l < nr_loops; ++l) {
      if (def_idx < loops[l].header && use_idx > loops[l].latch)
         return true;
   }
   return false;
}

static void
dom_cse_collect(unsigned entry_idx, unsigned nr_blocks,
                agx_block *const *blocks, const unsigned *dom_first,
                const unsigned *dom_next, const struct licm_loop *loops,
                unsigned nr_loops, const BITSET_WORD *pinned,
                struct util_dynarray *active, struct util_dynarray *groups)
{
   struct dom_walk_frame *stack = malloc(nr_blocks * sizeof(*stack));
   if (!stack)
      return;

   unsigned sp = 0;
   stack[sp++] = (struct dom_walk_frame){
      .bidx = entry_idx,
      .next_child = UINT32_MAX,
      .saved_active = UINT32_MAX,
   };

   while (sp > 0) {
      struct dom_walk_frame *f = &stack[sp - 1];
      if (f->saved_active == UINT32_MAX) {
         agx_block *B = blocks[f->bidx];
         f->saved_active =
            util_dynarray_num_elements(active, struct dom_active_entry);
         f->next_child = dom_first[f->bidx];

         agx_foreach_instr_in_block(B, I) {
            if (!is_dom_uniform_mov(I, pinned))
               continue;

            const uint32_t key = dom_uniform_key(I);
            int found = -1;
            for (int idx = (int)util_dynarray_num_elements(
                               active, struct dom_active_entry) -
                           1;
                 idx >= 0; --idx) {
               struct dom_active_entry *e =
                  util_dynarray_element(active, struct dom_active_entry, idx);
               if (e->key == key) {
                  found = idx;
                  break;
               }
            }

            if (found >= 0) {
               struct dom_active_entry *e =
                  util_dynarray_element(active, struct dom_active_entry, found);
               if (e->block == B)
                  continue;

               /* Don't stretch a uniform copy across an intervening loop that
                * does not contain B: it saves nothing inside the loop while
                * keeping an extra register live across every iteration and
                * potentially forcing extra register moves or control-flow
                * drains. Let I start a fresh active entry for B's subtree. */
               if (!dom_crosses_loop(e->block->index, B->index, loops,
                                     nr_loops)) {
                  if (e->group_idx < 0) {
                     struct dom_cse_group g = {
                        .dom = e->dom,
                        .live_halves = agx_index_size_16(e->dom->dest[0]),
                        .order = util_dynarray_num_elements(
                           groups, struct dom_cse_group),
                     };
                     e->group_idx = (int)g.order;
                     util_dynarray_append(groups, g);
                  }
                  struct dom_cse_group *g = util_dynarray_element(
                     groups, struct dom_cse_group, e->group_idx);
                  if (g->nr_items == g->cap_items) {
                     unsigned next_cap = g->cap_items ? g->cap_items * 2 : 4;
                     struct dom_cse_item *next =
                        realloc(g->items, next_cap * sizeof(*next));
                     if (next) {
                        g->items = next;
                        g->cap_items = next_cap;
                     }
                  }
                  if (g->nr_items < g->cap_items) {
                     g->items[g->nr_items++] = (struct dom_cse_item){
                        .I = I,
                        .block = B,
                     };
                  }
                  continue;
               }
            }

            struct dom_active_entry entry = {
               .key = key,
               .dom = I,
               .block = B,
               .group_idx = -1,
            };
            util_dynarray_append(active, entry);
         }
      }

      if (f->next_child != UINT32_MAX) {
         unsigned child = f->next_child;
         f->next_child = dom_next[child];
         stack[sp++] = (struct dom_walk_frame){
            .bidx = child,
            .next_child = UINT32_MAX,
            .saved_active = UINT32_MAX,
         };
      } else {
         active->size = f->saved_active * sizeof(struct dom_active_entry);
         sp--;
      }
   }

   free(stack);
}

static void
apply_dom_cse_group(const struct dom_cse_group *g, agx_index *replace,
                    struct util_dynarray *moves, struct util_dynarray *merged)
{
   for (unsigned i = 0; i < g->nr_items; ++i) {
      agx_instr *I = g->items[i].I;
      agx_block *blk = g->items[i].block;
      struct licm_move m = {
         .I = I,
         .block = blk,
         .prev = I->link.prev == &blk->instructions
                    ? NULL
                    : list_entry(I->link.prev, agx_instr, link),
         .hoisted = (i == 0),
      };
      util_dynarray_append(moves, m);
      agx_remove_instruction(I);
      replace[I->dest[0].value] = g->dom->dest[0];
      util_dynarray_append(merged, I->dest[0].value);
   }
}

static void
apply_dom_rewrites(agx_context *ctx, const agx_index *replace,
                   const struct util_dynarray *merged,
                   struct util_dynarray *rewrites)
{
   if (!util_dynarray_num_elements(merged, unsigned))
      return;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s) {
         agx_index r = replace[I->src[s].value];
         if (r.type != AGX_INDEX_NORMAL)
            continue;

         struct licm_rewrite rw = {I, s, I->src[s]};
         util_dynarray_append(rewrites, rw);
         agx_replace_src(I, s, r);
      }
   }
}

static bool
dom_cse_bank_fits(const agx_context *ctx, agx_block *const *blocks,
                  unsigned nr_blocks, const struct dom_cse_group *groups,
                  unsigned first_group, unsigned count_groups,
                  unsigned file_regs)
{
   unsigned stack_vals[64];
   unsigned *vals =
      count_groups <= 64 ? stack_vals : malloc(count_groups * sizeof(*vals));
   if (!vals)
      return false;

   for (unsigned gi = 0; gi < count_groups; ++gi)
      vals[gi] = groups[first_group + gi].dom->dest[0].value;

   bool fits = ssa_bank_fits(ctx, blocks, nr_blocks, vals, count_groups, NULL,
                             NULL, file_regs);
   if (vals != stack_vals)
      free(vals);
   return fits;
}

static bool
dom_cse_fits(agx_context *ctx, agx_block *const *blocks, unsigned nr_blocks,
             const unsigned *block_width, unsigned max_width,
             const unsigned *orig_demand, unsigned *cur_demand,
             const struct dom_cse_group *groups, unsigned first_group,
             unsigned count_groups, unsigned max_demand, unsigned file_regs)
{
   agx_compute_liveness(ctx);
   if (!ctx->has_spill_pcopy_reserved) {
      const unsigned demand = agx_calc_register_demand(ctx, false);
      if (demand > max_demand || demand + max_width > file_regs)
         return false;
      return dom_cse_bank_fits(ctx, blocks, nr_blocks, groups, first_group,
                               count_groups, file_regs);
   }

   const unsigned demand =
      agx_calc_register_demand_per_block(ctx, false, cur_demand, nr_blocks);
   if (demand > max_demand)
      return false;

   for (unsigned b = 0; b < nr_blocks; ++b) {
      if (!blocks[b])
         continue;
      if (cur_demand[b] > orig_demand[b] &&
          cur_demand[b] + block_width[b] > file_regs)
         return false;
   }
   return dom_cse_bank_fits(ctx, blocks, nr_blocks, groups, first_group,
                            count_groups, file_regs);
}

/*
 * Post-scheduling, RA-budgeted cross-block CSE for read-only uniform copies
 * (mov u*). Runs in agx_ra() right after agx_opt_licm() using the exact same
 * plain_use() pinning and agx_calc_register_demand() cap so register demand
 * stays within max_demand and every block whose demand grows leaves
 * register-file room for its widest value.
 */
bool
agx_opt_cse_uniform_dom(agx_context *ctx, unsigned max_demand,
                        unsigned file_regs)
{
   if (ctx->uniforms_written || !ctx->alloc)
      return false;

   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);
   if (nr_blocks <= 1)
      return false;

   /* Bail if any instruction writes a uniform destination, and skip quickly if
    * there are no uniform copies at all. */
   bool has_uniform_mov = false;
   unsigned max_width = 0;
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_dest(I, d) {
         if (I->dest[d].type == AGX_INDEX_UNIFORM)
            return false;
         if (I->dest[d].type == AGX_INDEX_NORMAL) {
            max_width = MAX2(max_width, util_next_power_of_two(
                                           agx_index_size_16(I->dest[d])));
         }
      }
      if (I->op == AGX_OPCODE_MOV && I->nr_dests == 1 &&
          I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
          I->nr_srcs == 1 && I->src[0].type == AGX_INDEX_UNIFORM &&
          !I->src[0].memory && !I->src[0].abs && !I->src[0].neg)
         has_uniform_mov = true;
   }
   if (!has_uniform_mov)
      return false;

   agx_block **blocks = calloc(nr_blocks, sizeof(*blocks));
   struct licm_loop *loops = calloc(nr_blocks, sizeof(*loops));
   unsigned *block_width = calloc(nr_blocks, sizeof(*block_width));
   unsigned *orig_demand = calloc(nr_blocks, sizeof(*orig_demand));
   unsigned *cur_demand = calloc(nr_blocks, sizeof(*cur_demand));
   BITSET_WORD *pinned = BITSET_CALLOC(MAX2(ctx->alloc, 1));
   unsigned *rpo_order = malloc(nr_blocks * sizeof(*rpo_order));
   unsigned *rpo_pos = malloc(nr_blocks * sizeof(*rpo_pos));
   unsigned *idom = malloc(nr_blocks * sizeof(*idom));
   unsigned *dom_first = malloc(nr_blocks * sizeof(*dom_first));
   unsigned *dom_next = malloc(nr_blocks * sizeof(*dom_next));
   unsigned *dfs_stack = malloc(nr_blocks * sizeof(*dfs_stack));
   uint8_t *dfs_state = calloc(nr_blocks, sizeof(*dfs_state));
   agx_index *replace = calloc(MAX2(ctx->alloc, 1), sizeof(*replace));

   bool progress = false;
   if (!blocks || !loops || !block_width || !orig_demand || !cur_demand ||
       !pinned || !rpo_order || !rpo_pos || !idom || !dom_first || !dom_next ||
       !dfs_stack || !dfs_state || !replace)
      goto out_alloc;

   unsigned nr_loops = 0;
   agx_foreach_block(ctx, block) {
      blocks[block->index] = block;
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            block_width[block->index] =
               MAX2(block_width[block->index],
                    util_next_power_of_two(agx_index_size_16(I->dest[d])));
         }
      }
      agx_foreach_successor(block, succ) {
         if (!succ->loop_header || succ->index > block->index)
            continue;

         unsigned i;
         for (i = 0; i < nr_loops && loops[i].header != succ->index; ++i)
            ;
         if (i == nr_loops)
            loops[nr_loops++] = (struct licm_loop){succ->index, block->index};
         loops[i].latch = MAX2(loops[i].latch, block->index);
      }
   }

   agx_foreach_instr_global(ctx, I) {
      if (!plain_use(I)) {
         agx_foreach_ssa_src(I, s)
            BITSET_SET(pinned, I->src[s].value);
      } else if (m5_unpacked_scalar_lod(ctx, I)) {
         BITSET_SET(pinned, I->src[1].value);
      }
   }

   for (unsigned i = 0; i < nr_blocks; ++i) {
      rpo_pos[i] = UINT32_MAX;
      idom[i] = UINT32_MAX;
      dom_first[i] = UINT32_MAX;
      dom_next[i] = UINT32_MAX;
   }

   /* Iterative DFS for reverse postorder from entry block. */
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   unsigned entry_idx = entry->index;
   unsigned sp = 0, post_nr = 0;
   dfs_stack[sp++] = entry_idx;
   dfs_state[entry_idx] = 1;
   while (sp > 0) {
      unsigned u = dfs_stack[sp - 1];
      if (dfs_state[u] == 1) {
         dfs_state[u] = 2;
         agx_block *B = blocks[u];
         for (int si = 1; si >= 0; --si) {
            if (B->successors[si]) {
               unsigned v = B->successors[si]->index;
               if (!dfs_state[v]) {
                  dfs_state[v] = 1;
                  dfs_stack[sp++] = v;
               }
            }
         }
      } else {
         sp--;
         rpo_order[post_nr++] = u;
      }
   }
   for (unsigned i = 0; i < post_nr / 2; ++i) {
      unsigned tmp = rpo_order[i];
      rpo_order[i] = rpo_order[post_nr - 1 - i];
      rpo_order[post_nr - 1 - i] = tmp;
   }
   for (unsigned i = 0; i < post_nr; ++i)
      rpo_pos[rpo_order[i]] = i;

   if (post_nr <= 1)
      goto out_alloc;

   /* Cooper-Harvey-Kennedy immediate dominators. */
   idom[entry_idx] = entry_idx;
   bool changed = true;
   while (changed) {
      changed = false;
      for (unsigned i = 1; i < post_nr; ++i) {
         unsigned b = rpo_order[i];
         unsigned new_idom = UINT32_MAX;
         agx_foreach_predecessor(blocks[b], p) {
            unsigned pidx = (*p)->index;
            if (idom[pidx] == UINT32_MAX)
               continue;
            if (new_idom == UINT32_MAX)
               new_idom = pidx;
            else
               new_idom = dom_intersect(idom, rpo_pos, pidx, new_idom);
         }
         if (new_idom != UINT32_MAX && idom[b] != new_idom) {
            idom[b] = new_idom;
            changed = true;
         }
      }
   }

   /* Build dominator tree child lists (reverse RPO order preserves RPO order). */
   for (int i = (int)post_nr - 1; i >= 1; --i) {
      unsigned b = rpo_order[i];
      unsigned parent = idom[b];
      if (parent != UINT32_MAX && parent != b) {
         dom_next[b] = dom_first[parent];
         dom_first[parent] = b;
      }
   }

   struct util_dynarray active, groups, moves, rewrites, merged;
   util_dynarray_init(&active, NULL);
   util_dynarray_init(&groups, NULL);
   util_dynarray_init(&moves, NULL);
   util_dynarray_init(&rewrites, NULL);
   util_dynarray_init(&merged, NULL);

   dom_cse_collect(entry_idx, nr_blocks, blocks, dom_first, dom_next, loops,
                   nr_loops, pinned, &active, &groups);

   unsigned nr_groups =
      util_dynarray_num_elements(&groups, struct dom_cse_group);
   if (nr_groups > 0 &&
       (ctx->has_spill_pcopy_reserved || file_regs >= max_width)) {
      if (ctx->has_spill_pcopy_reserved) {
         agx_compute_liveness(ctx);
         agx_calc_register_demand_per_block(ctx, false, orig_demand, nr_blocks);
      }

      /* Fast path: try merging all dominator groups together. */
      for (unsigned gi = 0; gi < nr_groups; ++gi) {
         struct dom_cse_group *g =
            util_dynarray_element(&groups, struct dom_cse_group, gi);
         apply_dom_cse_group(g, replace, &moves, &merged);
      }
      apply_dom_rewrites(ctx, replace, &merged, &rewrites);

      if (dom_cse_fits(ctx, blocks, nr_blocks, block_width, max_width,
                       orig_demand, cur_demand,
                       (const struct dom_cse_group *)groups.data, 0, nr_groups,
                       max_demand, file_regs)) {
         progress = true;
         util_dynarray_foreach(&merged, unsigned, v)
            replace[*v] = agx_null();
      } else {
         revert(&moves, &rewrites);
         util_dynarray_foreach(&merged, unsigned, v)
            replace[*v] = agx_null();

         /* Bounded greedy fallback by descending saved copies, ascending width. */
         qsort(groups.data, nr_groups, sizeof(struct dom_cse_group),
               cmp_dom_cse_group);

         const unsigned max_trials = MIN2(nr_groups, 16u);
         for (unsigned gi = 0; gi < max_trials; ++gi) {
            struct dom_cse_group *g =
               util_dynarray_element(&groups, struct dom_cse_group, gi);
            util_dynarray_clear(&moves);
            util_dynarray_clear(&rewrites);
            util_dynarray_clear(&merged);

            apply_dom_cse_group(g, replace, &moves, &merged);
            apply_dom_rewrites(ctx, replace, &merged, &rewrites);

            if (dom_cse_fits(ctx, blocks, nr_blocks, block_width, max_width,
                             orig_demand, cur_demand,
                             (const struct dom_cse_group *)groups.data, gi, 1,
                             max_demand, file_regs)) {
               progress = true;
            } else {
               revert(&moves, &rewrites);
            }
            util_dynarray_foreach(&merged, unsigned, v)
               replace[*v] = agx_null();
         }
      }

      /* Leave liveness describing the final program. */
      agx_compute_liveness(ctx);
   }

   util_dynarray_foreach(&groups, struct dom_cse_group, g)
      free(g->items);
   util_dynarray_fini(&merged);
   util_dynarray_fini(&rewrites);
   util_dynarray_fini(&moves);
   util_dynarray_fini(&groups);
   util_dynarray_fini(&active);

out_alloc:
   free(replace);
   free(dfs_state);
   free(dfs_stack);
   free(dom_next);
   free(dom_first);
   free(idom);
   free(rpo_pos);
   free(rpo_order);
   free(pinned);
   free(cur_demand);
   free(orig_demand);
   free(block_width);
   free(loops);
   free(blocks);
   return progress;
}

/*
 * Sink single-block-used MOV_IMM instructions closer to their sole consumer
 * block whenever doing so reduces cross-block live range without increasing
 * inner-loop execution frequency:
 *   1. use_depth <= def_depth (never executes more often), OR
 *   2. the immediate is currently live-in across a strictly deeper inner loop
 *      (depth > use_depth), such as outer-loop or cold-branch immediates
 *      defined in block0 and kept live across a hot inner loop.
 */
bool
agx_opt_sink_immediates(agx_context *ctx)
{
   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);
   if (nr_blocks <= 1 || !ctx->alloc)
      return false;

   agx_block **blocks = calloc(nr_blocks, sizeof(*blocks));
   struct licm_loop *loops = calloc(nr_blocks, sizeof(*loops));
   unsigned *loop_depth = calloc(nr_blocks, sizeof(*loop_depth));
   unsigned nr_loops = 0;

   agx_foreach_block(ctx, block)
      blocks[block->index] = block;

   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (!succ->loop_header || succ->index > block->index)
            continue;

         unsigned i;
         for (i = 0; i < nr_loops && loops[i].header != succ->index; ++i)
            ;
         if (i == nr_loops)
            loops[nr_loops++] = (struct licm_loop){succ->index, block->index};
         loops[i].latch = MAX2(loops[i].latch, block->index);
      }
   }

   for (unsigned l = 0; l < nr_loops; ++l) {
      for (unsigned b = loops[l].header; b <= loops[l].latch; ++b) {
         if (blocks[b])
            loop_depth[b]++;
      }
   }

   agx_instr **def_instr = calloc(ctx->alloc, sizeof(*def_instr));
   agx_block **def_block = calloc(ctx->alloc, sizeof(*def_block));
   agx_block **use_block = calloc(ctx->alloc, sizeof(*use_block));
   agx_instr **first_use = calloc(ctx->alloc, sizeof(*first_use));
   agx_block *const MULTI_USE = (agx_block *)(uintptr_t)1;

   agx_foreach_block(ctx, block) {
      bool past_cf = false;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            past_cf = true;

         if (I->op == AGX_OPCODE_MOV_IMM && I->nr_dests == 1 &&
             I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
             (I->dest[0].size == AGX_SIZE_16 ||
              I->dest[0].size == AGX_SIZE_32)) {
            unsigned v = I->dest[0].value;
            if (v < ctx->alloc) {
               def_instr[v] = I;
               def_block[v] = block;
            }
         }

         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;
            if (v >= ctx->alloc)
               continue;
            if (I->op == AGX_OPCODE_PHI || past_cf) {
               use_block[v] = MULTI_USE;
            } else if (!use_block[v]) {
               use_block[v] = block;
               first_use[v] = I;
            } else if (use_block[v] != block) {
               use_block[v] = MULTI_USE;
            }
         }
      }
   }

   bool have_liveness = false;
   bool progress = false;

   for (unsigned v = 0; v < ctx->alloc; ++v) {
      if (!def_instr[v] || !use_block[v] || use_block[v] == MULTI_USE ||
          use_block[v] == def_block[v])
         continue;

      const unsigned def_d = loop_depth[def_block[v]->index];
      const unsigned use_d = loop_depth[use_block[v]->index];
      bool should_sink = (use_d <= def_d);

      if (!should_sink && nr_loops) {
         if (!have_liveness) {
            agx_compute_liveness(ctx);
            have_liveness = true;
         }
         for (unsigned l = 0; l < nr_loops; ++l) {
            agx_block *hdr = blocks[loops[l].header];
            if (hdr && loop_depth[hdr->index] > use_d &&
                u_sparse_bitset_test(&hdr->live_in, v)) {
               should_sink = true;
               break;
            }
         }
      }

      if (!should_sink)
         continue;

      agx_instr *I = def_instr[v];
      agx_remove_instruction(I);
      agx_cursor cursor = agx_before_instr(first_use[v]);
      agx_builder_insert(&cursor, I);
      progress = true;
   }

   free(first_use);
   free(use_block);
   free(def_block);
   free(def_instr);
   free(loop_depth);
   free(loops);
   free(blocks);
   return progress;
}
