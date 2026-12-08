/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "agx_compiler.h"
#include "util/half_float.h"
#include <math.h>
#include "agx_debug.h"
#include "agx3_uniform_integer_instr.h"
#include "util/u_debug.h"
#include "agx_opcodes.h"

/*
 * Information about a constant, indexed by its 64-bit value. This describes the
 * value, not the move that generated it. If there are multiple moves in the
 * shader with the same immediate value, they resolve to the same constant.
 */
struct constant_info {
   uint64_t value;

   /* Loop-weighted count of uses of the constant that could be promoted */
   uint64_t weighted_uses;

   /* Order of the constant's first promotable use in the shader */
   unsigned first_use;

   /* If we push, the uniform used */
   uint16_t uniform;

   /* Alignment in 16-bit units needed for the constant */
   uint8_t align_16;

   /* True if the constant was promoted to a uniform */
   bool promoted;
};

/*
 * Choosing constants to promote is similar to the 0-1 knapsack problem. We use
 * a well-known heuristic: sort by benefit divided by size. We approximate
 * benefit by loop-weighted use count so hot loop constants take priority over
 * cold outside-loop constants when the uniform file fills up (and land in the
 * low half of the uniform file where more forms can read them directly).
 */
static uint64_t
constant_priority(const struct constant_info *const info)
{
   unsigned size = info->align_16;
   assert(size == 1 || size == 2 || size == 4);
   uint64_t inverse_size = (size == 1) ? 4 : (size == 2) ? 2 : 1;

   return info->weighted_uses * inverse_size;
}

static int
priority_compare(const void *A_, const void *B_)
{
   const struct constant_info *const *A = A_;
   const struct constant_info *const *B = B_;

   /* This is backwards from qsort's documentation, because we want descending
    * order and qsort returns ascending.
    */
   uint64_t pa = constant_priority(*A);
   uint64_t pb = constant_priority(*B);
   if (pa != pb)
      return pb > pa ? 1 : -1;

   /* Break ties by first use. The array is gathered from a hash table whose
    * iteration order depends on the host's pointer width and qsort is not
    * stable, so without this the uniform assignment, and therefore the
    * shader binary, would depend on the host the compiler runs on.
    */
   return (int)(*A)->first_use - (int)(*B)->first_use;
}

static void
record_use(void *memctx, struct hash_table_u64 *constants, uint64_t imm,
           enum agx_size size, uint32_t weight)
{
   struct constant_info *info = _mesa_hash_table_u64_search(constants, imm);

   if (!info) {
      info = rzalloc(memctx, struct constant_info);
      info->value = imm;
      info->first_use = _mesa_hash_table_u64_num_entries(constants);
      _mesa_hash_table_u64_insert(constants, imm, info);
   }

   info->weighted_uses += weight;
   info->align_16 = MAX2(info->align_16, agx_size_align_16(size));
}

/*
 * On AGX3B, a 16-bit float ALU operand read from the uniform file inside a
 * loop runs slower than reading it from a register (matching
 * agx_nir_opt_preamble's keep_half_loop_operand_in_registers). Keep 16-bit
 * constants in GPRs for in-loop half-float ALU uses so late compiler passes
 * such as agx_opt_agx3_normflt_byte_pairs do not re-introduce uniform-file
 * half-float reads inside hot loops.
 */
static bool
agx3b_avoids_half_float_uniform_in_loop(const agx_context *ctx,
                                        const agx_instr *I, enum agx_size size,
                                        bool block_in_loop)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || !block_in_loop ||
       size != AGX_SIZE_16)
      return false;

   switch (I->op) {
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
      return true;
   default:
      return false;
   }
}

static uint8_t *
build_loop_depth_map(agx_context *ctx, void *memctx, unsigned *nr_blocks_out)
{
   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);
   *nr_blocks_out = nr_blocks;

   uint8_t *loop_depth = rzalloc_array(memctx, uint8_t, MAX2(nr_blocks, 1u));
   unsigned *max_back = rzalloc_array(memctx, unsigned, MAX2(nr_blocks, 1u));
   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (succ->loop_header && succ->index <= block->index)
            max_back[succ->index] = MAX2(max_back[succ->index], block->index + 1);
      }
      if (block->loop_header)
         max_back[block->index] = MAX2(max_back[block->index], block->index + 1);
   }

   for (unsigned h = 0; h < nr_blocks; ++h) {
      if (!max_back[h])
         continue;
      for (unsigned i = h; i < max_back[h]; ++i) {
         if (loop_depth[i] < 4)
            loop_depth[i]++;
      }
   }
   return loop_depth;
}

static bool
m5_isel_reverse_icond(enum agx_icond in, enum agx_icond *rev)
{
   switch (in) {
   case AGX_ICOND_UEQ:
   case AGX_ICOND_SEQ:
      *rev = in;
      return true;
   case AGX_ICOND_ULT:
      *rev = AGX_ICOND_UGT;
      return true;
   case AGX_ICOND_UGT:
      *rev = AGX_ICOND_ULT;
      return true;
   case AGX_ICOND_SLT:
      *rev = AGX_ICOND_SGT;
      return true;
   case AGX_ICOND_SGT:
      *rev = AGX_ICOND_SLT;
      return true;
   default:
      return false;
   }
}

static bool
m5_isel_mask_encodes(const agx_context *ctx, const agx_instr *I, unsigned mask,
                     const unsigned uniforms[4], bool *swap_out,
                     enum agx_icond *rev_out)
{
   if (!mask)
      return false;
   const bool swap_cmp = (mask & 1u) != 0;
   enum agx_icond rev = I->icond;
   if (swap_cmp && (I->src[1].type != AGX_INDEX_NORMAL ||
                    !m5_isel_reverse_icond(I->icond, &rev)))
      return false;

   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   for (unsigned s = 0; s < 4; ++s) {
      if (mask & (1u << s)) {
         if (I->src[s].size != AGX_SIZE_32 || (uniforms[s] & 1u) ||
             uniforms[s] >= 512)
            return false;
         sources[s] =
            agx_replace_index(sources[s], agx_uniform(uniforms[s], AGX_SIZE_32));
      }
   }
   if (swap_cmp) {
      agx_index tmp = sources[0];
      sources[0] = sources[1];
      sources[1] = tmp;
      candidate.icond = rev;
   }
   if (!agx3_m5_isel_native_uniform(ctx, &candidate))
      return false;
   if (swap_out)
      *swap_out = swap_cmp;
   if (rev_out)
      *rev_out = rev;
   return true;
}

static unsigned
m5_isel_best_mask(const agx_context *ctx, const agx_instr *I, unsigned avail,
                  const unsigned uniforms[4], bool *swap_out,
                  enum agx_icond *rev_out)
{
   /* Never promote both cmp0 and cmp1 at once (M5 ISEL needs one reg cmp0). */
   if ((avail & 3u) == 3u)
      avail &= ~1u;

   unsigned best = 0;
   unsigned best_cnt = 0;
   for (unsigned sub = avail; sub; sub = (sub - 1) & avail) {
      unsigned cnt = util_bitcount(sub);
      if (cnt <= best_cnt)
         continue;
      if (m5_isel_mask_encodes(ctx, I, sub, uniforms, swap_out, rev_out)) {
         best = sub;
         best_cnt = cnt;
      }
   }
   if (best)
      m5_isel_mask_encodes(ctx, I, best, uniforms, swap_out, rev_out);
   return best;
}

static unsigned
agx3b_isel_best_mask(const agx_context *ctx, const agx_instr *I,
                     unsigned avail, const unsigned uniforms[4])
{
   const bool is_icmp = I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2;
   const bool is_icmpsel = I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4;
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       (!is_icmp && !is_icmpsel) || I->nr_dests != 1 || I->saturate ||
       (I->dest[0].size != AGX_SIZE_32 && I->dest[0].size != AGX_SIZE_16) ||
       agx_channels(I->dest[0]) != 1 || I->src[0].size != AGX_SIZE_32 ||
       !avail)
      return 0;

   const bool dest32 = I->dest[0].size == AGX_SIZE_32;
   const bool imm1_ok =
      I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value <= UINT8_MAX &&
      !I->src[1].abs && !I->src[1].neg && !I->src[1].memory;
   if (!imm1_ok && I->src[1].size != AGX_SIZE_32)
      return 0;

   bool cand_ok[4] = {false}, existing_u[4] = {false};
   bool reg32[4] = {false}, sel_ok[4] = {false};
   for (unsigned j = 0; j < I->nr_srcs; ++j) {
      const agx_index x = I->src[j];
      cand_ok[j] = (avail & (1u << j)) && x.size == AGX_SIZE_32 && !x.abs &&
                   !x.neg && !x.memory && !(uniforms[j] & 1u) &&
                   uniforms[j] + 2 <= 256;
      existing_u[j] = x.type == AGX_INDEX_UNIFORM;
      reg32[j] = x.type == AGX_INDEX_NORMAL && x.size == AGX_SIZE_32 &&
                 !x.abs && !x.neg && agx_channels(x) == 1;
      sel_ok[j] = (x.type == AGX_INDEX_NORMAL && x.size == I->dest[0].size &&
                   !x.abs && !x.neg && agx_channels(x) == 1) ||
                  (x.type == AGX_INDEX_IMMEDIATE && x.value <= UINT8_MAX &&
                   !x.abs && !x.neg && !x.memory);
   }
   if (is_icmp)
      sel_ok[2] = sel_ok[3] = true;

   /* Prefer uniform 32-bit select arms over a uniform comparand (matching
    * agx3_isel_uniforms_kept), without evicting an existing uniform comparand. */
   if (is_icmpsel && dest32 && !existing_u[0] && !existing_u[1] &&
       (!imm1_ok || reg32[0])) {
      unsigned sel_mask = (cand_ok[2] ? 4u : 0u) | (cand_ok[3] ? 8u : 0u);
      if (sel_mask &&
          ((sel_mask & 4u) || sel_ok[2] || existing_u[2]) &&
          ((sel_mask & 8u) || sel_ok[3] || existing_u[3]))
         return sel_mask;
   }

   /* Single aligned low uniform comparand beside a 32-bit register and
    * plain register or 8-bit immediate select arms. */
   if (!imm1_ok && !existing_u[0] && !existing_u[1] && !existing_u[2] &&
       !existing_u[3] && sel_ok[2] && sel_ok[3]) {
      if (cand_ok[1] && reg32[0])
         return 2u;
      if (cand_ok[0] && reg32[1])
         return 1u;
   }

   return 0;
}

static bool
m5_fcmpsel_normal_f32(uint64_t val)
{
   uint32_t exp = (uint32_t)val & 0x7f800000u;
   return exp != 0 && exp != 0x7f800000u;
}

static bool
m5_fcmpsel_mask_encodes(const agx_context *ctx, const agx_instr *I,
                        unsigned mask, const unsigned uniforms[4])
{
   if (!mask)
      return false;
   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   for (unsigned s = 0; s < 4; ++s) {
      if (mask & (1u << s)) {
         if (uniforms[s] >= 512 ||
             (I->src[s].size == AGX_SIZE_32 && (uniforms[s] & 1u)))
            return false;
         sources[s] = agx_replace_index(
            sources[s], agx_uniform(uniforms[s], I->src[s].size));
      }
   }
   /* Two constants of one value share a uniform. That must not turn an
    * unordered select into a tied min/max, which treats NaN differently. */
   return agx_fcmpsel_is_tied_minmax(&candidate) ==
             agx_fcmpsel_is_tied_minmax(I) &&
          agx3_m5_fcmpsel_native_uniform(ctx, &candidate);
}

static unsigned
m5_fcmpsel_best_mask(const agx_context *ctx, const agx_instr *I,
                     unsigned avail, const unsigned uniforms[4])
{
   unsigned best = 0;
   unsigned best_cnt = 0;
   for (unsigned sub = avail; sub; sub = (sub - 1) & avail) {
      unsigned cnt = util_bitcount(sub);
      if (cnt <= best_cnt)
         continue;
      if (m5_fcmpsel_mask_encodes(ctx, I, sub, uniforms)) {
         best = sub;
         best_cnt = cnt;
      }
   }
   return best;
}

/* Native AGX3 FMA admits R*U+U and R.neg*U+U (agx3_uniform_float_encode).
 * Probing either constant alone fails for R.neg*C1+C2, so probe the pair
 * together just like agx3_constant_mad_pair(). */
static bool
m5_constant_fma_pair(agx_context *ctx, const agx_instr *I,
                     const BITSET_WORD *is_immediate, unsigned uniform,
                     bool block_in_loop, unsigned *multiplier)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) || ctx->is_preamble ||
       I->op != AGX_OPCODE_FFMA || I->nr_srcs != 3 || uniform > 508 ||
       I->src[0].type != AGX_INDEX_NORMAL ||
       I->src[1].type != AGX_INDEX_NORMAL ||
       I->src[2].type != AGX_INDEX_NORMAL ||
       !BITSET_TEST(is_immediate, I->src[2].value))
      return false;
   const bool a = BITSET_TEST(is_immediate, I->src[0].value);
   const bool b = BITSET_TEST(is_immediate, I->src[1].value);
   if (a == b)
      return false;
   *multiplier = a ? 0 : 1;
   if (agx3b_avoids_half_float_uniform_in_loop(
          ctx, I, I->src[*multiplier].size, block_in_loop) ||
       agx3b_avoids_half_float_uniform_in_loop(ctx, I, I->src[2].size,
                                                block_in_loop))
      return false;
   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   sources[*multiplier] = agx_replace_index(
      sources[*multiplier], agx_uniform(uniform, I->src[*multiplier].size));
   sources[2] = agx_replace_index(sources[2],
                                  agx_uniform(uniform + 2, I->src[2].size));
   return agx3_float_native_uniform(ctx, &candidate);
}

/* Reuse the packer's full instruction-domain proof for AGX3 integer operands.
 * Do not broaden the opcode-only predicate: modifiers, operand position and
 * the opposite source's type are part of the native instruction contract.
 * Private qualification switch; shader cache must be disabled in both arms.
 */
static bool
constant_use_accepts_uniform(agx_context *ctx, const agx_instr *I, unsigned s,
                             unsigned uniform, enum agx_size size,
                             bool block_in_loop)
{
   if (agx3b_avoids_half_float_uniform_in_loop(ctx, I, size, block_in_loop))
      return false;

   if (agx_instr_accepts_uniform(ctx->key->dev.encoding, I->op, s, uniform, size))
      return true;

   /* M5 floating-point operations read an aligned f32 uniform exactly where
    * the native uniform-operand encoder admits it. */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
       agx3_m5_float_accepts_uniform(ctx, I, s, uniform, size))
      return true;

   if (I->nr_srcs > 3 ||
       uniform >= AGX_NUM_UNIFORMS)
      return false;

   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, I->nr_srcs * sizeof(*sources));
   candidate.src = sources;
   sources[s] = agx_replace_index(sources[s], agx_uniform(uniform, size));
   struct agx3_uniform_integer_desc desc;
   return agx3_uniform_integer_for_encoding(ctx->key->dev.encoding,
                                            &candidate, false, &desc);
}

/* The native R/U/U (AGX3C) and U/R/U (AGX3B) IMADD endpoints can promote two
 * constants together. Probing C alone would falsely reject it before the
 * multiplier is promoted. Do not admit the unwitnessed R/R/U endpoint to make
 * that probe pass. */
static bool
agx3_constant_mad_pair(agx_context *ctx, const agx_instr *I,
                       const BITSET_WORD *is_immediate, unsigned uniform,
                       unsigned *multiplier)
{
   if (!agx_encoding_is_agx3(ctx->key->dev.encoding) || ctx->is_preamble ||
       I->op != AGX_OPCODE_IMAD || I->nr_srcs != 3 || uniform > 508 ||
       I->src[0].type != AGX_INDEX_NORMAL ||
       I->src[1].type != AGX_INDEX_NORMAL ||
       I->src[2].type != AGX_INDEX_NORMAL ||
       !BITSET_TEST(is_immediate, I->src[2].value))
      return false;
   const bool a = BITSET_TEST(is_immediate, I->src[0].value);
   const bool b = BITSET_TEST(is_immediate, I->src[1].value);
   if (a == b)
      return false;
   *multiplier = a ? 0 : 1;
   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   sources[*multiplier] = agx_replace_index(
      sources[*multiplier], agx_uniform(uniform, I->src[*multiplier].size));
   sources[2] = agx_replace_index(sources[2],
                                agx_uniform(uniform + 2, I->src[2].size));
   struct agx3_uniform_integer_desc desc;
   return agx3_uniform_integer_for_encoding(ctx->key->dev.encoding,
                                            &candidate, false, &desc);
}

/* On AGX3, agx_opt_compact_constants() narrows exact-f16 float constants to
 * 16 bits before constant promotion. M5 (AGX3C) uniform-operand FADD/FMUL and
 * FFMA addends read only aligned 32-bit uniforms, and modified constants
 * (.abs/.neg) cannot promote directly into uniform slots that forbid
 * modifiers. Compute the exact effective f32 value on demand so promotion only
 * widens or strips modifiers when a uniform slot is actually assigned, leaving
 * unpromoted constants untouched in their shared mov_imm. */
static bool
agx3_effective_float_const(const agx_context *ctx, const agx_instr *I,
                           unsigned s, uint64_t raw_imm, bool block_in_loop,
                           uint64_t *val_out, enum agx_size *size_out,
                           bool *clear_mod_out)
{
   *val_out = raw_imm;
   *size_out = I->src[s].size;
   *clear_mod_out = false;

   if (!agx_isa_is_agx3(ctx->key->dev.encoding) || I->nr_dests != 1 ||
       I->dest[0].size != AGX_SIZE_32 || agx_channels(I->dest[0]) != 1)
      return false;

   const bool falu = I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
                     I->op == AGX_OPCODE_FFMA;
   const bool fcmp = I->op == AGX_OPCODE_FCMPSEL && I->nr_srcs == 4 &&
                     s < 2 && !agx_fcmpsel_is_tied_minmax(I);
   if (!falu && !fcmp)
      return false;

   const agx_index op = I->src[s];
   const bool is_h16 = op.size == AGX_SIZE_16;
   const bool has_mod = op.abs || op.neg;

   const bool widen_m5 =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C && is_h16 &&
      (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
       (I->op == AGX_OPCODE_FFMA && (s == 2 || has_mod)) ||
       (fcmp && has_mod));
   const bool widen_agx3b =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B && is_h16 &&
      ((falu && (block_in_loop || has_mod)) || (fcmp && has_mod));
   if (!widen_m5 && !widen_agx3b && !(op.size == AGX_SIZE_32 && has_mod))
      return false;

   float fval = is_h16 ? _mesa_half_to_float((uint16_t)raw_imm)
                       : uif((uint32_t)raw_imm);
   if (op.abs)
      fval = fabsf(fval);
   if (op.neg)
      fval = -fval;

   *val_out = fui(fval);
   *size_out = AGX_SIZE_32;
   *clear_mod_out = has_mod;
   return true;
}

static bool
constant_use_accepts_uniform_effective(agx_context *ctx, const agx_instr *I,
                                       unsigned s, unsigned uniform,
                                       enum agx_size size, bool clear_mod,
                                       bool block_in_loop)
{
   if (!clear_mod)
      return constant_use_accepts_uniform(ctx, I, s, uniform, size,
                                          block_in_loop);
   if (I->nr_srcs > 4)
      return false;
   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, I->nr_srcs * sizeof(*sources));
   sources[s].abs = false;
   sources[s].neg = false;
   candidate.src = sources;
   return constant_use_accepts_uniform(ctx, &candidate, s, uniform, size,
                                       block_in_loop);
}

/* The late AGX3 round promotes only float constants that AGX3 constant
 * materialization left in GPRs for native uniform-operand forms. */
static bool
late_agx3_float_use(agx_context *ctx, const agx_instr *I, unsigned s,
                    unsigned uniform, enum agx_size size, bool block_in_loop)
{
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B) {
      if (agx3b_avoids_half_float_uniform_in_loop(ctx, I, size, block_in_loop))
         return false;
      return (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
              I->op == AGX_OPCODE_FFMA || I->op == AGX_OPCODE_HADD ||
              I->op == AGX_OPCODE_HMUL || I->op == AGX_OPCODE_HFMA) &&
             agx3b_float_accepts_uniform(ctx, I, s, uniform, size);
   }

   return (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
           I->op == AGX_OPCODE_FFMA) &&
          agx3_m5_float_accepts_uniform(ctx, I, s, uniform, size);
}

static void
pass(agx_context *ctx, void *memctx, bool late_m5_float)
{
   /* Map from SSA indices to struct constant_info */
   struct hash_table_u64 *constants = _mesa_hash_table_u64_create(memctx);

   /* Map from SSA indices to immediate values */
   uint64_t *values = rzalloc_array(memctx, uint64_t, ctx->alloc);

   /* Set of SSA indices that map to immediate values */
   BITSET_WORD *is_immediate = BITSET_RZALLOC(memctx, ctx->alloc);

   const unsigned max_uniforms =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
            ctx->stage == MESA_SHADER_FRAGMENT
         ? AGX3_FRAGMENT_UNIFORM_END
         : AGX_NUM_UNIFORMS;

   /* Probe uniform acceptance where the first promoted constant will land:
    * the range starts 32-bit aligned on AGX3, and aligned f32 operands
    * (FFMA, FADD, FMUL, FCMPSEL) refuse an odd index. Probing the raw count
    * after a preamble that ends on a 16-bit export refused every such use.
    */
   unsigned probe_uniform =
      ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2
         ? ALIGN_POT(ctx->out->push_count, 2)
         : ctx->out->push_count;
   if (late_m5_float && probe_uniform >= max_uniforms &&
       ctx->out->rodata.size_16 >= 2)
      probe_uniform = ctx->out->rodata.base_uniform;
   const unsigned pair_probe =
      late_m5_float && ctx->out->rodata.size_16 >= 2 && probe_uniform > 508
         ? MIN2(ctx->out->rodata.base_uniform, 508u)
         : probe_uniform;
   const unsigned push_before = ctx->out->push_count;

   unsigned nr_blocks = 0;
   uint8_t *loop_depth = build_loop_depth_map(ctx, memctx, &nr_blocks);

   /* Gather constant definitions and use */
   agx_foreach_block(ctx, block) {
      const uint8_t depth =
         block->index < nr_blocks ? loop_depth[block->index] : 0;
      const bool block_in_loop = depth > 0;
      const uint32_t weight = 1u << (3u * depth);
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_MOV_IMM) {
            assert(I->dest[0].type == AGX_INDEX_NORMAL);
            BITSET_SET(is_immediate, I->dest[0].value);
            values[I->dest[0].value] = I->imm;
         } else if (late_m5_float) {
            unsigned multiplier;
            if (m5_constant_fma_pair(ctx, I, is_immediate, pair_probe,
                                     block_in_loop, &multiplier)) {
               record_use(memctx, constants, values[I->src[multiplier].value],
                          I->src[multiplier].size, weight);
               record_use(memctx, constants, values[I->src[2].value],
                          I->src[2].size, weight);
               continue;
            }
            agx_foreach_ssa_src(I, s) {
               if (BITSET_TEST(is_immediate, I->src[s].value) &&
                   late_agx3_float_use(ctx, I, s, probe_uniform, I->src[s].size,
                                       block_in_loop))
                  record_use(memctx, constants, values[I->src[s].value],
                             I->src[s].size, weight);
            }
         } else {
            unsigned multiplier;
            if (agx3_constant_mad_pair(ctx, I, is_immediate, probe_uniform,
                                       &multiplier) ||
                m5_constant_fma_pair(ctx, I, is_immediate, probe_uniform,
                                     block_in_loop, &multiplier)) {
               record_use(memctx, constants, values[I->src[multiplier].value],
                          I->src[multiplier].size, weight);
               record_use(memctx, constants, values[I->src[2].value],
                          I->src[2].size, weight);
               continue;
            }
            if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                !ctx->is_preamble &&
                ((I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2) ||
                 (I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4)) &&
                probe_uniform + 2 <= 256) {
               unsigned avail = 0;
               unsigned uniforms[4] = {probe_uniform, probe_uniform,
                                       probe_uniform, probe_uniform};
               agx_foreach_ssa_src(I, s) {
                  if (BITSET_TEST(is_immediate, I->src[s].value))
                     avail |= 1u << s;
               }
               unsigned best = agx3b_isel_best_mask(ctx, I, avail, uniforms);
               if (best) {
                  u_foreach_bit(s, best) {
                     record_use(memctx, constants, values[I->src[s].value],
                                I->src[s].size, weight);
                  }
                  continue;
               }
            }
            if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
                !ctx->key->dev.emit_agx3d && !ctx->is_preamble &&
                I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4 &&
                probe_uniform < 512) {
               unsigned avail = 0;
               unsigned uniforms[4] = {probe_uniform, probe_uniform,
                                       probe_uniform, probe_uniform};
               agx_foreach_ssa_src(I, s) {
                  if (BITSET_TEST(is_immediate, I->src[s].value))
                     avail |= 1u << s;
               }
               unsigned best =
                  m5_isel_best_mask(ctx, I, avail, uniforms, NULL, NULL);
               if (best) {
                  u_foreach_bit(s, best) {
                     record_use(memctx, constants, values[I->src[s].value],
                                I->src[s].size, weight);
                  }
                  continue;
               }
            }
            if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
                !ctx->key->dev.emit_agx3d && !ctx->is_preamble &&
                I->op == AGX_OPCODE_FCMPSEL && I->nr_srcs == 4 &&
                probe_uniform < 512) {
               if (agx_fcmpsel_is_tied_minmax(I)) {
                  const bool imm0 = I->src[0].type == AGX_INDEX_NORMAL &&
                                    BITSET_TEST(is_immediate, I->src[0].value);
                  const bool imm1 = I->src[1].type == AGX_INDEX_NORMAL &&
                                    BITSET_TEST(is_immediate, I->src[1].value);
                  if (imm1 && !imm0) {
                     unsigned uniforms[4] = {0, probe_uniform, 0,
                                             probe_uniform};
                     if (m5_fcmpsel_mask_encodes(ctx, I, 0xa, uniforms)) {
                        record_use(memctx, constants, values[I->src[1].value],
                                   I->src[1].size, weight);
                        continue;
                     }
                  } else if (imm0 && !imm1 &&
                             I->src[0].size == AGX_SIZE_32 &&
                             !I->src[0].abs && !I->src[0].neg &&
                             I->src[1].type == AGX_INDEX_NORMAL &&
                             m5_fcmpsel_normal_f32(
                                values[I->src[0].value])) {
                     agx_instr swapped = *I;
                     agx_index ssrc[4] = {I->src[1], I->src[0], I->src[3],
                                          I->src[2]};
                     swapped.src = ssrc;
                     unsigned uniforms[4] = {0, probe_uniform, 0,
                                             probe_uniform};
                     if (m5_fcmpsel_mask_encodes(ctx, &swapped, 0xa,
                                                 uniforms)) {
                        record_use(memctx, constants, values[I->src[0].value],
                                   I->src[0].size, weight);
                        continue;
                     }
                  }
               } else {
                  unsigned avail = 0;
                  unsigned uniforms[4] = {probe_uniform, probe_uniform,
                                          probe_uniform, probe_uniform};
                  agx_foreach_ssa_src(I, s) {
                     if (BITSET_TEST(is_immediate, I->src[s].value))
                        avail |= 1u << s;
                  }
                  unsigned best =
                     m5_fcmpsel_best_mask(ctx, I, avail, uniforms);
                  if (best) {
                     u_foreach_bit(s, best) {
                        record_use(memctx, constants, values[I->src[s].value],
                                   I->src[s].size, weight);
                     }
                     continue;
                  }
               }
            }
            agx_foreach_ssa_src(I, s) {
               if (!BITSET_TEST(is_immediate, I->src[s].value))
                  continue;
               uint64_t val = values[I->src[s].value];
               enum agx_size sz = I->src[s].size;
               bool clear_mod = false;
               if (constant_use_accepts_uniform(ctx, I, s, probe_uniform, sz,
                                                block_in_loop)) {
                  record_use(memctx, constants, val, sz, weight);
               } else if (agx3_effective_float_const(ctx, I, s, val,
                                                     block_in_loop, &val, &sz,
                                                     &clear_mod) &&
                          constant_use_accepts_uniform_effective(
                             ctx, I, s, probe_uniform, sz, clear_mod,
                             block_in_loop)) {
                  record_use(memctx, constants, val, sz, weight);
               }
            }
         }
      }
   }

   /* Early exit if there were no constants */
   unsigned nr_nodes = _mesa_hash_table_u64_num_entries(constants);
   if (nr_nodes == 0)
      return;

   /* Collect nodes that are promotable */
   struct constant_info **flat =
      rzalloc_array(memctx, struct constant_info *, nr_nodes);

   unsigned flat_count = 0;
   hash_table_u64_foreach(constants, entry) {
      flat[flat_count++] = entry.data;
   }

   /* Select constants. Even when we can promote everything, sorting keeps hot
    * constants in lower uniforms, required by some instructions.
    */
   qsort(flat, flat_count, sizeof(*flat), priority_compare);

   /* Promote as many constants as we can */
   bool has_rodata = late_m5_float && ctx->out->rodata.size_16;
   for (unsigned i = 0; i < flat_count; ++i) {
      struct constant_info *info = flat[i];
      assert(info->weighted_uses > 0);

      /* In the late M5 round, reuse constants already uploaded in rodata from
       * the ordinary round before allocating new uniform slots. */
      if (late_m5_float && ctx->out->rodata.size_16) {
         const unsigned base = ctx->out->rodata.base_uniform;
         const unsigned size_16 = ctx->out->rodata.size_16;
         bool reused = false;
         for (unsigned k = 0; k + info->align_16 <= size_16;
              k += info->align_16) {
            if (((base + k) & (info->align_16 - 1)) == 0 &&
                memcmp(&ctx->rodata[k], &info->value, info->align_16 * 2) ==
                   0) {
               info->uniform = base + k;
               info->promoted = true;
               reused = true;
               break;
            }
         }
         if (reused)
            continue;
      }

      /* Try to assign a uniform */
      /* Native Ioto publishes 32-bit uniform words. Align the beginning of
       * the constant range even when its first constant is only 16 bits. */
      unsigned range_align = ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2 &&
                             !has_rodata ? MAX2(info->align_16, 2) : info->align_16;
      unsigned uniform = ALIGN_POT(ctx->out->push_count, range_align);
      unsigned new_count = uniform + info->align_16;
      if (new_count > max_uniforms)
         continue;

      /* Set the base for the first constant. This avoids uploading an extra
       * zero if we needed to pad, compared to doing this before the loop. Same
       * shader code, but slightly more efficient USC record.
       */
      if (!has_rodata) {
         ctx->out->rodata.base_uniform = uniform;
         has_rodata = true;
      }

      info->uniform = uniform;
      info->promoted = true;
      ctx->out->push_count = new_count;

      unsigned size_B = info->align_16 * 2;
      unsigned uniform_offs = uniform - ctx->out->rodata.base_uniform;
      assert(uniform_offs < ARRAY_SIZE(ctx->rodata));
      memcpy(&ctx->rodata[uniform_offs], &info->value, size_B);

      ctx->out->rodata.size_16 = new_count - ctx->out->rodata.base_uniform;
   }

   /* Keep the trailing half inside the owned constant blob and uniform
    * allocation; the native uploader cannot load half of a 32-bit word. */
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2 &&
       (ctx->out->rodata.size_16 & 1)) {
      ctx->rodata[ctx->out->rodata.size_16++] = 0;
      ctx->out->push_count++;
   }

   /* An inline-blend recompile must leave its constants where the split
    * main program has them (see agx_shader_key::g17p_rodata_hint). Keep the
    * ordinary placement whenever it already does; otherwise take each
    * constant's slot from the main's table. */
   const uint16_t *hint = ctx->key->g17p_rodata_hint;
   const unsigned hint_base = ctx->key->g17p_rodata_hint_base;
   const unsigned hint_size = ctx->key->g17p_rodata_hint_size_16;
   if (hint && hint_size && ctx->out->rodata.size_16 &&
       !(ctx->out->rodata.base_uniform == hint_base &&
         ctx->out->rodata.size_16 <= hint_size &&
         !memcmp(ctx->rodata, hint, ctx->out->rodata.size_16 * 2)) &&
       push_before <= hint_base) {
      unsigned end = 0;
      for (unsigned i = 0; i < flat_count; ++i) {
         struct constant_info *info = flat[i];
         info->promoted = false;
         const unsigned align = info->align_16;
         for (unsigned k = 0; k + align <= hint_size; ++k) {
            if ((hint_base + k) % align ||
                memcmp(&hint[k], &info->value, align * 2))
               continue;
            info->uniform = hint_base + k;
            info->promoted = true;
            end = MAX2(end, k + align);
            break;
         }
      }

      /* Whole 32-bit words, as above, taken from the main's table. */
      if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2 && (end & 1))
         end++;
      assert(end <= hint_size && end <= ARRAY_SIZE(ctx->rodata));
      memcpy(ctx->rodata, hint, end * 2);
      ctx->out->rodata.base_uniform = end ? hint_base : 0;
      ctx->out->rodata.size_16 = end;
      ctx->out->push_count = end ? hint_base + end : push_before;
   }

   /* Promote in the IR */
   agx_foreach_block(ctx, block) {
      const bool block_in_loop =
         block->index < nr_blocks && loop_depth[block->index] > 0;
      agx_foreach_instr_in_block(block, I) {
         if (late_m5_float) {
            unsigned multiplier;
            if (m5_constant_fma_pair(ctx, I, is_immediate, pair_probe,
                                     block_in_loop, &multiplier)) {
               struct constant_info *m = _mesa_hash_table_u64_search(
                  constants, values[I->src[multiplier].value]);
               struct constant_info *c = _mesa_hash_table_u64_search(
                  constants, values[I->src[2].value]);
               if (m && c && m->promoted && c->promoted) {
                  agx_instr candidate = *I;
                  agx_index sources[3];
                  memcpy(sources, I->src, sizeof(sources));
                  candidate.src = sources;
                  sources[multiplier] = agx_replace_index(
                     sources[multiplier],
                     agx_uniform(m->uniform, I->src[multiplier].size));
                  sources[2] = agx_replace_index(
                     sources[2], agx_uniform(c->uniform, I->src[2].size));
                  if (agx3_float_native_uniform(ctx, &candidate)) {
                     agx_replace_src(
                        I, multiplier,
                        agx_uniform(m->uniform, I->src[multiplier].size));
                     agx_replace_src(I, 2,
                                     agx_uniform(c->uniform, I->src[2].size));
                     continue;
                  }
               }
            }
            agx_foreach_ssa_src(I, s) {
               if (!BITSET_TEST(is_immediate, I->src[s].value))
                  continue;
               struct constant_info *info =
                  _mesa_hash_table_u64_search(constants, values[I->src[s].value]);
               if (info && info->promoted &&
                   late_agx3_float_use(ctx, I, s, info->uniform, I->src[s].size,
                                       block_in_loop))
                  agx_replace_src(I, s,
                                  agx_uniform(info->uniform, I->src[s].size));
            }
            continue;
         }
         unsigned multiplier;
         if (agx3_constant_mad_pair(ctx, I, is_immediate, probe_uniform,
                                    &multiplier)) {
            struct constant_info *m = _mesa_hash_table_u64_search(
               constants, values[I->src[multiplier].value]);
            struct constant_info *c = _mesa_hash_table_u64_search(
               constants, values[I->src[2].value]);
            if (m && c && m->promoted && c->promoted) {
               agx_instr candidate = *I;
               agx_index sources[3];
               memcpy(sources, I->src, sizeof(sources));
               candidate.src = sources;
               sources[multiplier] = agx_replace_index(
                  sources[multiplier],
                  agx_uniform(m->uniform, I->src[multiplier].size));
               sources[2] = agx_replace_index(
                  sources[2], agx_uniform(c->uniform, I->src[2].size));
               struct agx3_uniform_integer_desc desc;
               if (agx3_uniform_integer_for_encoding(ctx->key->dev.encoding,
                                                     &candidate, false,
                                                     &desc)) {
                  /* Both values own valid uniforms before either source changes. */
                  agx_replace_src(
                     I, multiplier,
                     agx_uniform(m->uniform, I->src[multiplier].size));
                  agx_replace_src(I, 2,
                                  agx_uniform(c->uniform, I->src[2].size));
                  continue;
               }
            }
         }
         if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
             !ctx->is_preamble &&
             ((I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2) ||
              (I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4))) {
            unsigned avail = 0;
            unsigned uniforms[4] = {0};
            agx_foreach_ssa_src(I, s) {
               if (!BITSET_TEST(is_immediate, I->src[s].value))
                  continue;
               struct constant_info *info = _mesa_hash_table_u64_search(
                  constants, values[I->src[s].value]);
               if (info && info->promoted) {
                  avail |= 1u << s;
                  uniforms[s] = info->uniform;
               }
            }
            unsigned best = agx3b_isel_best_mask(ctx, I, avail, uniforms);
            if (best) {
               u_foreach_bit(s, best) {
                  agx_replace_src(I, s,
                                  agx_uniform(uniforms[s], I->src[s].size));
               }
               continue;
            }
         }
         if (m5_constant_fma_pair(ctx, I, is_immediate, probe_uniform,
                                  block_in_loop, &multiplier)) {
            struct constant_info *m = _mesa_hash_table_u64_search(
               constants, values[I->src[multiplier].value]);
            struct constant_info *c = _mesa_hash_table_u64_search(
               constants, values[I->src[2].value]);
            if (m && c && m->promoted && c->promoted) {
               agx_instr candidate = *I;
               agx_index sources[3];
               memcpy(sources, I->src, sizeof(sources));
               candidate.src = sources;
               sources[multiplier] = agx_replace_index(
                  sources[multiplier],
                  agx_uniform(m->uniform, I->src[multiplier].size));
               sources[2] = agx_replace_index(
                  sources[2], agx_uniform(c->uniform, I->src[2].size));
               if (agx3_float_native_uniform(ctx, &candidate)) {
                  agx_replace_src(
                     I, multiplier,
                     agx_uniform(m->uniform, I->src[multiplier].size));
                  agx_replace_src(I, 2,
                                  agx_uniform(c->uniform, I->src[2].size));
                  continue;
               }
            }
         }
         if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
             !ctx->key->dev.emit_agx3d && !ctx->is_preamble &&
             I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4) {
            unsigned avail = 0;
            unsigned uniforms[4] = {0};
            agx_foreach_ssa_src(I, s) {
               if (!BITSET_TEST(is_immediate, I->src[s].value))
                  continue;
               struct constant_info *info = _mesa_hash_table_u64_search(
                  constants, values[I->src[s].value]);
               if (info && info->promoted) {
                  avail |= 1u << s;
                  uniforms[s] = info->uniform;
               }
            }
            bool swap_cmp = false;
            enum agx_icond rev = I->icond;
            unsigned best =
               m5_isel_best_mask(ctx, I, avail, uniforms, &swap_cmp, &rev);
            if (best) {
               u_foreach_bit(s, best) {
                  agx_replace_src(I, s,
                                  agx_uniform(uniforms[s], I->src[s].size));
               }
               if (swap_cmp) {
                  agx_index tmp = I->src[0];
                  I->src[0] = I->src[1];
                  I->src[1] = tmp;
                  I->icond = rev;
               }
               continue;
            }
         }
         if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
             !ctx->key->dev.emit_agx3d && !ctx->is_preamble &&
             I->op == AGX_OPCODE_FCMPSEL && I->nr_srcs == 4) {
            if (agx_fcmpsel_is_tied_minmax(I)) {
               const bool imm0 = I->src[0].type == AGX_INDEX_NORMAL &&
                                 BITSET_TEST(is_immediate, I->src[0].value);
               const bool imm1 = I->src[1].type == AGX_INDEX_NORMAL &&
                                 BITSET_TEST(is_immediate, I->src[1].value);
               if (imm1 && !imm0) {
                  struct constant_info *info = _mesa_hash_table_u64_search(
                     constants, values[I->src[1].value]);
                  if (info && info->promoted) {
                     unsigned uniforms[4] = {0, info->uniform, 0,
                                             info->uniform};
                     if (m5_fcmpsel_mask_encodes(ctx, I, 0xa, uniforms)) {
                        agx_replace_src(
                           I, 1, agx_uniform(info->uniform, I->src[1].size));
                        agx_replace_src(
                           I, 3, agx_uniform(info->uniform, I->src[3].size));
                        continue;
                     }
                  }
               } else if (imm0 && !imm1 &&
                          I->src[0].size == AGX_SIZE_32 &&
                          !I->src[0].abs && !I->src[0].neg &&
                          I->src[1].type == AGX_INDEX_NORMAL &&
                          m5_fcmpsel_normal_f32(
                             values[I->src[0].value])) {
                  struct constant_info *info = _mesa_hash_table_u64_search(
                     constants, values[I->src[0].value]);
                  if (info && info->promoted) {
                     agx_instr swapped = *I;
                     agx_index ssrc[4] = {I->src[1], I->src[0], I->src[3],
                                          I->src[2]};
                     swapped.src = ssrc;
                     unsigned uniforms[4] = {0, info->uniform, 0,
                                             info->uniform};
                     if (m5_fcmpsel_mask_encodes(ctx, &swapped, 0xa,
                                                 uniforms)) {
                        agx_index tmp0 = I->src[0], tmp2 = I->src[2];
                        I->src[0] = I->src[1];
                        I->src[1] = tmp0;
                        I->src[2] = I->src[3];
                        I->src[3] = tmp2;
                        agx_replace_src(
                           I, 1, agx_uniform(info->uniform, I->src[1].size));
                        agx_replace_src(
                           I, 3, agx_uniform(info->uniform, I->src[3].size));
                        continue;
                     }
                  }
               }
            } else {
               unsigned avail = 0;
               unsigned uniforms[4] = {0};
               agx_foreach_ssa_src(I, s) {
                  if (!BITSET_TEST(is_immediate, I->src[s].value))
                     continue;
                  struct constant_info *info = _mesa_hash_table_u64_search(
                     constants, values[I->src[s].value]);
                  if (info && info->promoted) {
                     avail |= 1u << s;
                     uniforms[s] = info->uniform;
                  }
               }
               unsigned best = m5_fcmpsel_best_mask(ctx, I, avail, uniforms);
               if (best) {
                  u_foreach_bit(s, best) {
                     agx_replace_src(I, s,
                                     agx_uniform(uniforms[s], I->src[s].size));
                  }
                  continue;
               }
            }
         }
         agx_foreach_ssa_src(I, s) {
            if (!BITSET_TEST(is_immediate, I->src[s].value))
               continue;

            uint64_t raw_val = values[I->src[s].value];
            struct constant_info *info =
               _mesa_hash_table_u64_search(constants, raw_val);

            if (info && info->promoted &&
                constant_use_accepts_uniform(ctx, I, s,
                                             info->uniform, I->src[s].size,
                                             block_in_loop)) {
               agx_replace_src(I, s, agx_uniform(info->uniform, I->src[s].size));
               continue;
            }

            uint64_t eff_val;
            enum agx_size eff_sz;
            bool clear_mod;
            if (agx3_effective_float_const(ctx, I, s, raw_val, block_in_loop,
                                           &eff_val, &eff_sz, &clear_mod)) {
               struct constant_info *einfo =
                  _mesa_hash_table_u64_search(constants, eff_val);
               if (einfo && einfo->promoted &&
                   constant_use_accepts_uniform_effective(
                      ctx, I, s, einfo->uniform, eff_sz, clear_mod,
                      block_in_loop)) {
                  if (clear_mod) {
                     I->src[s].abs = false;
                     I->src[s].neg = false;
                  }
                  agx_replace_src(I, s, agx_uniform(einfo->uniform, eff_sz));
               }
            }
         }
      }
   }
}

void
agx_opt_promote_constants(agx_context *ctx)
{
   /* We do not promote constants in preambles since it's pointless and wastes
    * uniform slots.
    */
   if (ctx->is_preamble)
      return;

   void *memctx = ralloc_context(NULL);
   pass(ctx, memctx, false);
   ralloc_free(memctx);
}

/*
 * AGX3 constant materialization (agx_materialize_agx3_alu_constants) runs after
 * the ordinary round and moves immediates that no native form can read into
 * GPRs, e.g. the 0.25 multiplicand of Minecraft's RGSS fma(x, 0.25, -y). Apple
 * keeps such constants in uniforms. Promote those feeding a native AGX3B/AGX3C
 * float uniform-operand form, appending to the ordinary round's constant range
 * so the program keeps one contiguous rodata upload.
 */
void
agx_opt_promote_m5_float_constants(agx_context *ctx)
{
   const struct agx_rodata *rodata = &ctx->out->rodata;
   if (ctx->is_preamble ||
       (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C &&
        ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B) ||
       ctx->key->g17p_rodata_hint ||
       (rodata->size_16 &&
        ctx->out->push_count != rodata->base_uniform + rodata->size_16))
      return;

   void *memctx = ralloc_context(NULL);
   pass(ctx, memctx, true);
   ralloc_free(memctx);
}
