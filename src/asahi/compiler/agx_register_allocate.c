/*
 * Copyright 2021 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/bitset.h"
#include "util/macros.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_qsort.h"
#include "agx3_copy_core.h"
#include "agx_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_opcodes.h"
#include "shader_enums.h"

/* SSA-based register allocator */
struct phi_web_node {
   /* Parent index, or circular for root */
   uint32_t parent;

   /* If root, assigned register, or ~0 if no register assigned. */
   uint16_t reg;
   bool assigned;

   /* Rank, at most log2(n) so need ~5-bits */
   uint8_t rank;
};
static_assert(sizeof(struct phi_web_node) == 8, "packed");

static unsigned
phi_web_find(struct phi_web_node *web, unsigned x)
{
   if (web[x].parent == x) {
      /* Root */
      return x;
   } else {
      /* Search up the tree */
      unsigned root = x;
      while (web[root].parent != root)
         root = web[root].parent;

      /* Compress path. Second pass ensures O(1) memory usage. */
      while (web[x].parent != x) {
         unsigned temp = web[x].parent;
         web[x].parent = root;
         x = temp;
      }

      return root;
   }
}

static void
phi_web_union(struct phi_web_node *web, unsigned x, unsigned y)
{
   x = phi_web_find(web, x);
   y = phi_web_find(web, y);

   if (x == y)
      return;

   /* Union-by-rank: ensure x.rank >= y.rank */
   if (web[x].rank < web[y].rank) {
      SWAP(x, y);
   }

   web[y].parent = x;

   /* Increment rank if necessary */
   if (web[x].rank == web[y].rank) {
      web[x].rank++;
   }
}

struct ra_ctx {
   agx_context *shader;
   agx_block *block;
   agx_instr *instr;
   uint16_t *ssa_to_reg;
   uint8_t *ncomps;
   uint8_t *ncomps_unrounded;
   enum agx_size *sizes;
   enum ra_class *classes;
   BITSET_WORD *visited;
   BITSET_WORD *used_regs[RA_CLASSES];

   /* Were any sources killed early this instruction? We assert this is not true
    * when shuffling.
    */
   bool early_killed;

   /* Maintained while assigning registers. Count of registers required, i.e.
    * the maximum register assigned + 1.
    */
   unsigned *count[RA_CLASSES];

   /* For affinities */
   agx_instr **src_to_collect_phi;
   struct phi_web_node *phi_web;

   /* If bit i of used_regs is set, and register i is the first consecutive
    * register holding an SSA value, then reg_to_ssa[i] is the SSA index of the
    * value currently in register  i.
    *
    * Only for GPRs. We can add reg classes later if we have a use case.
    */
   uint32_t reg_to_ssa[AGX_NUM_REGS];

   /* Maximum number of registers that RA is allowed to use */
   unsigned bound[RA_CLASSES];

   /* SSA values that must begin in G17P's corpus-grounded low store bank. */
   BITSET_WORD *low_gpr;
   unsigned tile_gpr_limit;

   /* SSA values read by G17P's seven-bit texture COPY/CEM source fields. */
   BITSET_WORD *texture_gpr;

   /* SSA values read by G17P's 192-half f32log2 operand domain. */
   BITSET_WORD *log2_gpr;

   /* SSA values consumed by the AGX3B/C extract_imm32 native form, whose
    * destination and register-pair sources are bounded to halves 0..191. */
   BITSET_WORD *alu192_gpr;

   /* SSA coordinates that must stay above CEM's fixed scratch register bank
    * or a fully occupied MRT store bank. */
   BITSET_WORD *high_gpr;

   /* Values that must be allocated below half 128: coordinates of a
    * cube-array sample with a register LOD (the fused layer/face/LOD
    * PACK_SMPIR operand carries a seven-bit layer register). */
   BITSET_WORD *tex_low128;
};

/*
 * RA treats the nesting counter, the divergent shuffle temporary, and the
 * spiller temporaries as alive throughout if used anywhere. This could be
 * optimized. Using a single power-of-two reserved region at the start ensures
 * these registers are never shuffled.
 */
static unsigned
reserved_size(agx_context *ctx)
{
   return agx_reserved_registers(ctx);
}

UNUSED static void
print_reg_file(struct ra_ctx *rctx, FILE *fp)
{
   unsigned reserved = reserved_size(rctx->shader);

   /* Dump the contents */
   for (unsigned i = reserved; i < rctx->bound[RA_GPR]; ++i) {
      if (BITSET_TEST(rctx->used_regs[RA_GPR], i)) {
         uint32_t ssa = rctx->reg_to_ssa[i];
         unsigned n = rctx->ncomps[ssa];
         fprintf(fp, "h%u...%u: %u\n", i, i + n - 1, ssa);
         i += (n - 1);
      }
   }
   fprintf(fp, "\n");

   /* Dump a visualization of the sizes to understand what live range
    * splitting is up against.
    */
   for (unsigned i = 0; i < rctx->bound[RA_GPR]; ++i) {
      /* Space out 16-bit vec4s */
      if (i && (i % 4) == 0) {
         fprintf(fp, " ");
      }

      if (i < reserved) {
         fprintf(fp, "-");
      } else if (BITSET_TEST(rctx->used_regs[RA_GPR], i)) {
         uint32_t ssa = rctx->reg_to_ssa[i];
         unsigned n = rctx->ncomps[ssa];
         for (unsigned j = 0; j < n; ++j) {
            assert(n < 10);
            fprintf(fp, "%u", n);
         }

         i += (n - 1);
      } else {
         fprintf(fp, ".");
      }
   }
   fprintf(fp, "\n\n");
}

enum agx_size
agx_split_width(const agx_instr *I)
{
   enum agx_size width = ~0;

   agx_foreach_dest(I, d) {
      if (I->dest[d].type == AGX_INDEX_NULL)
         continue;
      else if (width != ~0)
         assert(width == I->dest[d].size);
      else
         width = I->dest[d].size;
   }

   assert(width != ~0 && "should have been DCE'd");
   return width;
}

/*
 * Calculate register demand in 16-bit registers, while gathering widths and
 * classes. Becuase we allocate in SSA, this calculation is exact in
 * linear-time. Depends on liveness information.
 */
static unsigned
agx_calc_register_demand(agx_context *ctx, bool remat)
{
   /* Print detailed demand calculation, helpful to debug spilling */
   bool debug = false;

   if (debug) {
      agx_print_shader(ctx, stdout);
   }

   uint8_t *widths = calloc(ctx->alloc, sizeof(uint8_t));
   enum ra_class *classes = calloc(ctx->alloc, sizeof(enum ra_class));

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && remat)
         continue;

      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;
         assert(widths[v] == 0 && "broken SSA");
         /* Round up vectors for easier live range splitting */
         widths[v] = util_next_power_of_two(agx_index_size_16(I->dest[d]));
         classes[v] = ra_class_for_index(I->dest[d]);
      }
   }

   /* Calculate demand at the start of each block based on live-in, then update
    * for each instruction processed. Calculate rolling maximum.
    */
   unsigned max_demand = 0;

   agx_foreach_block(ctx, block) {
      unsigned demand = reserved_size(ctx);

      /* Everything live-in */
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
         if (classes[i] == RA_GPR)
            demand += widths[i];
      }

      max_demand = MAX2(demand, max_demand);

      /* To handle late-kill sources, this counter tracks the number of
       * registers to be freed after 1 extra instruction.
       */
      unsigned late_kill_count = 0;

      if (debug) {
         printf("\n");
      }

      agx_foreach_instr_in_block(block, I) {
         /* Phis happen in parallel and are already accounted for in the live-in
          * set, just skip them so we don't double count.
          */
         if (I->op == AGX_OPCODE_PHI)
            continue;

         if (I->op == AGX_OPCODE_MOV_IMM && remat)
            continue;

         if (debug) {
            printf("%u: ", demand);
            agx_print_instr(I, stdout);
         }

         if (I->op == AGX_OPCODE_PRELOAD) {
            unsigned size = agx_size_align_16(I->src[0].size);
            max_demand = MAX2(max_demand, I->src[0].value + size);
         } else if (I->op == AGX_OPCODE_EXPORT) {
            unsigned size = agx_size_align_16(I->src[0].size);
            max_demand = MAX2(max_demand, I->imm + size);
         }

         /* Handle late-kill registers from last instruction */
         demand -= late_kill_count;
         late_kill_count = 0;

         /* Late-kill sources the first time we see them. This simplifies RA. We
          * could optimize to early-kill in some situations if we wanted.
          */
         agx_foreach_src(I, s) {
            if (!I->src[s].kill)
               continue;
            assert(I->src[s].type == AGX_INDEX_NORMAL);
            if (ra_class_for_index(I->src[s]) != RA_GPR)
               continue;

            bool skip = false;

            for (unsigned backwards = 0; backwards < s; ++backwards) {
               if (agx_is_equiv(I->src[backwards], I->src[s])) {
                  skip = true;
                  break;
               }
            }

            if (!skip)
               late_kill_count += widths[I->src[s].value];
         }

         /* Make destinations live */
         agx_foreach_ssa_dest(I, d) {
            if (ra_class_for_index(I->dest[d]) != RA_GPR)
               continue;

            /* Live range splits allocate at power-of-two granularity. Round up
             * destination sizes (temporarily) to powers-of-two.
             */
            unsigned real_width = widths[I->dest[d].value];
            unsigned pot_width = util_next_power_of_two(real_width);

            demand += pot_width;
            late_kill_count += (pot_width - real_width);
         }

         max_demand = MAX2(demand, max_demand);
      }

      demand -= late_kill_count;
   }

   free(widths);
   free(classes);
   return max_demand;
}

static bool
find_regs_simple(struct ra_ctx *rctx, enum ra_class cls, unsigned count,
                 unsigned align, unsigned minimum, unsigned limit,
                 unsigned *out)
{
   for (unsigned reg = ALIGN_POT(minimum, align); reg + count <= limit;
        reg += align) {
      if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count)) {
         *out = reg;
         return true;
      }
   }

   return false;
}

static unsigned
dest_limit(const struct ra_ctx *rctx, const agx_instr *I, unsigned d)
{
   enum ra_class cls = ra_class_for_index(I->dest[d]);
   unsigned limit = rctx->bound[cls];
   /* AGX3B/C TEX encodes a seven-bit half-register destination, for image
    * reads as for texture reads. Coordinate and other staged sources are
    * bounded separately through texture_gpr below. */
   if ((rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
        rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) &&
       (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
        I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD))
      limit = MIN2(limit, 128);
   /* A move from the uniform file packs to a compact COPY on G17P, which
    * names a seven-bit destination like the half COPY. Other instructions
    * can still allocate the full register file. */
   if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM)
      limit = MIN2(limit, AGX3_COPY_REG16_DEST_HALVES);
   if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       BITSET_TEST(rctx->low_gpr, I->dest[d].value))
      limit = MIN2(limit, rctx->tile_gpr_limit);
   if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ra_class_for_index(I->dest[d]) == RA_GPR &&
       BITSET_TEST(rctx->texture_gpr, I->dest[d].value))
      limit = MIN2(limit, 128);
   /* The AGX3C stream packer accepts direct coordinate bases through half
    * 60. Keep the complete coordinate vector in the low bank, including
    * after an overlapping TEX destination evicts a still-live value. */
   if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
       ra_class_for_index(I->dest[d]) == RA_GPR &&
       BITSET_TEST(rctx->texture_gpr, I->dest[d].value))
      limit = MIN2(limit, 64);
   if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ra_class_for_index(I->dest[d]) == RA_GPR &&
       (I->op == AGX_OPCODE_LOG2 ||
        BITSET_TEST(rctx->log2_gpr, I->dest[d].value)))
      limit = MIN2(limit, 192);
   if ((rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
        rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) &&
       ra_class_for_index(I->dest[d]) == RA_GPR &&
       BITSET_TEST(rctx->alu192_gpr, I->dest[d].value))
      limit = MIN2(limit, 192);
   if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ra_class_for_index(I->dest[d]) == RA_GPR &&
       rctx->tex_low128 &&
       BITSET_TEST(rctx->tex_low128, I->dest[d].value))
      limit = MIN2(limit, 128);
   return limit;
}

static unsigned
dest_minimum(const struct ra_ctx *rctx, const agx_instr *I, unsigned d)
{
   if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ra_class_for_index(I->dest[d]) == RA_GPR &&
       BITSET_TEST(rctx->high_gpr, I->dest[d].value))
      return 16;

   return 0;
}

static bool
ssa_has_bank_constraint(const struct ra_ctx *rctx, unsigned ssa)
{
   return BITSET_TEST(rctx->low_gpr, ssa) ||
          BITSET_TEST(rctx->texture_gpr, ssa) ||
          BITSET_TEST(rctx->log2_gpr, ssa) ||
          BITSET_TEST(rctx->alu192_gpr, ssa) ||
          BITSET_TEST(rctx->high_gpr, ssa);
}

static bool
region_has_bank_constrained_value(const struct ra_ctx *rctx, unsigned base,
                                  unsigned size)
{
   for (unsigned reg = reserved_size(rctx->shader);
        reg < rctx->bound[RA_GPR];) {
      if (!BITSET_TEST(rctx->used_regs[RA_GPR], reg)) {
         ++reg;
         continue;
      }

      unsigned ssa = rctx->reg_to_ssa[reg];
      unsigned width = rctx->ncomps[ssa];
      assert(width && rctx->ssa_to_reg[ssa] == reg);
      if (reg < base + size && reg + width > base &&
          ssa_has_bank_constraint(rctx, ssa))
         return true;

      reg += width;
   }

   return false;
}

/*
 * Search the register file for the best contiguous aligned region of the given
 * size to evict when shuffling registers. The region must not contain any
 * register marked in the passed bitset.
 *
 * As a hint, this also takes in the set of registers from killed sources passed
 * to this instruction. These should be deprioritized, since they are more
 * expensive to use (extra moves to shuffle the contents away).
 *
 * Precondition: such a region exists.
 *
 * Postcondition: at least one register in the returned region is already free.
 */
static unsigned
find_best_region_to_evict(struct ra_ctx *rctx, unsigned size,
                          BITSET_WORD *already_evicted, unsigned cap)
{
   assert(util_is_power_of_two_or_zero(size) && "precondition");
   assert((rctx->bound[RA_GPR] % size) == 0 &&
          "register file size must be aligned to the maximum vector size");

   /* Useful for testing RA */
   bool invert = false;

   unsigned best_base = ~0;
   unsigned best_moves = invert ? 0 : ~0;
   unsigned bound = MIN2(cap, rctx->bound[RA_GPR]);

   for (unsigned base = 0; base + size <= bound; base += size) {
      /* The first k registers are preallocated and unevictable, so must be
       * skipped. By itself, this does not pose a problem. We are allocating n
       * registers, but this region has at most n-k free.  Since there are at
       * least n free registers total, there is at least k free registers
       * outside this region. Choose any such free register. The region
       * containing it has at most n-1 occupied registers. In the worst case,
       * n-k of those registers are are moved to the beginning region and the
       * remaining (n-1)-(n-k) = k-1 registers are moved to the k-1 free
       * registers in other regions, given there are k free registers total.
       * These recursive shuffles work out because everything is power-of-two
       * sized and naturally aligned, so the sizes shuffled are strictly
       * descending. So, we do not need extra registers to handle "single
       * region" unevictability.
       */
      if (base < reserved_size(rctx->shader))
         continue;

      /* Do not evict the same register multiple times. It's not necessary since
       * we're just shuffling, there are enough free registers elsewhere.
       */
      if (BITSET_TEST_COUNT(already_evicted, base, size))
         continue;

      /* Keep constrained values in their assigned bank across live-range
       * splitting. Otherwise a later destination can relocate a valid TEX
       * coordinate above the seven-bit COPY source range. */
      if (region_has_bank_constrained_value(rctx, base, size))
         continue;

      /* Estimate the number of moves required if we pick this region */
      unsigned moves = 0;
      bool any_free = false;

      for (unsigned reg = base; reg < base + size; ++reg) {
         /* We need a move for each blocked register (TODO: we only need a
          * single move for 32-bit pairs, could optimize to use that instead.)
          */
         if (BITSET_TEST(rctx->used_regs[RA_GPR], reg))
            moves++;
         else
            any_free = true;
      }

      /* Pick the region requiring fewest moves as a heuristic. Regions with no
       * free registers are skipped, since the recursive splitting algorithm
       * requires at least one free register.
       */
      if (any_free && ((moves < best_moves) ^ invert)) {
         best_moves = moves;
         best_base = base;
      }
   }

   /* A capped search is a preference, not a requirement: the caller only
    * narrows the file so a half victim's relocation stays inside the seven-bit
    * COPY destination.  If nothing fits down there, fall back to the whole
    * file rather than failing allocation outright. */
   if (best_base == ~0u && bound < rctx->bound[RA_GPR])
      return find_best_region_to_evict(rctx, size, already_evicted, ~0u);

   assert(best_base < rctx->bound[RA_GPR] &&
          "not enough registers (should have spilled already)");
   return best_base;
}

static void
set_ssa_to_reg(struct ra_ctx *rctx, unsigned ssa, unsigned reg)
{
   enum ra_class cls = rctx->classes[ssa];
   *(rctx->count[cls]) = MAX2(*(rctx->count[cls]), reg + rctx->ncomps[ssa]);

   rctx->ssa_to_reg[ssa] = reg;

   if (cls == RA_GPR) {
      rctx->reg_to_ssa[reg] = ssa;
   }
}

/*
 * Insert parallel copies to move an SSA variable `var` to a new register
 * `new_reg`. This may require scalarizing.
 */
static void
insert_copy(struct ra_ctx *rctx, struct util_dynarray *copies, unsigned new_reg,
            unsigned var)
{
   enum agx_size size = rctx->sizes[var];
   unsigned align = agx_size_align_16(size);

   for (unsigned i = 0; i < rctx->ncomps[var]; i += align) {
      struct agx_copy copy = {
         .dest = new_reg + i,
         .src = agx_register(rctx->ssa_to_reg[var] + i, size),
      };

      assert((copy.dest % align) == 0 && "new dest must be aligned");
      assert((copy.src.value % align) == 0 && "src must be aligned");
      util_dynarray_append(copies, copy);
   }
}

/* Chooses a region of `count` halves inside [minimum, limit) that
 * assign_regs_by_copying() can free by relocating whole values.  Returns false
 * when no such region exists, which the caller retries with the half-victim
 * restriction lifted before it gives up. */
static bool
find_constrained_region(struct ra_ctx *rctx, unsigned count, unsigned minimum,
                        unsigned limit, bool avoid_half_copies,
                        unsigned *base_out, unsigned *span_out)
{
   unsigned best = ~0u, best_moves = ~0u, best_span = 0;

   /* agx3_copy_encode_reg16() refuses a destination at or above half 128, so a
    * half victim is only awkward on a register file that actually reaches that
    * far; below it the restriction rejects regions to avoid a copy that cannot
    * exist.  Where it does apply it is a preference: find_best_region_to_evict()
    * keeps the relocation encodable, and the caller retries without it. */
   bool avoid_half = avoid_half_copies &&
                     rctx->bound[RA_GPR] > AGX3_COPY_REG16_DEST_HALVES;

   /* RA vectors are naturally aligned powers of two, at most 16 halves.
    * A result may overlap a larger live vector. Evict that whole vector,
    * rather than interpreting one of its interior halves as another SSA. */
   for (unsigned span = count; span <= 16; span *= 2) {
      for (unsigned base = 0; base + span <= limit; base += span) {
         if (base < reserved_size(rctx->shader))
            continue;
         if (base < minimum)
            continue;
         unsigned moves = 0;
         bool valid = true;
         for (unsigned reg = reserved_size(rctx->shader); reg < limit;) {
            if (!BITSET_TEST(rctx->used_regs[RA_GPR], reg)) {
               ++reg;
               continue;
            }
            unsigned ssa = rctx->reg_to_ssa[reg];
            unsigned width = rctx->ncomps[ssa];
            assert(width && rctx->ssa_to_reg[ssa] == reg);
            if (reg < base + span && reg + width > base) {
               /* G17P's grounded half COPY has a seven-bit destination. A
                * constrained result shuffle cannot preserve a half victim in
                * the high bank, so choose another initial victim region. */
               if (ssa_has_bank_constraint(rctx, ssa) ||
                   (avoid_half && rctx->sizes[ssa] == AGX_SIZE_16)) {
                  valid = false;
                  break;
               }
               if (reg < base || reg + width > base + span) {
                  valid = false;
                  break;
               }
               moves += width / agx_size_align_16(rctx->sizes[ssa]);
            }
            reg += width;
         }
         if (valid && moves < best_moves) {
            best = base;
            best_moves = moves;
            best_span = span;
         }
      }
      /* Prefer the smallest whole-value region before minimizing copies.
       * Otherwise a cheap wider victim can leave all free halves trapped
       * in the reserved prefix and the result's partially occupied block,
       * with no movable region large enough to relocate that victim. */
      if (best != ~0u)
         break;
   }

   if (best >= limit || !best_span)
      return false;

   *span_out = best_span;
   *base_out = best;
   return true;
}

static unsigned
assign_regs_by_copying(struct ra_ctx *rctx, agx_index dest, const agx_instr *I,
                       struct util_dynarray *copies, unsigned minimum,
                       unsigned limit)
{
   BITSET_DECLARE(clobbered, AGX_NUM_REGS) = {0};
   assert(dest.type == AGX_INDEX_NORMAL);

   /* Initialize the worklist with the variable we're assigning */
   unsigned blocked_vars[16] = {dest.value};
   size_t nr_blocked = 1;

   if (minimum > 0 || limit < rctx->bound[RA_GPR]) {
      unsigned count = rctx->ncomps[dest.value], span, base;
      bool agx3b =
         I != NULL && rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B;

      /* Prefer a region with no half victim: relocating one is bounded by the
       * seven-bit COPY destination.  When the constrained window holds nothing
       * else -- eight-target MRT packs the low bank solid -- take the half
       * victim anyway and let find_best_region_to_evict() keep its new home
       * under AGX3_COPY_REG16_DEST_HALVES. */
      bool found =
         find_constrained_region(rctx, count, minimum, limit, agx3b, &base,
                                 &span) ||
         (agx3b && find_constrained_region(rctx, count, minimum, limit, false,
                                           &base, &span));

      /* The tile-store bank (agx3_tile_store_bank()) is sized per colour
       * target, one live payload each. A fragment can hold two payloads for
       * the same target at once -- a vec4 stored on one path while another
       * path's vec4 is still live, as dEQP-VK.glsl.opaque_type_indexing.
       * sampler.*.fragment does -- and with the reserved prefix a 16-half
       * bank then holds only one of them. The bank is a native placement
       * preference, not an encoding bound (agx3_tile_value_ok() takes any
       * half below 256), and Apple's own single-target fragments store from
       * halves up to 31 (id_blend_4x stores RGBA8 from half 28). Widen to
       * the 32- and then the 64-half bank native multi-target fragments use
       * before giving up, instead of aborting the compile. Only a shader
       * that would otherwise abort here takes this path. */
      for (unsigned wide = 32; !found && agx3b && wide <= 64; wide *= 2) {
         const bool tile_bank =
            BITSET_TEST(rctx->low_gpr, dest.value) &&
            limit == rctx->tile_gpr_limit;
         if (!tile_bank || limit >= wide || wide > rctx->bound[RA_GPR])
            continue;
         found = find_constrained_region(rctx, count, minimum, wide, true,
                                         &base, &span) ||
                 find_constrained_region(rctx, count, minimum, wide, false,
                                         &base, &span);
      }

      if (!found) {
         /* No legal placement exists. Never write through an unset base --
          * it feeds BITSET_SET_COUNT() and reg_to_ssa[] -- and never emit the
          * illegal placement either: record the failure, let the ordinary
          * eviction below place the value anywhere so allocation finishes
          * consistently, and let agx_compile_function_nir() refuse the
          * shader through its normal error path. */
         rctx->shader->ra_failed = true;
         goto unconstrained;
      }
      nr_blocked = 0;
      for (unsigned reg = base; reg < base + span;) {
         if (!BITSET_TEST(rctx->used_regs[RA_GPR], reg)) {
            ++reg;
            continue;
         }
         unsigned ssa = rctx->reg_to_ssa[reg];
         unsigned width = rctx->ncomps[ssa];
         assert(rctx->ssa_to_reg[ssa] == reg && reg + width <= base + span);
         assert(nr_blocked < ARRAY_SIZE(blocked_vars));
         blocked_vars[nr_blocked++] = ssa;
         BITSET_CLEAR_COUNT(rctx->used_regs[RA_GPR], reg, width);
         reg += width;
      }
      /* Only reserve the actual result. Freed excess halves of a larger
       * victim remain available to the shuffle. This leaves enough total
       * free space even when the low bank started completely full. Copies
       * execute in parallel before I, preserving every victim's old value. */
      BITSET_SET_COUNT(rctx->used_regs[RA_GPR], base, count);
      BITSET_SET_COUNT(clobbered, base, count);
      set_ssa_to_reg(rctx, dest.value, base);
   }

unconstrained:
   while (nr_blocked > 0) {
      /* Grab the largest var. TODO: Consider not writing O(N^2) code. */
      uint32_t ssa = ~0, nr = 0, chosen_idx = ~0;
      for (unsigned i = 0; i < nr_blocked; ++i) {
         uint32_t this_ssa = blocked_vars[i];
         uint32_t this_nr = rctx->ncomps[this_ssa];

         if (this_nr > nr) {
            nr = this_nr;
            ssa = this_ssa;
            chosen_idx = i;
         }
      }

      assert(ssa != ~0 && nr > 0 && "must have found something");
      assert(chosen_idx < nr_blocked && "must have found something");

      /* Pop it from the work list by swapping in the last element */
      blocked_vars[chosen_idx] = blocked_vars[--nr_blocked];

      /* We need to shuffle some variables to make room. Look for a range of
       * the register file that is partially blocked.
       */
      /* Every iteration but the first emits insert_copy() for this value.  A
       * 16-bit copy has a seven-bit destination, so its new home must stay
       * below AGX3_COPY_REG16_DEST_HALVES on a file that reaches that far. */
      unsigned cap = ~0u;
      if (ssa != dest.value && rctx->sizes[ssa] == AGX_SIZE_16 &&
          rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B)
         cap = AGX3_COPY_REG16_DEST_HALVES;

      unsigned new_reg = find_best_region_to_evict(rctx, nr, clobbered, cap);

      /* Blocked registers need to get reassigned. Add them to the worklist. */
      for (unsigned i = 0; i < nr; ++i) {
         if (BITSET_TEST(rctx->used_regs[RA_GPR], new_reg + i)) {
            unsigned blocked_reg = new_reg + i;
            uint32_t blocked_ssa = rctx->reg_to_ssa[blocked_reg];
            uint32_t blocked_nr = rctx->ncomps[blocked_ssa];

            assert(blocked_nr >= 1 && "must be assigned");

            blocked_vars[nr_blocked++] = blocked_ssa;
            assert(
               rctx->ssa_to_reg[blocked_ssa] == blocked_reg &&
               "variable must start within the range, since vectors are limited");

            for (unsigned j = 0; j < blocked_nr; ++j) {
               assert(
                  BITSET_TEST(rctx->used_regs[RA_GPR], new_reg + i + j) &&
                  "variable is allocated contiguous and vectors are limited, "
                  "so evicted in full");
            }

            /* Skip to the next variable */
            i += blocked_nr - 1;
         }
      }

      /* We are going to allocate to this range, so it is now fully used. Mark
       * it as such so we don't reassign here later.
       */
      BITSET_SET_COUNT(rctx->used_regs[RA_GPR], new_reg, nr);

      /* The first iteration is special: it is the original allocation of a
       * variable. All subsequent iterations pick a new register for a blocked
       * variable. For those, copy the blocked variable to its new register.
       */
      if (ssa != dest.value) {
         insert_copy(rctx, copies, new_reg, ssa);
      }

      /* Mark down the set of clobbered registers, so that killed sources may be
       * handled correctly later.
       */
      BITSET_SET_COUNT(clobbered, new_reg, nr);

      /* Update bookkeeping for this variable */
      set_ssa_to_reg(rctx, ssa, new_reg);
   }

   return rctx->ssa_to_reg[dest.value];
}

static int
sort_by_size(const void *a_, const void *b_, void *sizes_)
{
   const enum agx_size *sizes = sizes_;
   const unsigned *a = a_, *b = b_;

   return sizes[*b] - sizes[*a];
}

/*
 * When shuffling registers to assign a phi destination, we can't simply insert
 * the required moves before the phi, since phis happen in parallel along the
 * edge. Instead, there are two cases:
 *
 * 1. The source of the copy is the destination of a phi. Since we are
 *    emitting shuffle code, there will be no more reads of that destination
 *    with the old register. Since the phis all happen in parallel and writes
 *    precede reads, there was no previous read of that destination either. So
 *    the old destination is dead. Just replace the phi's destination with the
 *    moves's destination instead.
 *
 * 2. Otherwise, the source of the copy is a live-in value, since it's
 *    live when assigning phis at the start of a block but it is not a phi.
 *    If we move in parallel with the phi, the phi will still read the correct
 *    old register regardless and the destinations can't alias. So, insert a phi
 *    to do the copy in parallel along the incoming edges.
 *
 * The copies are one parallel move that insert_copy() scalarized: a vector
 * value moves as one copy per component, padding included. Each copy is
 * therefore matched against the whole register range a phi defined before
 * this shuffle, and that phi is moved once. Matching only a phi's base
 * register moved a vector phi with its first component and then failed to
 * recognise the rest, which went down the live-in path: a second phi wrote
 * the same registers again from whatever the predecessor held there -- a
 * duplicate parallel-copy destination, or without assertions a clobbered
 * value. Phis not yet given a register (the one being allocated and those
 * after it) cannot hold a moved value. agx_as_register() of one is an
 * assertion failure, and without assertions a comparison against a stale
 * register field that can silently drop a copy.
 */
static void
agx_emit_moves_before_phi(struct ra_ctx *rctx, agx_block *block,
                          const struct agx_copy *copies, unsigned nr_copies)
{
   struct phi_def {
      agx_instr *phi;
      unsigned base, width, new_base;
      bool moved;
   };
   struct util_dynarray defs = UTIL_DYNARRAY_INIT;

   agx_foreach_phi_in_block(block, phi) {
      const agx_index d = phi->dest[0];
      struct phi_def def = {.phi = phi};

      if (d.memory)
         continue;

      if (d.type == AGX_INDEX_REGISTER) {
         /* A move inserted by case 2 for an earlier shuffle of this block */
         def.base = d.value;
         def.width = agx_index_size_16(d);
      } else if (d.type == AGX_INDEX_NORMAL && d.has_reg) {
         def.base = d.reg;
         def.width = MAX2(rctx->ncomps[d.value], agx_index_size_16(d));
      } else {
         continue;
      }

      util_dynarray_append(&defs, def);
   }

   for (unsigned i = 0; i < nr_copies; ++i) {
      const struct agx_copy *copy = &copies[i];
      assert(!copy->dest_mem && !copy->src.memory && "no memory shuffles");
      assert(copy->src.type == AGX_INDEX_REGISTER);

      struct phi_def *match = NULL;
      util_dynarray_foreach(&defs, struct phi_def, def) {
         if (copy->src.value >= def->base &&
             copy->src.value < def->base + def->width) {
            match = def;
            break;
         }
      }

      if (match) {
         const unsigned offset = copy->src.value - match->base;
         assert(copy->dest >= offset);
         const unsigned new_base = copy->dest - offset;

         assert((!match->moved || match->new_base == new_base) &&
                "components of one value move together");
         match->new_base = new_base;
         match->moved = true;
         continue;
      }

      /* There wasn't such a phi, so it's live-in. Insert a phi instead. */
      agx_builder b = agx_init_builder(rctx->shader, agx_before_block(block));

      agx_instr *phi = agx_phi_to(&b, agx_register_like(copy->dest, copy->src),
                                  agx_num_predecessors(block));
      assert(!copy->src.kill);

      agx_foreach_src(phi, s) {
         phi->src[s] = copy->src;
      }
   }

   util_dynarray_foreach(&defs, struct phi_def, def) {
      if (!def->moved)
         continue;

      if (def->phi->dest[0].type == AGX_INDEX_REGISTER)
         def->phi->dest[0].value = def->new_base;
      else
         def->phi->dest[0].reg = def->new_base;
   }

   util_dynarray_fini(&defs);
}

static unsigned
find_regs(struct ra_ctx *rctx, agx_instr *I, unsigned dest_idx, unsigned count,
          unsigned align)
{
   unsigned reg;
   assert(count == align);

   enum ra_class cls = ra_class_for_index(I->dest[dest_idx]);
   unsigned minimum = dest_minimum(rctx, I, dest_idx);
   unsigned limit = dest_limit(rctx, I, dest_idx);

   if (find_regs_simple(rctx, cls, count, align, minimum, limit, &reg)) {
      return reg;
   } else {
      assert(!rctx->early_killed && "no live range splits with early kill");
      assert(cls == RA_GPR && "no memory live range splits");

      struct util_dynarray copies = UTIL_DYNARRAY_INIT;

      reg = assign_regs_by_copying(rctx, I->dest[dest_idx], I, &copies,
                                   minimum, limit);

      /* Insert the necessary copies. Phis need special handling since we can't
       * insert instructions before the phi.
       */
      if (I->op == AGX_OPCODE_PHI) {
         agx_emit_moves_before_phi(
            rctx, rctx->block, copies.data,
            util_dynarray_num_elements(&copies, struct agx_copy));
      } else {
         agx_builder b = agx_init_builder(rctx->shader, agx_before_instr(I));
         agx_emit_parallel_copies(
            &b, copies.data,
            util_dynarray_num_elements(&copies, struct agx_copy));
      }

      util_dynarray_fini(&copies);

      /* assign_regs asserts this is cleared, so clear to be reassigned */
      BITSET_CLEAR_COUNT(rctx->used_regs[cls], reg, count);
      return reg;
   }
}

static uint32_t
search_ssa_to_reg_out(struct ra_ctx *ctx, struct agx_block *blk,
                      enum ra_class cls, unsigned ssa)
{
   for (unsigned reg = 0; reg < ctx->bound[cls]; ++reg) {
      if (blk->reg_to_ssa_out[cls][reg] == ssa)
         return reg;
   }

   UNREACHABLE("variable not defined in block");
}

/*
 * Loop over live-in values at the start of the block and mark their registers
 * as in-use. We process blocks in dominance order, so this handles everything
 * but loop headers.
 *
 * For loop headers, this handles the forward edges but not the back edge.
 * However, that's okay: we don't want to reserve the registers that are
 * defined within the loop, because then we'd get a contradiction. Instead we
 * leave them available and then they become fixed points of a sort.
 */
static void
reserve_live_in(struct ra_ctx *rctx)
{
   /* If there are no predecessors, there is nothing live-in */
   unsigned nr_preds = agx_num_predecessors(rctx->block);
   if (nr_preds == 0)
      return;

   agx_builder b =
      agx_init_builder(rctx->shader, agx_before_block(rctx->block));

   U_SPARSE_BITSET_FOREACH_SET(&rctx->block->live_in, i) {
      /* Skip values defined in loops when processing the loop header */
      if (!BITSET_TEST(rctx->visited, i))
         continue;

      unsigned base;
      enum ra_class cls = rctx->classes[i];
      enum agx_size size = rctx->sizes[i];

      /* We need to use the unrounded channel count, since the extra padding
       * will be uninitialized and would fail RA validation.
       */
      unsigned channels = rctx->ncomps_unrounded[i] / agx_size_align_16(size);

      /* If we split live ranges, the variable might be defined differently at
       * the end of each predecessor. Join them together with a phi inserted at
       * the start of the block.
       */
      if (nr_preds > 1) {
         /* We'll fill in the destination after, to coalesce one of the moves */
         agx_instr *phi = agx_phi_to(&b, agx_null(), nr_preds);

         agx_foreach_predecessor(rctx->block, pred) {
            unsigned pred_idx = agx_predecessor_index(rctx->block, *pred);

            phi->src[pred_idx] = agx_get_vec_index(i, size, channels);
            phi->src[pred_idx].memory = cls == RA_MEM;

            if ((*pred)->reg_to_ssa_out[cls] == NULL) {
               /* If this is a loop header, we don't know where the register
                * will end up. So, we create a phi conservatively but don't fill
                * it in until the end of the loop. Stash in the information
                * we'll need to fill in the real register later.
                */
               assert(rctx->block->loop_header);
            } else {
               /* Otherwise, we can build the phi now */
               phi->src[pred_idx].reg =
                  search_ssa_to_reg_out(rctx, *pred, cls, i);
               phi->src[pred_idx].has_reg = true;
            }
         }

         /* Pick the phi destination to coalesce a move. Predecessor ordering is
          * stable, so this means all live-in values get their registers from a
          * particular predecessor. That means that such a register allocation
          * is valid here, because it was valid in the predecessor.
          */
         assert(phi->src[0].has_reg && "not loop source");
         phi->dest[0] = phi->src[0];
         base = phi->dest[0].reg;
      } else {
         /* If we don't emit a phi, there is already a unique register */
         assert(nr_preds == 1);

         agx_block **pred = util_dynarray_begin(&rctx->block->predecessors);
         /* TODO: Flip logic to eliminate the search */
         base = search_ssa_to_reg_out(rctx, *pred, cls, i);
      }

      set_ssa_to_reg(rctx, i, base);

      for (unsigned j = 0; j < rctx->ncomps[i]; ++j) {
         BITSET_SET(rctx->used_regs[cls], base + j);
      }
   }
}

static void
assign_regs(struct ra_ctx *rctx, agx_index v, unsigned reg)
{
   enum ra_class cls = ra_class_for_index(v);
   assert(reg < rctx->bound[cls] && "must not overflow register file");
   assert(v.type == AGX_INDEX_NORMAL && "only SSA gets registers allocated");
   set_ssa_to_reg(rctx, v.value, reg);

   assert(!BITSET_TEST(rctx->visited, v.value) && "SSA violated");
   BITSET_SET(rctx->visited, v.value);

   unsigned nr = rctx->ncomps[v.value];
   assert(nr >= 1);
   assert(!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, nr) &&
          "no interference");

   BITSET_SET_COUNT(rctx->used_regs[cls], reg, nr);

   /* Phi webs need to remember which register they're assigned to */
   struct phi_web_node *node =
      &rctx->phi_web[phi_web_find(rctx->phi_web, v.value)];

   if (!node->assigned) {
      node->reg = reg;
      node->assigned = true;
   }
}

static void
agx_set_sources(struct ra_ctx *rctx, agx_instr *I)
{
   assert(I->op != AGX_OPCODE_PHI);

   agx_foreach_ssa_src(I, s) {
      assert(BITSET_TEST(rctx->visited, I->src[s].value) && "no phis");

      I->src[s].reg = rctx->ssa_to_reg[I->src[s].value];
      I->src[s].has_reg = true;
   }
}

static void
agx_set_dests(struct ra_ctx *rctx, agx_instr *I)
{
   agx_foreach_ssa_dest(I, s) {
      I->dest[s].reg = rctx->ssa_to_reg[I->dest[s].value];
      I->dest[s].has_reg = true;
   }
}

static unsigned
affinity_base_of_collect(struct ra_ctx *rctx, agx_instr *collect, unsigned src)
{
   unsigned src_reg = rctx->ssa_to_reg[collect->src[src].value];
   unsigned src_offset = src * agx_size_align_16(collect->src[src].size);

   if (src_reg >= src_offset)
      return src_reg - src_offset;
   else
      return ~0;
}

static bool
try_coalesce_with(struct ra_ctx *rctx, agx_index ssa, unsigned count,
                  bool may_be_unvisited, unsigned *out)
{
   assert(ssa.type == AGX_INDEX_NORMAL);
   if (!BITSET_TEST(rctx->visited, ssa.value)) {
      assert(may_be_unvisited);
      return false;
   }

   unsigned base = rctx->ssa_to_reg[ssa.value];
   enum ra_class cls = ra_class_for_index(ssa);

   if (BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
      return false;

   assert(base + count <= rctx->bound[cls] && "invariant");
   *out = base;
   return true;
}

/*
 * A destination with a G17P bank constraint (e.g. a colour tile-store payload,
 * limited to the tile-store bank by agx3_tile_store_bank()) used to skip every
 * affinity heuristic and take the lowest free region. For the ordinary packed
 * RGBA8 payload, `collect(fltnorm, fltnorm)` whose halves already sit in an
 * aligned pair inside the bank, that forced a parallel copy: one extra MOV in
 * front of every LSTCOL, on the fragment's critical tail. Apple's G17P
 * fragments store the FLTNORM pair directly (fs-apple.bin +0x198/+0x1a8:
 * fltnorm r2h, pixwait, lstcol r2).
 *
 * Try the ordinary collect/move affinity first, but accept it only when the
 * whole region is free, aligned, and inside [dest_minimum, dest_limit). This
 * never evicts or shuffles anything, so it cannot fail where find_regs()
 * would have succeeded; otherwise fall through to find_regs() unchanged.
 */
static bool
pick_bank_affinity(struct ra_ctx *rctx, agx_instr *I, unsigned d,
                   unsigned count, unsigned align, unsigned *out)
{
   if (rctx->shader->key->dev.encoding != AGX_ISA_ENCODING_AGX3B)
      return false;

   const enum ra_class cls = ra_class_for_index(I->dest[d]);
   const unsigned minimum = dest_minimum(rctx, I, d);
   const unsigned limit = dest_limit(rctx, I, d);

   if (I->op == AGX_OPCODE_COLLECT && d == 0) {
      agx_foreach_ssa_src(I, s) {
         if (ra_class_for_index(I->src[s]) != cls ||
             !BITSET_TEST(rctx->visited, I->src[s].value))
            continue;

         const unsigned base = affinity_base_of_collect(rctx, I, s);
         if (base == ~0u || (base % align) || base < minimum ||
             base + count > limit || base + count > rctx->bound[cls])
            continue;

         if (!BITSET_TEST_COUNT(rctx->used_regs[cls], base, count)) {
            *out = base;
            return true;
         }
      }
   }

   if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_NORMAL &&
       I->src[0].memory == I->dest[0].memory &&
       I->src[0].size == I->dest[0].size &&
       BITSET_TEST(rctx->visited, I->src[0].value)) {
      const unsigned base = rctx->ssa_to_reg[I->src[0].value];
      if (!(base % align) && base >= minimum && base + count <= limit &&
          base + count <= rctx->bound[cls] &&
          !BITSET_TEST_COUNT(rctx->used_regs[cls], base, count)) {
         *out = base;
         return true;
      }
   }

   return false;
}

static unsigned
pick_regs(struct ra_ctx *rctx, agx_instr *I, unsigned d)
{
   agx_index idx = I->dest[d];
   enum ra_class cls = ra_class_for_index(idx);
   assert(idx.type == AGX_INDEX_NORMAL);

   unsigned count = rctx->ncomps[idx.value];
   assert(count >= 1);

   unsigned align = count;

   /* AGX3b atomicdev is physically two-address: field16 supplies the update
    * value and receives the returned old value.  The legalization pass gives
    * every returning scalar atomic a last-use value temporary.  Its region was
    * freed by early-kill immediately above, so assign the destination there
    * exactly.  If the source is unexpectedly still live, fall through and let
    * the fail-closed packer reject the untied result. */
   if (I->op == AGX_OPCODE_ATOMIC && d == 0 &&
       rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       I->atomic_opc != AGX_ATOMIC_OPC_CMPXCHG &&
       I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
       I->src[0].size == idx.size) {
      unsigned out;
      if (try_coalesce_with(rctx, I->src[0], count, false, &out))
         return out;
   }

   if (dest_minimum(rctx, I, d) > 0 ||
       dest_limit(rctx, I, d) < rctx->bound[cls]) {
      unsigned out;
      if (pick_bank_affinity(rctx, I, d, count, align, &out))
         return out;
      return find_regs(rctx, I, d, count, align);
   }

   /* Try to allocate entire phi webs compatibly */
   unsigned phi_idx = phi_web_find(rctx->phi_web, idx.value);
   if (rctx->phi_web[phi_idx].assigned) {
      unsigned reg = rctx->phi_web[phi_idx].reg;
      if ((reg % align) == 0 && reg + align < rctx->bound[cls] &&
          !BITSET_TEST_COUNT(rctx->used_regs[cls], reg, align))
         return reg;
   }

   /* Try to allocate moves compatibly with their sources */
   if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_NORMAL &&
       I->src[0].memory == I->dest[0].memory &&
       I->src[0].size == I->dest[0].size) {

      unsigned out;
      if (try_coalesce_with(rctx, I->src[0], count, false, &out))
         return out;
   }

   /* Try to allocate phis compatibly with their sources */
   if (I->op == AGX_OPCODE_PHI) {
      agx_foreach_ssa_src(I, s) {
         /* Loop headers have phis with a source preceding the definition */
         bool may_be_unvisited = rctx->block->loop_header;

         unsigned out;
         if (try_coalesce_with(rctx, I->src[s], count, may_be_unvisited, &out))
            return out;
      }
   }

   /* Try to allocate collects compatibly with their sources */
   if (I->op == AGX_OPCODE_COLLECT) {
      agx_foreach_ssa_src(I, s) {
         assert(BITSET_TEST(rctx->visited, I->src[s].value) &&
                "registers assigned in an order compatible with dominance "
                "and this is not a phi node, so we have assigned a register");

         unsigned base = affinity_base_of_collect(rctx, I, s);
         if (base >= rctx->bound[cls] || (base + count) > rctx->bound[cls])
            continue;

         /* Unaligned destinations can happen when dest size > src size */
         if (base % align)
            continue;

         if (!BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
            return base;
      }
   }

   /* Try to coalesce scalar exports */
   agx_instr *collect_phi = rctx->src_to_collect_phi[idx.value];
   if (collect_phi && collect_phi->op == AGX_OPCODE_EXPORT) {
      unsigned reg = collect_phi->imm;

      if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, align) &&
          (reg % align) == 0)
         return reg;
   }

   /* Try to coalesce vector exports */
   if (collect_phi && collect_phi->op == AGX_OPCODE_SPLIT) {
      if (collect_phi->dest[0].type == AGX_INDEX_NORMAL) {
         agx_instr *exp = rctx->src_to_collect_phi[collect_phi->dest[0].value];
         if (exp && exp->op == AGX_OPCODE_EXPORT) {
            unsigned reg = exp->imm;

            if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, align) &&
                (reg % align) == 0)
               return reg;
         }
      }
   }

   /* Try to allocate sources of collects contiguously */
   if (collect_phi && collect_phi->op == AGX_OPCODE_COLLECT) {
      agx_instr *collect = collect_phi;

      assert(count == align && "collect sources are scalar");

      /* Find our offset in the collect. If our source is repeated in the
       * collect, this may not be unique. We arbitrarily choose the first.
       */
      unsigned our_source = ~0;
      agx_foreach_ssa_src(collect, s) {
         if (agx_is_equiv(collect->src[s], idx)) {
            our_source = s;
            break;
         }
      }

      assert(our_source < collect->nr_srcs && "source must be in the collect");

      /* See if we can allocate compatibly with any source of the collect */
      agx_foreach_ssa_src(collect, s) {
         if (!BITSET_TEST(rctx->visited, collect->src[s].value))
            continue;

         /* Determine where the collect should start relative to the source */
         unsigned base = affinity_base_of_collect(rctx, collect, s);
         if (base >= rctx->bound[cls])
            continue;

         unsigned our_reg = base + (our_source * align);

         /* Don't allocate past the end of the register file */
         if ((our_reg + align) > rctx->bound[cls])
            continue;

         /* If those registers are free, then choose them */
         if (!BITSET_TEST_COUNT(rctx->used_regs[cls], our_reg, align))
            return our_reg;
      }

      unsigned collect_align = rctx->ncomps[collect->dest[0].value];
      unsigned offset = our_source * align;

      /* Prefer ranges of the register file that leave room for all sources of
       * the collect contiguously.
       */
      for (unsigned base = 0;
           base + (collect->nr_srcs * align) <= rctx->bound[cls];
           base += collect_align) {
         if (!BITSET_TEST_COUNT(rctx->used_regs[cls], base,
                                collect->nr_srcs * align))
            return base + offset;
      }

      /* Try to respect the alignment requirement of the collect destination,
       * which may be greater than the sources (e.g. pack_64_2x32_split). Look
       * for a register for the source such that the collect base is aligned.
       */
      if (collect_align > align) {
         for (unsigned reg = offset; reg + collect_align <= rctx->bound[cls];
              reg += collect_align) {
            if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count))
               return reg;
         }
      }
   }

   /* Try to allocate phi sources compatibly with their phis */
   if (collect_phi && collect_phi->op == AGX_OPCODE_PHI) {
      agx_instr *phi = collect_phi;
      unsigned out;

      agx_foreach_ssa_src(phi, s) {
         if (try_coalesce_with(rctx, phi->src[s], count, true, &out))
            return out;
      }

      /* If we're in a loop, we may have already allocated the phi. Try that. */
      if (phi->dest[0].has_reg) {
         unsigned base = phi->dest[0].reg;

         if (base + count <= rctx->bound[cls] &&
             !BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
            return base;
      }
   }

   /* Default to any contiguous sequence of registers */
   return find_regs(rctx, I, d, count, align);
}

static void
kill_source(struct ra_ctx *rctx, const agx_instr *I, unsigned s)
{
   enum ra_class cls = ra_class_for_index(I->src[s]);
   unsigned reg = rctx->ssa_to_reg[I->src[s].value];
   unsigned count = rctx->ncomps[I->src[s].value];

   assert(I->op != AGX_OPCODE_PHI && "phis don't use .kill");
   assert(count >= 1);

   BITSET_CLEAR_COUNT(rctx->used_regs[cls], reg, count);
}

static void
try_kill_early_sources(struct ra_ctx *rctx, const agx_instr *I,
                       unsigned first_source, unsigned last_source,
                       unsigned region_end, unsigned region_base)
{
   unsigned dest_size = util_next_power_of_two(rctx->ncomps[I->dest[0].value]);
   unsigned dest_end = region_base + dest_size;

   /* We can only early-kill a region if we can trivially allocate the
    * destination to it. That way we never shuffle killed sources.
    *
    * To ensure that, the region must be aligned and cover the destination.
    */
   if (region_base == region_end || region_base < dest_minimum(rctx, I, 0) ||
       dest_end > dest_limit(rctx, I, 0) ||
       (rctx->ssa_to_reg[I->src[first_source].value] & (dest_size - 1)) ||
       ((region_end < dest_end) &&
        BITSET_TEST_RANGE(rctx->used_regs[RA_GPR], region_end, dest_end)))
      return;

   for (unsigned s = first_source; s <= last_source; ++s) {
      if (I->src[s].kill && !I->src[s].memory) {
         kill_source(rctx, I, s);
         rctx->early_killed = true;
         I->src[s].kill = false;
      }
   }
}

/** Assign registers to SSA values in a block. */

static void
agx_ra_assign_local(struct ra_ctx *rctx)
{
   BITSET_DECLARE(used_regs_gpr, AGX_NUM_REGS) = {0};
   BITSET_DECLARE(used_regs_mem, AGX_NUM_MODELED_REGS) = {0};
   uint16_t *ssa_to_reg = calloc(rctx->shader->alloc, sizeof(uint16_t));

   agx_block *block = rctx->block;
   rctx->used_regs[RA_GPR] = used_regs_gpr;
   rctx->used_regs[RA_MEM] = used_regs_mem;
   rctx->ssa_to_reg = ssa_to_reg;

   reserve_live_in(rctx);

   /* Force the nesting counter r0l live throughout shaders using control flow.
    * This could be optimized (sync with agx_calc_register_demand).
    */
   if (rctx->shader->any_cf)
      BITSET_SET(used_regs_gpr, 0);

   /* Keep the divergent-shuffle scratch live throughout the shader. AGX2
    * uses r0h; AGX3 reserves the full r1 after r0's nesting counter. */
   if (rctx->shader->any_quad_divergent_shuffle) {
      assert(rctx->shader->any_cf);
      if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX2)
         BITSET_SET(used_regs_gpr, 1);
      else
         BITSET_SET_COUNT(used_regs_gpr, 0, 4);
   }

   /* Reserve bottom registers as temporaries for parallel copy lowering */
   if (rctx->shader->has_spill_pcopy_reserved) {
      BITSET_SET_COUNT(used_regs_gpr, 0, 8);
   }

   agx_foreach_instr_in_block(block, I) {
      rctx->instr = I;

      /* Optimization: if a split contains the last use of a vector, the split
       * can be removed by assigning the destinations overlapping the source.
       */
      if (I->op == AGX_OPCODE_SPLIT && I->src[0].kill) {
         assert(ra_class_for_index(I->src[0]) == RA_GPR);
         unsigned reg = ssa_to_reg[I->src[0].value];
         unsigned width = agx_size_align_16(agx_split_width(I));

         agx_foreach_dest(I, d) {
            assert(ra_class_for_index(I->dest[0]) == RA_GPR);

            /* Free up the source */
            unsigned offset_reg = reg + (d * width);
            BITSET_CLEAR_COUNT(used_regs_gpr, offset_reg, width);

            /* Assign the destination where the source was */
            if (!agx_is_null(I->dest[d]))
               assign_regs(rctx, I->dest[d], offset_reg);
         }

         unsigned trail = rctx->ncomps[I->src[0].value] - (I->nr_dests * width);
         BITSET_CLEAR_COUNT(used_regs_gpr, reg + (I->nr_dests * width), trail);

         agx_set_sources(rctx, I);
         agx_set_dests(rctx, I);
         continue;
      } else if (I->op == AGX_OPCODE_PRELOAD) {
         /* We must coalesce all preload moves */
         assert(I->dest[0].size == I->src[0].size);
         assert(I->src[0].type == AGX_INDEX_REGISTER);

         /* r1l specifically is a preloaded register. It is reserved during
          * demand calculations to ensure we don't need live range shuffling of
          * spilling temporaries. But we can still preload to it. So if it's
          * reserved, just free it. It'll be fine.
          */
         if (I->src[0].value == 2) {
            BITSET_CLEAR(rctx->used_regs[RA_GPR], 2);
         }

         assign_regs(rctx, I->dest[0], I->src[0].value);
         agx_set_dests(rctx, I);
         continue;
      }

      /* AGX3b device atomics return the old value in-place over their value
       * operand.  When that operand dies here, assign the destination to its
       * exact base before the generic allocator can choose a different free
       * region.  This also handles cmpxchg: its two-channel
       * [replacement, compare] source dies as a unit while the scalar return
       * occupies the first channel.  Scalar returned atomics were given a
       * private value above, so their source is guaranteed to die here.
       */
      if (rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          I->op == AGX_OPCODE_ATOMIC && I->nr_dests == 1 &&
          !agx_is_null(I->dest[0]) && I->src[0].type == AGX_INDEX_NORMAL &&
          I->src[0].kill) {
         const unsigned reg = ssa_to_reg[I->src[0].value];

         kill_source(rctx, I, 0);
         assign_regs(rctx, I->dest[0], reg);

         for (unsigned s = 1; s < I->nr_srcs; ++s) {
            if (I->src[s].type == AGX_INDEX_NORMAL && I->src[s].kill)
               kill_source(rctx, I, s);
         }

         agx_set_sources(rctx, I);
         agx_set_dests(rctx, I);
         continue;
      }

      /* Search for regions of contiguous killed sources to early-kill. */
      rctx->early_killed = false;

      /* G17P FT1's completed native form requires distinct source and
       * destination registers. Keep its last-use source occupied until after
       * destination allocation so generic early-kill cannot coalesce them. */
      const bool g17p_ft1 =
         rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
         I->op == AGX_OPCODE_FFS;

      /* A G17P register-boundary SRL may overwrite its value when that value
       * dies, as in Apple's native tied witness, but it must not overwrite
       * the boundary operand itself. Keep a killed boundary allocated until
       * the destination has been placed. */
      const bool g17p_srl_boundary =
         rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
         I->op == AGX_OPCODE_BFEIL && I->nr_srcs == 3 &&
         I->src[2].type == AGX_INDEX_NORMAL && I->src[2].kill;

      /* Apple's G17P register-subtract witnesses and both exact passing SWAR
       * shaders keep the destination distinct from their inputs. The compact
       * tied shape has not been independently qualified, so allocate the
       * result before freeing either source for the register-register shape
       * the packer maps to ISUB. */
      const bool g17p_reg_isub =
         rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
         I->op == AGX_OPCODE_IADD && I->nr_srcs == 2 && I->shift == 0 &&
         I->src[0].type == AGX_INDEX_NORMAL &&
         I->src[1].type == AGX_INDEX_NORMAL && !I->src[0].abs &&
         !I->src[0].neg && !I->src[1].abs && I->src[1].neg;

      /* The same destructive restriction applies to G17P's register AND.
       * The failing compact form reused src1 (the mask) for the destination;
       * both the fully staged shader (distinct from both) and the keepalive
       * discriminator (tied only to src0) are exact on hardware. */
      const bool g17p_reg_and =
         rctx->shader->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
         I->op == AGX_OPCODE_BITOP && I->nr_srcs == 2 &&
         (I->truth_table & 0xfu) == 0x8u &&
         I->src[0].type == AGX_INDEX_NORMAL &&
         I->src[1].type == AGX_INDEX_NORMAL;

      if (I->nr_dests == 1 && !g17p_ft1 && !g17p_srl_boundary &&
          !g17p_reg_isub && !g17p_reg_and) {
         unsigned first_src = 0;
         unsigned end = 0;
         unsigned start = 0;

         agx_foreach_ssa_src(I, s) {
            if (I->src[s].kill && !I->src[s].memory) {
               unsigned reg = rctx->ssa_to_reg[I->src[s].value];

               if (start == end || end != reg) {
                  try_kill_early_sources(rctx, I, first_src, s, end, start);
                  first_src = s;
                  start = reg;
               }

               end = reg + rctx->ncomps[I->src[s].value];
            }
         }

         try_kill_early_sources(rctx, I, first_src, I->nr_srcs - 1, end, start);
      }

      /* Next, assign destinations one at a time. This is always legal
       * because of the SSA form.
       */
      agx_foreach_ssa_dest(I, d) {
         if (I->op == AGX_OPCODE_PHI && I->dest[d].has_reg)
            continue;

         assign_regs(rctx, I->dest[d], pick_regs(rctx, I, d));
      }

      /* Free late-killed sources */
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].kill) {
            kill_source(rctx, I, s);
         }
      }

      /* Phi sources are special. Set in the corresponding predecessors */
      if (I->op != AGX_OPCODE_PHI)
         agx_set_sources(rctx, I);

      agx_set_dests(rctx, I);
   }

   for (unsigned i = 0; i < RA_CLASSES; ++i) {
      block->reg_to_ssa_out[i] =
         malloc(rctx->bound[i] * sizeof(*block->reg_to_ssa_out[i]));

      /* Initialize with sentinel so we don't have unused regs mapping to r0 */
      memset(block->reg_to_ssa_out[i], 0xFF,
             rctx->bound[i] * sizeof(*block->reg_to_ssa_out[i]));
   }

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
      block->reg_to_ssa_out[rctx->classes[i]][rctx->ssa_to_reg[i]] = i;
   }

   /* Also set the sources for the phis in our successors, since that logically
    * happens now (given the possibility of live range splits, etc)
    */
   agx_foreach_successor(block, succ) {
      unsigned pred_idx = agx_predecessor_index(succ, block);

      agx_foreach_phi_in_block(succ, phi) {
         if (phi->src[pred_idx].type == AGX_INDEX_NORMAL &&
             !phi->src[pred_idx].has_reg) {
            /* This source needs a fixup */
            unsigned value = phi->src[pred_idx].value;
            phi->src[pred_idx].reg = rctx->ssa_to_reg[value];
            phi->src[pred_idx].has_reg = true;
         }
      }
   }

   free(rctx->ssa_to_reg);
}

/*
 * Lower phis to parallel copies at the logical end of a given block. If a block
 * needs parallel copies inserted, a successor of the block has a phi node. To
 * have a (nontrivial) phi node, a block must have multiple predecessors. So the
 * edge from the block to the successor (with phi) is not the only edge entering
 * the successor. Because the control flow graph has no critical edges, this
 * edge must therefore be the only edge leaving the block, so the block must
 * have only a single successor.
 */
static void
agx_insert_parallel_copies(agx_context *ctx, agx_block *block)
{
   bool any_succ = false;
   unsigned nr_phi = 0;

   /* Phi nodes logically happen on the control flow edge, so parallel copies
    * are added at the end of the predecessor */
   agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));

   agx_foreach_successor(block, succ) {
      assert(nr_phi == 0 && "control flow graph has a critical edge");

      agx_foreach_phi_in_block(succ, phi) {
         assert(!any_succ && "control flow graph has a critical edge");
         nr_phi += agx_channels(phi->dest[0]);
      }

      any_succ = true;

      /* Nothing to do if there are no phi nodes */
      if (nr_phi == 0)
         continue;

      unsigned pred_index = agx_predecessor_index(succ, block);

      /* Create a parallel copy lowering all the phi nodes */
      struct agx_copy *copies = calloc(sizeof(*copies), nr_phi);

      unsigned i = 0;

      agx_foreach_phi_in_block(succ, phi) {
         agx_index dest = phi->dest[0];
         agx_index src = phi->src[pred_index];

         if (src.type == AGX_INDEX_IMMEDIATE)
            src.size = dest.size;

         assert(dest.type == AGX_INDEX_REGISTER);
         assert(dest.size == src.size);

         /* Scalarize the phi, since the parallel copy lowering doesn't handle
          * vector phis. While we scalarize phis in NIR, we can generate vector
          * phis from spilling so must take care.
          */
         for (unsigned c = 0; c < agx_channels(phi->dest[0]); ++c) {
            agx_index src_ = src;
            unsigned offs = c * agx_size_align_16(src.size);

            if (src.type != AGX_INDEX_IMMEDIATE) {
               assert(src.type == AGX_INDEX_UNIFORM ||
                      src.type == AGX_INDEX_REGISTER);
               src_.value += offs;
               src_.channels_m1 = 1 - 1;
            }

            assert(i < nr_phi);
            copies[i++] = (struct agx_copy){
               .dest = dest.value + offs,
               .dest_mem = dest.memory,
               .src = src_,
            };
         }
      }

      agx_emit_parallel_copies(&b, copies, nr_phi);

      free(copies);
   }
}

static void
lower_exports(agx_context *ctx)
{
   struct agx_copy copies[AGX_NUM_REGS];
   unsigned nr = 0;
   agx_block *block = agx_exit_block(ctx);

   agx_foreach_instr_in_block_safe(block, I) {
      if (I->op != AGX_OPCODE_EXPORT)
         continue;

      assert(agx_channels(I->src[0]) == 1 && "scalarized in frontend");
      assert(nr < ARRAY_SIZE(copies));

      copies[nr++] = (struct agx_copy){
         .dest = I->imm,
         .src = I->src[0],
      };

      /* The export itself is now trivial, reflect that for correct last-use
       * tracking later.
       */
      I->src[0] = agx_register_like(I->imm, I->src[0]);

      /* We cannot use fewer registers than we export */
      ctx->max_reg =
         MAX2(ctx->max_reg, I->imm + agx_size_align_16(I->src[0].size));
   }

   agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));
   agx_emit_parallel_copies(&b, copies, nr);
}

/* AGX3b device atomics return the old value by overwriting the value operand.
 * Give every scalar returning atomic a private sacrificial value before
 * liveness is computed.  This is required when a source-level value (commonly
 * a CSE'd constant) remains live after the atomic.  cmpxchg already arrives as
 * a private two-channel collect built specifically for the instruction.
 */
static void
agx_lower_agx3b_atomic_returns(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B)
      return;

   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_ATOMIC || I->nr_dests != 1 ||
          agx_is_null(I->dest[0]) || I->atomic_opc == AGX_ATOMIC_OPC_CMPXCHG)
         continue;

      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_replace_src(I, 0, agx_mov(&b, I->src[0]));
   }
}

/* The GPR halves a G17P fragment's tile stores read their payloads from. */
unsigned
agx3_tile_store_bank(agx_context *ctx)
{
   /* Native raw32 stores need simultaneously live payloads. Their
    * exact ordinary/BG witnesses use GPR halves0..31 with f13=0. This expands
    * only the admitted two-to-four RGBA32 or four R32 payload bank. */
   unsigned quad_stores = 0, quad_width = 0, quad_mask = 0;
   BITSET_DECLARE(tile_offsets, AGX_G17P_MAX_BYTES_PER_SAMPLE) = {0};
   /* Halves of payload the stores need live together, counted once per colour
    * target: a target stored for several samples reuses one register vector. */
   unsigned payload_halves = 0, payload_align = 1;
   bool tile_loads = false;
   bool quad_tile =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      ctx->stage == MESA_SHADER_FRAGMENT &&
      (ctx->key->secondary || ctx->key->fs.ignore_tib_dependencies) &&
      list_length(&ctx->blocks) == 1;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_ST_TILE) {
         if (I->pixel_offset < AGX_G17P_MAX_BYTES_PER_SAMPLE) {
            if (!BITSET_TEST(tile_offsets, I->pixel_offset) &&
                I->src[0].type == AGX_INDEX_NORMAL) {
               unsigned halves = agx_index_size_16(I->src[0]);
               payload_halves += halves;
               payload_align = MAX2(payload_align, halves);
            }
            BITSET_SET(tile_offsets, I->pixel_offset);
         }
         unsigned width = I->mask == 15 ? 16 : I->mask == 1 ? 4 : 0;
         quad_tile &= width && (!quad_width || quad_width == width) &&
            I->format == AGX_FORMAT_I32 && !I->explicit_coords &&
            I->nr_srcs == 3 && I->src[1].type == AGX_INDEX_IMMEDIATE &&
            I->src[1].value == 0xff && agx_is_null(I->src[2]);
         quad_width = width;
         if (!width || I->pixel_offset % width || I->pixel_offset / width >= 4 ||
             (quad_mask & BITFIELD_BIT(I->pixel_offset / width))) {
            quad_tile = false;
         } else {
            quad_mask |= BITFIELD_BIT(I->pixel_offset / width);
         }
         quad_stores++;
      } else if (I->op == AGX_OPCODE_LD_TILE) {
         quad_tile = false;
         tile_loads = true;
      }
   }
   const bool raw32_bank = quad_tile && quad_stores >= 2 && quad_stores <= 4 &&
      (quad_width == 16 || quad_stores == 4) &&
      quad_mask == BITFIELD_MASK(quad_stores);
   /* Apple's store-only fragments of three or more targets and multi-target
    * BG builtins of other formats store every width from the same bank:
    * halves 0..31 for up to four targets and 0..63 for more. Its blending
    * fragments of three or more targets do too: three RGBA32Float targets
    * store from halves0..23, eight RGBA16Float targets from halves0..31, and
    * five from0..19. Per-sample native witnesses
    * use that bank even with fewer targets: id_blend_4x stores RGBA8 from
    * half28, and half2_sample4 stores SINT16/F16 from halves28..0. */
   const unsigned targets = BITSET_COUNT(tile_offsets);

   /* Native G17P conditional image-write plus two-target MRT uses half24 for
    * its F16 tile payload, and its memory epilog owns the high-bank form, so
    * the ordered eMRT path stores from halves 0..31.
    *
    * That bank does not hold four 128-bit payloads.  Each is eight halves and
    * naturally aligned, and the reserved prefix sits inside the first slot, so
    * halves 0..7 cannot carry one: the bank's real capacity is three, and RA
    * aborted with `no constrained region for count=8 minimum=0 limit=32` on
    * dEQP-VK.renderpasses.*.multisample_resolve.r32g32b32a32_uint.
    * max_attachments_8_samples_2, whose eMRT epilog stores four RGBA32 targets
    * at two samples -- halves 8..31 each held an unevictable payload and the
    * only free region began at the reserved half.
    *
    * So size the bank by what the stores actually need, prefix included, and
    * widen to the same halves 0..63 the plain MRT bank below already uses past
    * four targets rather than inventing a third bank. */
   if (ctx->key->g17p_emrt && ctx->agx3_mrt_tile_ops_ordered &&
       list_length(&ctx->blocks) > 1) {
      const unsigned prefix = ALIGN_POT(reserved_size(ctx), payload_align);
      return prefix + payload_halves > 32 ? 64 : 32;
   }

   const bool mrt_bank =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      ctx->stage == MESA_SHADER_FRAGMENT &&
      (!tile_loads || targets >= 3) &&
      targets >= (ctx->key->g17p_mrt_bg ? 2 : 3) &&
      targets <= AGX_MAX_RTS &&
      (ctx->key->secondary || ctx->key->g17p_mrt_bg);
   const bool sample_bank =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      ctx->stage == MESA_SHADER_FRAGMENT && ctx->key->secondary &&
      ctx->agx3_mrt_tile_ops_ordered && ctx->key->fs.nr_samples > 1 &&
      targets >= 2;
   return mrt_bank && targets > 4 ? 64
          : raw32_bank || mrt_bank || sample_bank ? 32 : 16;
}

/* The packer places dynamic cube CEM scratch above every allocated operand.
 * Reserve that storage before spilling/RA, including the extra packed layer
 * word used by bias+minimum. Cube-array face staging and the register LOD
 * operand of a plain cube sample both have seven-bit source fields.
 * Keep the allocation budget aligned to the largest SSA vector, so rounding
 * demand for live-range splitting cannot exceed the reduced file. */
static unsigned
agx3_cube_register_budget(agx_context *ctx)
{
   unsigned budget = AGX3B_NUM_REGS;
   unsigned alignment = 8;
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         alignment = MAX2(alignment,
                         util_next_power_of_two(agx_index_size_16(I->dest[d])));
      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->nr_srcs != 6 ||
          (I->dim != AGX_DIM_CUBE && I->dim != AGX_DIM_CUBE_ARRAY))
         continue;

      const bool bias_min = I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN;
      const bool register_lod = bias_min ||
         ((I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS) &&
          I->src[1].type != AGX_INDEX_IMMEDIATE);
      if (!register_lod && I->src[3].type == AGX_INDEX_IMMEDIATE &&
          I->src[4].type == AGX_INDEX_IMMEDIATE)
         continue;

      budget = MIN2(budget,
                    (I->dim == AGX_DIM_CUBE_ARRAY || register_lod) ? 112 :
                    AGX3B_NUM_REGS - 8);
   }
   return ROUND_DOWN_TO(budget, alignment);
}

void
agx_ra(agx_context *ctx)
{
   agx_lower_agx3b_atomic_returns(ctx);

   bool force_spilling =
      (agx_compiler_debug & AGX_DBG_SPILL) && ctx->key->has_scratch;

   /* Determine maximum possible registers. We won't exceed this! */
   unsigned max_possible_regs = AGX_NUM_REGS;

   /* Compute shaders need to have their entire workgroup together, so our
    * register usage is bounded by the workgroup size.
    */
   if (mesa_shader_stage_is_compute(ctx->stage)) {
      unsigned threads_per_workgroup;

      /* If we don't know the workgroup size, worst case it. TODO: Optimize
       * this, since it'll decimate opencl perf.
       */
      if (ctx->nir->info.workgroup_size_variable) {
         threads_per_workgroup = 1024;
      } else {
         threads_per_workgroup = ctx->nir->info.workgroup_size[0] *
                                 ctx->nir->info.workgroup_size[1] *
                                 ctx->nir->info.workgroup_size[2];
      }

      max_possible_regs =
         agx_max_registers_for_occupancy(threads_per_workgroup);
   }

   /* G17P's register file is 192 halves. Halves 192..255 still fit its
    * 8-bit register fields but are not general registers: a copy into half
    * 204 crashed the GPU co-processor. applegpu_g17p holding 60 live float4
    * or uint4 temporaries never names a register above half 191 and spills
    * the rest to thread-private storage, so bound the file there and spill
    * the same way.
    */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B)
      max_possible_regs = MIN2(max_possible_regs, AGX3B_NUM_REGS);

   /* G18G's eight-bit operand fields also encode r126/r127, but those names
    * do not behave as ordinary data registers. Physical scalar readbacks
    * from r124/r125 succeed while stores from r126/r127 leave their output
    * untouched; a vec4 spanning them loses the entire store. Native G18G
    * pressure kernels reach r125 and spill the remaining live values.
    * Keep the unavailable halves out of allocation, including spill temps.
    * G18G uses the G17G allocator before the final AGX3D transcode.
    */
   if (ctx->key->dev.emit_agx3d) {
      /* Round before deciding whether to spill. Rounding only at assignment
       * could leave demand above the aligned file after the spill pass. */
      unsigned alignment = 8;
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d) {
            alignment = MAX2(alignment,
                            util_next_power_of_two(agx_index_size_16(I->dest[d])));
         }
      }
      max_possible_regs =
         MIN2(max_possible_regs, ROUND_DOWN_TO(AGX3D_NUM_REGS, alignment));
   }

   /* Match the CEM scratch extent reserved by agx3_pack_binary. */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B)
      max_possible_regs = MIN2(max_possible_regs,
                               agx3_cube_register_budget(ctx));

   /* A multisample-array read packs its normalized layer beside another
    * operand, and the packer reserves one transient word for it immediately
    * above every register this allocation used -- the same "reserve above the
    * allocation" shape as the CEM scratch, and the same failure: a fragment
    * that reaches half 190 leaves nowhere to put the word and agx3_pack_binary
    * refuses the whole shader. Measured on
    * dEQP-VK.rasterization.rasterization_order_attachment_access.format_float.
    * attachments_8_samples_4.*, whose eight input attachments at four samples
    * allocate the entire file: observed=191 max_reg=191 base=192.
    *
    * Budget the word inside the file. ROUND_DOWN_TO(reg_file_alignment) below
    * only lowers this further, so 184 leaves the word at half 186 at the very
    * highest under either 8- or 16-half alignment. A fragment of this shape
    * that used halves 184..191 now spills them instead; one that did not, and
    * every fragment without such a read, keeps the whole file.
    */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble) {
      agx_foreach_instr_global(ctx, I) {
         if ((I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD) &&
             I->dim == AGX_DIM_2D_MS_ARRAY) {
            max_possible_regs = MIN2(max_possible_regs, 184);
            break;
         }
      }
   }

   if (force_spilling) {
      /* Even when testing spilling, we need enough room for preloaded/exported
       * regs.
       */
      unsigned d = 24;
      unsigned max_ncomps = 8;

      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_PRELOAD) {
            unsigned size = agx_size_align_16(I->src[0].size);
            d = MAX2(d, I->src[0].value + size);
         } else if (I->op == AGX_OPCODE_EXPORT) {
            unsigned size = agx_size_align_16(I->src[0].size);
            d = MAX2(d, I->imm + size);
         } else if (I->op == AGX_OPCODE_IMAGE_WRITE) {
            /* vec4 source + vec4 coordinates + bindless handle + reserved */
            d = MAX2(d, 26);
         } else if (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                    (I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
                     I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN)) {
            /* as above but with big gradient */
            d = MAX2(d, 36);
         }

         agx_foreach_ssa_dest(I, v) {
            max_ncomps = MAX2(max_ncomps, agx_index_size_16(I->dest[v]));
         }
      }

      max_possible_regs = ALIGN_POT(d, util_next_power_of_two(max_ncomps));
   } else if (ctx->key->is_helper) {
      /* The helper program is unspillable and has a limited register file */
      max_possible_regs = 32;
   }

   /* Calculate the demand. We'll use it to determine if we need to spill and to
    * bound register assignment.
    */
   agx_compute_liveness(ctx);
   unsigned effective_demand = agx_calc_register_demand(ctx, false);
   bool spilling = (effective_demand > max_possible_regs);
   bool remat = false;
   const unsigned full_budget = max_possible_regs;

   /* If we need multiple waves, see if we can rematerialize constants to save
    * waves. If we only have a single wave regardless, this is pointless.
    */
   if (effective_demand > agx_round_registers(1) && !spilling) {
      unsigned effective_demand_remat = agx_calc_register_demand(ctx, true);

      /* Worst-case assume we need 6 16-bit registers for constants, for a
       * four-source cmpsel where 3 sources are 32-bit constants. Rounded to
       * ensure live-range splitting works. The remat-only spiller also keeps
       * RA's reserved low bank free (four halves on AGX3, two before), so the
       * slack must grow with it or the remat-only pass cannot meet its budget
       * (ssbo.phys.layout.random.8bit.nested_structs_arrays.20 asserted
       * "must have remat something").
       */
      const unsigned remat_slack =
         4 + MAX2(2, agx_reserved_registers(ctx));
      if ((effective_demand_remat + remat_slack) < effective_demand) {
         unsigned l = agx_round_registers(
            align(agx_round_registers(effective_demand_remat + remat_slack), 16));

         /* Only rematerialize if it actually lets us save a wave */
         if (l < agx_round_registers(effective_demand)) {
            remat = true;
            max_possible_regs = MIN2(l, max_possible_regs);
         }
      }
   }

   if (spilling || remat) {
      assert((remat || ctx->key->has_scratch) &&
             "internal shaders are unspillable");

      agx_spill(ctx, max_possible_regs, remat);

      /* Rematerialization changes instruction lifetimes. Measure the actual
       * result before deciding whether the optional wave-saving budget held.
       */
      agx_compute_liveness(ctx);
      effective_demand = agx_calc_register_demand(ctx, false);

      if (remat && (ctx->remat_fallback_spilled ||
                    effective_demand > max_possible_regs)) {
         /* The reduced budget is only an occupancy optimization. Constants
          * reintroduced at their uses can exceed that estimate even without
          * a scratch spill. Retain the rematerialized program and allocate
          * under the original hardware budget, spilling only if needed.
          */
         max_possible_regs = full_budget;
         remat = false;
         spilling = ctx->remat_fallback_spilled ||
                    effective_demand > max_possible_regs;
         if (effective_demand > max_possible_regs) {
            agx_spill(ctx, max_possible_regs, false);
            agx_compute_liveness(ctx);
            effective_demand = agx_calc_register_demand(ctx, false);
         }
      }

      /* The resulting program can now be assigned registers */
      assert(effective_demand <= max_possible_regs && "spiller post-condition");
   }

   /* Record all phi webs. First initialize the union-find data structure with
    * all SSA defs in their own singletons, then union together anything related
    * by a phi. The resulting union-find structure will be the webs.
    */
   struct phi_web_node *phi_web = calloc(ctx->alloc, sizeof(*phi_web));
   for (unsigned i = 0; i < ctx->alloc; ++i) {
      phi_web[i].parent = i;
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_phi_in_block(block, phi) {
         agx_foreach_ssa_src(phi, s) {
            phi_web_union(phi_web, phi->dest[0].value, phi->src[s].value);
         }
      }
   }

   uint8_t *ncomps = calloc(ctx->alloc, sizeof(uint8_t));
   uint8_t *ncomps_unrounded = calloc(ctx->alloc, sizeof(uint8_t));
   enum ra_class *classes = calloc(ctx->alloc, sizeof(enum ra_class));
   agx_instr **src_to_collect_phi = calloc(ctx->alloc, sizeof(agx_instr *));
   enum agx_size *sizes = calloc(ctx->alloc, sizeof(enum agx_size));
   BITSET_WORD *visited = BITSET_CALLOC(ctx->alloc);
   BITSET_WORD *low_gpr = BITSET_CALLOC(ctx->alloc);
   unsigned *split_source = calloc(ctx->alloc, sizeof(unsigned));
   BITSET_WORD *texture_gpr = BITSET_CALLOC(ctx->alloc);
   BITSET_WORD *log2_gpr = BITSET_CALLOC(ctx->alloc);
   BITSET_WORD *alu192_gpr = BITSET_CALLOC(ctx->alloc);
   BITSET_WORD *high_gpr = BITSET_CALLOC(ctx->alloc);
   BITSET_WORD *tex_low128 = BITSET_CALLOC(ctx->alloc);
   unsigned max_ncomps = 1;

   const unsigned tile_gpr_limit = agx3_tile_store_bank(ctx);

   agx_foreach_instr_global(ctx, I) {
      /* The G17P funop encoder and fused quadrant selects use the bounded
       * seven-bit operand forms. Constrain only their SSA webs; unrelated
       * values retain the complete register file. */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          (I->op == AGX_OPCODE_SINC_AGX3 ||
           I->op == AGX_OPCODE_BITTEST_SELECT_AGX3 ||
           (I->op == AGX_OPCODE_TRUNC && I->nr_dests == 1 &&
            I->dest[0].size == AGX_SIZE_32) ||
           I->op == AGX_OPCODE_DFDX || I->op == AGX_OPCODE_DFDY)) {
         agx_foreach_ssa_src(I, s)
            BITSET_SET(texture_gpr, I->src[s].value);
         agx_foreach_ssa_dest(I, d)
            BITSET_SET(texture_gpr, I->dest[d].value);
      }

      /* A split channel takes its vector's register, so a tile store of one
       * channel constrains the whole vector: a per-sample reload of a scalar
       * target stores channel 0 of each texel fetch. */
      if (I->op == AGX_OPCODE_SPLIT && I->src[0].type == AGX_INDEX_NORMAL) {
         agx_foreach_ssa_dest(I, d)
            split_source[I->dest[d].value] = I->src[0].value + 1;
      }

      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          I->op == AGX_OPCODE_ST_TILE && I->src[0].type == AGX_INDEX_NORMAL) {
         BITSET_SET(low_gpr, I->src[0].value);
         if (split_source[I->src[0].value])
            BITSET_SET(low_gpr, split_source[I->src[0].value] - 1);
      }

      /* Explicit scalar publications are the coordinate GPR consumers now.
       * Their native COPY source still has the same seven-bit domain, even
       * though the following sample no longer exposes a GPR operand to RA.
       */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          agx_is_texture_publication(I)) {
         agx_foreach_ssa_src(I, s)
            BITSET_SET(texture_gpr, I->src[s].value);
      }

      /* AGX3C has its own direct-coordinate bound. Mark the SSA web so a
       * low TEX destination cannot relocate its still-live coordinates
       * into an unencodable high bank. Other operands keep their limits. */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD) &&
          I->src[0].type == AGX_INDEX_NORMAL)
         BITSET_SET(texture_gpr, I->src[0].value);

      /* G17P publishes sampled coordinates through COPY, whose source field
       * has seven bits and no high-bit extension. CEM has the same source
       * domain. Keep every SSA vector that reaches either path below half
       * 128; the packer independently rejects precoloured high-bank inputs.
       * Gradient scalars and shadow references use the same COPY producer. */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD)) {
         if (I->src[0].type == AGX_INDEX_NORMAL)
            BITSET_SET(texture_gpr, I->src[0].value);

         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
             I->lod_mode == AGX_LOD_MODE_LOD_GRAD &&
             I->src[1].type == AGX_INDEX_NORMAL)
            BITSET_SET(texture_gpr, I->src[1].value);

         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->shadow &&
             I->src[5].type == AGX_INDEX_NORMAL)
            BITSET_SET(texture_gpr, I->src[5].value);
      }

      /* imgwci stages its data and coordinates through the same seven-bit
       * COPY sources and names its PBE index register in a seven-bit field.
       */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          I->op == AGX_OPCODE_IMAGE_WRITE) {
         for (unsigned s = 0; s < I->nr_srcs; ++s) {
            if ((s == 0 || s == 1 || s == 4) &&
                I->src[s].type == AGX_INDEX_NORMAL)
               BITSET_SET(texture_gpr, I->src[s].value);
         }
      }

      /* Both the result and source operands of G17P f32log2 are bounded to
       * halves 0..191 by the recovered native form. dest_limit handles the
       * instruction result directly; mark the defining SSA of its source so
       * high register pressure cannot produce a post-RA refusal. */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          I->op == AGX_OPCODE_LOG2 && I->src[0].type == AGX_INDEX_NORMAL)
         BITSET_SET(log2_gpr, I->src[0].value);

      /* extract_imm32 has the same halves-0..191 operand domain on AGX3B/C:
       * the destination and both registers of the extracted pair must stay
       * below half 192. Mark each web, the destination included, so high
       * register pressure cannot produce a post-RA refusal. */
      if ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
           ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) &&
          I->op == AGX_OPCODE_EXTR) {
         agx_foreach_ssa_src(I, s) {
            if (I->src[s].type == AGX_INDEX_NORMAL)
               BITSET_SET(alu192_gpr, I->src[s].value);
         }
         agx_foreach_ssa_dest(I, d)
            BITSET_SET(alu192_gpr, I->dest[d].value);
      }

      /* G17P cube CEM rereads its XYZ vector after writing fixed scratch r0
       * and r7. Constrain the coordinate vector itself above that bank; its
       * scalar producers remain free to coalesce elsewhere and are copied by
       * the ordinary collect when necessary. */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          (I->dim == AGX_DIM_CUBE || I->dim == AGX_DIM_CUBE_ARRAY) &&
          I->src[0].type == AGX_INDEX_NORMAL)
         BITSET_SET(high_gpr, I->src[0].value);

      /* agx3_tex_stage_cube_array_lod encodes the layer register (coords + 6
       * halves) in seven bits; keep such coordinate vectors below half 128. */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->dim == AGX_DIM_CUBE_ARRAY &&
          I->src[0].type == AGX_INDEX_NORMAL && I->nr_srcs > 1 &&
          I->src[1].type == AGX_INDEX_NORMAL &&
          (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS))
         BITSET_SET(tex_low128, I->src[0].value);

      /* Record collects/phis so we can coalesce when assigning */
      if (I->op == AGX_OPCODE_COLLECT || I->op == AGX_OPCODE_PHI ||
          I->op == AGX_OPCODE_EXPORT || I->op == AGX_OPCODE_SPLIT) {
         agx_foreach_ssa_src(I, s) {
            src_to_collect_phi[I->src[s].value] = I;
         }
      }

      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;
         assert(ncomps[v] == 0 && "broken SSA");
         /* Round up vectors for easier live range splitting */
         ncomps_unrounded[v] = agx_index_size_16(I->dest[d]);
         ncomps[v] = util_next_power_of_two(ncomps_unrounded[v]);
         sizes[v] = I->dest[d].size;
         classes[v] = ra_class_for_index(I->dest[d]);

         max_ncomps = MAX2(max_ncomps, ncomps[v]);
      }
   }

   /* The ordered eight-target RGBA8 reload keeps sixteen packed halves live
    * until its terminal tile stores. Its shared texture coordinates are also
    * bank-constrained, so the shuffler cannot evict them from that low bank.
    * Place those coordinates above it from the outset, within their existing
    * seven-bit COPY domain. This does not relax the tile or texture encodings.
    */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ctx->agx3_mrt_tile_ops_ordered) {
      unsigned tile_halfs = 0;
      for (unsigned ssa = 0; ssa < ctx->alloc; ++ssa) {
         if (BITSET_TEST(low_gpr, ssa))
            tile_halfs += ncomps[ssa];
      }
      if (tile_halfs >= 16) {
         for (unsigned ssa = 0; ssa < ctx->alloc; ++ssa) {
            if (BITSET_TEST(texture_gpr, ssa) && !BITSET_TEST(low_gpr, ssa))
               BITSET_SET(high_gpr, ssa);
         }
      }
   }

   /* For live range splitting to work properly, ensure the register file is
    * aligned to the larger vector size. Most of the time, this is a no-op since
    * the largest vector size is usually 128-bit and the register file is
    * naturally 128-bit aligned. However, this is required for correctness with
    * 3D textureGrad, which can have a source vector of length 6x32-bit,
    * rounding up to 256-bit and requiring special accounting here.
    */
   unsigned reg_file_alignment = MAX2(max_ncomps, 8);
   assert(util_is_power_of_two_nonzero(reg_file_alignment));
   assert(reg_file_alignment <= 16 && "max size");

   unsigned demand = ALIGN_POT(effective_demand, reg_file_alignment);
   assert(demand <= max_possible_regs && "Invariant");

   /* Round up the demand to the maximum number of registers we can use without
    * affecting occupancy. This reduces live range splitting.
    */
   unsigned max_regs = agx_occupancy_for_register_count(demand).max_registers;
   if (ctx->key->is_helper || force_spilling)
      max_regs = max_possible_regs;

   /* Occupancy rounding must not reach past a smaller register file. */
   max_regs = MIN2(max_regs, max_possible_regs);

   max_regs = ROUND_DOWN_TO(max_regs, reg_file_alignment);

   /* Or, we can bound tightly for debugging */
   if (agx_compiler_debug & AGX_DBG_DEMAND)
      max_regs = ALIGN_POT(MAX2(demand, 12), reg_file_alignment);

   /* ...but not too tightly */
   assert((max_regs % reg_file_alignment) == 0 && "occupancy limits aligned");
   assert(max_regs >= (6 * 2) && "space for vertex shader preloading");
   assert(max_regs <= max_possible_regs);

   unsigned reg_count = 0, mem_slot_count = 0;

   /* Assign registers in dominance-order. This coincides with source-order due
    * to a NIR invariant, so we do not need special handling for this.
    */
   agx_foreach_block(ctx, block) {
      agx_ra_assign_local(&(struct ra_ctx){
         .shader = ctx,
         .block = block,
         .src_to_collect_phi = src_to_collect_phi,
         .phi_web = phi_web,
         .ncomps = ncomps,
         .ncomps_unrounded = ncomps_unrounded,
         .sizes = sizes,
         .classes = classes,
         .visited = visited,
         .low_gpr = low_gpr,
         .tile_gpr_limit = tile_gpr_limit,
         .texture_gpr = texture_gpr,
         .log2_gpr = log2_gpr,
         .alu192_gpr = alu192_gpr,
         .high_gpr = high_gpr,
         .tex_low128 = tex_low128,
         .bound[RA_GPR] = max_regs,
         .bound[RA_MEM] = AGX_NUM_MODELED_REGS,
         .count[RA_GPR] = &reg_count,
         .count[RA_MEM] = &mem_slot_count,
      });
   }

   ctx->max_reg = reg_count ? (reg_count - 1) : 0;
   ctx->spill_base_B = ctx->scratch_size_B;
   ctx->scratch_size_B += mem_slot_count * 2;

   /* Vertex shaders preload the vertex/instance IDs (r5, r6) even if the shader
    * don't use them. Account for that so the preload doesn't clobber GPRs.
    * Hardware tessellation eval shaders preload patch/instance IDs there.
    */
   if (ctx->nir->info.stage == MESA_SHADER_VERTEX ||
       ctx->nir->info.stage == MESA_SHADER_TESS_EVAL)
      ctx->max_reg = MAX2(ctx->max_reg, 6 * 2);

   assert(ctx->max_reg <= max_regs);

   /* Validate RA after assigning registers just before lowering SSA */
   agx_validate_ra(ctx);

   agx_foreach_instr_global_safe(ctx, ins) {
      /* Lower away SSA */
      agx_foreach_ssa_dest(ins, d) {
         ins->dest[d] =
            agx_replace_index(ins->dest[d], agx_as_register(ins->dest[d]));
      }

      agx_foreach_ssa_src(ins, s) {
         agx_replace_src(ins, s, agx_as_register(ins->src[s]));
      }

      /* Native AGX3b returned add/cmpxchg/xchg marks its consumed in-place
       * value discardable, while the standalone min/max return form does not.
       * RA has made the operand private and coalesced it with the destination
       * above. Set the physical hint only after SSA lowering, which
       * intentionally strips SSA liveness flags. */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ins->op == AGX_OPCODE_ATOMIC && ins->nr_dests == 1 &&
          !agx_is_null(ins->dest[0]) &&
          ins->atomic_opc != AGX_ATOMIC_OPC_UMIN &&
          ins->atomic_opc != AGX_ATOMIC_OPC_IMIN &&
          ins->atomic_opc != AGX_ATOMIC_OPC_UMAX &&
          ins->atomic_opc != AGX_ATOMIC_OPC_IMAX)
         ins->src[0].discard = true;

      /* Lower away RA pseudo-instructions */
      agx_builder b = agx_init_builder(ctx, agx_after_instr(ins));

      if (ins->op == AGX_OPCODE_COLLECT) {
         assert(ins->dest[0].type == AGX_INDEX_REGISTER);
         assert(!ins->dest[0].memory);

         unsigned base = ins->dest[0].value;
         unsigned width = agx_size_align_16(ins->src[0].size);

         struct agx_copy *copies = alloca(sizeof(copies[0]) * ins->nr_srcs);
         unsigned n = 0;

         /* Move the sources */
         agx_foreach_src(ins, i) {
            if (agx_is_null(ins->src[i]) || ins->src[i].type == AGX_INDEX_UNDEF)
               continue;
            assert(ins->src[i].size == ins->src[0].size);

            assert(n < ins->nr_srcs);
            copies[n++] = (struct agx_copy){
               .dest = base + (i * width),
               .src = ins->src[i],
            };
         }

         agx_emit_parallel_copies(&b, copies, n);
         agx_remove_instruction(ins);
         continue;
      } else if (ins->op == AGX_OPCODE_SPLIT) {
         assert(ins->src[0].type == AGX_INDEX_REGISTER ||
                ins->src[0].type == AGX_INDEX_UNIFORM);

         struct agx_copy copies[8];
         assert(ins->nr_dests <= ARRAY_SIZE(copies));

         unsigned n = 0;
         unsigned width = agx_size_align_16(agx_split_width(ins));

         /* Move the sources */
         agx_foreach_dest(ins, i) {
            if (ins->dest[i].type != AGX_INDEX_REGISTER)
               continue;

            assert(!ins->dest[i].memory);

            agx_index src = ins->src[0];
            src.size = ins->dest[i].size;
            src.channels_m1 = 0;
            src.value += (i * width);

            assert(n < ARRAY_SIZE(copies));
            copies[n++] = (struct agx_copy){
               .dest = ins->dest[i].value,
               .src = src,
            };
         }

         /* Lower away */
         agx_builder b = agx_init_builder(ctx, agx_after_instr(ins));
         agx_emit_parallel_copies(&b, copies, n);
         agx_remove_instruction(ins);
         continue;
      }
   }

   /* Insert parallel copies lowering phi nodes and exports */
   agx_foreach_block(ctx, block) {
      agx_insert_parallel_copies(ctx, block);
   }

   lower_exports(ctx);

   agx_foreach_instr_global_safe(ctx, I) {
      switch (I->op) {
      /* Pseudoinstructions for RA must be removed now */
      case AGX_OPCODE_PHI:
      case AGX_OPCODE_PRELOAD:
         agx_remove_instruction(I);
         break;

      /* Coalesced moves can be removed */
      case AGX_OPCODE_MOV:
         if (I->src[0].type == AGX_INDEX_REGISTER &&
             I->dest[0].size == I->src[0].size &&
             I->src[0].value == I->dest[0].value &&
             I->src[0].memory == I->dest[0].memory) {

            assert(I->dest[0].type == AGX_INDEX_REGISTER);
            agx_remove_instruction(I);
         }
         break;

      default:
         break;
      }
   }

   if (spilling)
      agx_lower_spill(ctx);

   agx_foreach_block(ctx, block) {
      for (unsigned i = 0; i < ARRAY_SIZE(block->reg_to_ssa_out); ++i) {
         free(block->reg_to_ssa_out[i]);
         block->reg_to_ssa_out[i] = NULL;
      }
   }

   free(phi_web);
   free(low_gpr);
   free(split_source);
   free(texture_gpr);
   free(log2_gpr);
   free(high_gpr);
   free(tex_low128);
   free(src_to_collect_phi);
   free(ncomps);
   free(ncomps_unrounded);
   free(sizes);
   free(classes);
   free(visited);
}
