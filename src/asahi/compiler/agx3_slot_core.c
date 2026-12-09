/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_slot_core.h"
#include "util/bitscan.h"
#include "util/macros.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AGX3_SLOT_TRACK_CAP 32u
#define AGX3_SLOT_MAX_LOADS 8u

#define AGX3_SLOT_LOAD_UNIFORM     (1u << 0)
#define AGX3_SLOT_LOAD_IDX_REG     (1u << 1)
#define AGX3_SLOT_LOAD_IDX_SIGNED  (1u << 2)
#define AGX3_SLOT_LOAD_CF_PINNED   (1u << 3)

struct agx3_slot_live_load {
   int32_t byte_end;
   uint16_t base_reg;
   uint16_t idx_reg;
   uint8_t idx_shift;
   uint8_t flags;
};

static struct agx3_slot_live_load
agx3_slot_live_load_from_order(const struct agx3_slot_load_order *o)
{
   uint8_t flags = 0;
   if (o->base_is_uniform)
      flags |= AGX3_SLOT_LOAD_UNIFORM;
   if (o->has_idx_reg) {
      flags |= AGX3_SLOT_LOAD_IDX_REG;
      if (o->idx_signed)
         flags |= AGX3_SLOT_LOAD_IDX_SIGNED;
   }
   return (struct agx3_slot_live_load){
      .byte_end = o->byte_end,
      .base_reg = o->base_reg,
      .idx_reg = o->has_idx_reg ? o->idx_reg : 0,
      .idx_shift = o->has_idx_reg ? o->idx_shift : 0,
      .flags = flags,
   };
}

static bool
agx3_slot_load_conflicts(const struct agx3_slot_load_order *next,
                         const struct agx3_slot_live_load *live,
                         unsigned count, bool overflow)
{
   if (overflow)
      return true;

   const uint8_t next_uniform = next->base_is_uniform ? AGX3_SLOT_LOAD_UNIFORM : 0;
   const uint8_t next_idx_flags =
      next->has_idx_reg
         ? (AGX3_SLOT_LOAD_IDX_REG |
            (next->idx_signed ? AGX3_SLOT_LOAD_IDX_SIGNED : 0))
         : 0;
   const uint8_t idx_mask = AGX3_SLOT_LOAD_IDX_REG | AGX3_SLOT_LOAD_IDX_SIGNED;

   for (unsigned k = 0; k < count; ++k) {
      const struct agx3_slot_live_load *L = &live[k];
      if ((L->flags & AGX3_SLOT_LOAD_UNIFORM) != next_uniform ||
          L->base_reg != next->base_reg ||
          (L->flags & idx_mask) != next_idx_flags)
         continue;
      if (next->has_idx_reg &&
          (L->idx_reg != next->idx_reg || L->idx_shift != next->idx_shift))
         continue;
      if (L->byte_end > next->byte_start)
         return true;
   }
   return false;
}

static void
agx3_slot_add_live_load(struct agx3_slot_live_load *live, uint8_t *count,
                        bool *overflow, const struct agx3_slot_live_load *entry)
{
   if (*overflow)
      return;

   const uint8_t key_mask =
      AGX3_SLOT_LOAD_UNIFORM | AGX3_SLOT_LOAD_IDX_REG | AGX3_SLOT_LOAD_IDX_SIGNED;
   for (unsigned k = 0; k < *count; ++k) {
      struct agx3_slot_live_load *L = &live[k];
      if ((L->flags & key_mask) == (entry->flags & key_mask) &&
          L->base_reg == entry->base_reg &&
          L->idx_reg == entry->idx_reg &&
          L->idx_shift == entry->idx_shift) {
         if (entry->byte_end > L->byte_end)
            L->byte_end = entry->byte_end;
         L->flags |= entry->flags & AGX3_SLOT_LOAD_CF_PINNED;
         return;
      }
   }

   if (*count < AGX3_SLOT_MAX_LOADS)
      live[(*count)++] = *entry;
   else
      *overflow = true;
}

static void
agx3_slot_invalidate_loads(struct agx3_slot_live_load loads[9][AGX3_SLOT_MAX_LOADS],
                           uint8_t count[9], const bool overflow[9],
                           uint16_t *active_load_slots,
                           const uint16_t *dst, unsigned nr_dsts)
{
   if (!*active_load_slots || !nr_dsts)
      return;

   u_foreach_bit(b, *active_load_slots) {
      const unsigned slot = b + 1;
      unsigned out_k = 0;
      for (unsigned k = 0; k < count[slot]; ++k) {
         const struct agx3_slot_live_load *L = &loads[slot][k];
         const bool gpr_base = !(L->flags & AGX3_SLOT_LOAD_UNIFORM);
         const bool gpr_idx = (L->flags & AGX3_SLOT_LOAD_IDX_REG) != 0;
         bool overwritten = false;
         if (!(L->flags & AGX3_SLOT_LOAD_CF_PINNED) && (gpr_base || gpr_idx)) {
            for (unsigned d = 0; d < nr_dsts; ++d) {
               const uint16_t r = dst[d];
               if (r >= AGX3_SLOT_GPR_TOKENS)
                  continue;
               if ((gpr_base && r >= L->base_reg && r < L->base_reg + 4u) ||
                   (gpr_idx && r >= L->idx_reg && r < L->idx_reg + 2u)) {
                  overwritten = true;
                  break;
               }
            }
         }
         if (!overwritten) {
            if (out_k != k)
               loads[slot][out_k] = *L;
            out_k++;
         }
      }
      count[slot] = (uint8_t)out_k;
      if (!out_k && !overflow[slot])
         *active_load_slots &= (uint16_t)~(1u << b);
   }
}

static bool
agx3_slot_span_bytes(size_t count, size_t elem_size, size_t *bytes_out)
{
   if (elem_size && count > SIZE_MAX / elem_size)
      return false;
   *bytes_out = count * elem_size;
   return true;
}

static bool
agx3_slot_spans_overlap(const void *a, size_t a_bytes,
                        const void *b, size_t b_bytes)
{
   if (!a || !b || !a_bytes || !b_bytes)
      return false;
   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   const uintptr_t a_end = a_start + a_bytes;
   const uintptr_t b_end = b_start + b_bytes;
   if (a_end < a_start || b_end < b_start)
      return true;
   return a_start < b_end && b_start < a_end;
}

/* Most regions touch only GPRs. Do not scan the entire static TPS address
 * space every time a scoreboard generation retires. Every writer alias and
 * payload reader below comes from a source or destination in this region,
 * so tokens beyond this bound remain empty throughout the assignment.
 *
 * Leave malformed-input handling to the assignment pass, including which
 * prefix of the output it has written when it rejects an instruction. */
static unsigned
agx3_slot_token_count(const struct agx3_slot_instr *instrs, unsigned n)
{
   unsigned count = 1;
   for (unsigned i = 0; i < n; ++i) {
      const struct agx3_slot_instr *I = &instrs[i];
      if (I->nr_srcs > AGX3_SLOT_MAX_REGS || I->nr_dsts > AGX3_SLOT_MAX_REGS)
         return AGX3_SLOT_NUM_TOKENS;

      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         if (I->src[s] >= AGX3_SLOT_NUM_TOKENS)
            return AGX3_SLOT_NUM_TOKENS;
         if (I->src[s] >= count)
            count = I->src[s] + 1u;
      }
      for (unsigned d = 0; d < I->nr_dsts; ++d) {
         if (I->dst[d] >= AGX3_SLOT_NUM_TOKENS)
            return AGX3_SLOT_NUM_TOKENS;
         if (I->dst[d] >= count)
            count = I->dst[d] + 1u;
      }
   }
   return count;
}

/* One assignment state, as a structured level saves it. */
struct agx3_slot_state {
   uint16_t pending, entry_pending, active_reader_slots, active_load_slots;
   uint16_t texture_read_slots;
   bool waited[9], reissuable[9], load_overflow[9];
   uint8_t join_class[9], join_count[9], load_count[9];
   uint16_t reg_count[9], reader_count[9];
   struct agx3_slot_live_load loads[9][AGX3_SLOT_MAX_LOADS];
   uint16_t *reg_slots;
   uint16_t *reader_slots;
};

/* A structured if (or loop) level: the state at the if, at the end of its
 * first arm once an else has started the second, and, for a loop, the join
 * of the states its breaks left. */
struct agx3_slot_level {
   bool arm, has_else, loop, has_break;
   struct agx3_slot_state at_if, then_end, breaks;
};

/* Two paths' join class for one slot, when both leave it pending with
 * different queues: no producer may join it, and any reuse waits first. */
#define AGX3_SLOT_JOIN_MIXED UINT8_MAX

struct agx3_slot_levels {
   struct agx3_slot_level *levels;
   unsigned max_depth;
   /* Where a break keeps the state it continues with while it joins that
    * state into its loop's. */
   struct agx3_slot_state scratch;
};

static bool
agx3_slot_assign_core(const struct agx3_slot_instr *instrs, unsigned n,
                      unsigned nslots, const struct agx3_slot_entry *entry,
                      unsigned entry_count,
                      const struct agx3_slot_live_range *live,
                      unsigned live_count, struct agx3_slot_result *out,
                      struct agx3_slot_levels *lv, unsigned token_count)
{
   if (instrs == NULL || out == NULL || nslots < 1 || nslots > 8 ||
       (entry_count && entry == NULL) || entry_count > AGX3_SLOT_NUM_TOKENS ||
       (live_count && !live) || live_count > AGX3_SLOT_NUM_TOKENS)
      return false;

   for (unsigned i = 0; i < entry_count; ++i) {
      if (entry[i].token >= AGX3_SLOT_NUM_TOKENS ||
          entry[i].slot < 1 || entry[i].slot > nslots)
         return false;
      if (entry[i].token >= token_count)
         token_count = entry[i].token + 1u;
   }

   for (unsigned i = 0; i < live_count; ++i) {
      const struct agx3_slot_live_range *range = &live[i];
      if (!range->count || !range->slot || range->slot > nslots ||
          range->first >= AGX3_SLOT_NUM_TOKENS ||
          range->count > AGX3_SLOT_NUM_TOKENS - range->first)
         return false;
      if (range->first + range->count > token_count)
         token_count = range->first + range->count;
   }

   /* reg_slots[r] = the slots (bit s - 1 for slot s) of the async ops whose
    * result may currently live in half-register r, or 0 if r was last written
    * by a synchronous op (or never). One path names one slot; after the arms
    * of an if join, r may hold the result of either arm's op. */
   uint16_t stack_reg_slots[1024];
   uint16_t stack_reader_slots[1024];
   uint16_t *reg_slots = token_count <= ARRAY_SIZE(stack_reg_slots)
                            ? stack_reg_slots
                            : malloc(token_count * sizeof(uint16_t));
   uint16_t *reader_slots = token_count <= ARRAY_SIZE(stack_reader_slots)
                               ? stack_reader_slots
                               : malloc(token_count * sizeof(uint16_t));
   if (!reg_slots || !reader_slots) {
      if (reg_slots != stack_reg_slots)
         free(reg_slots);
      if (reader_slots != stack_reader_slots)
         free(reader_slots);
      return false;
   }
   bool ok = false;
   memset(reg_slots, 0, token_count * sizeof(reg_slots[0]));
   uint16_t slot_reg_count[9] = {0};
   uint16_t slot_reg_tokens[9][AGX3_SLOT_TRACK_CAP];
   uint8_t slot_reg_len[9] = {0};
   uint16_t pending = 0;
   for (unsigned i = 0; i < entry_count; ++i) {
      /* One token cannot name two independently pending generations. */
      if (reg_slots[entry[i].token])
         goto out_free;
      const uint8_t s = entry[i].slot;
      const uint16_t r = entry[i].token;
      reg_slots[r] = (uint16_t)(1u << (s - 1));
      slot_reg_count[s]++;
      if (slot_reg_len[s] < AGX3_SLOT_TRACK_CAP)
         slot_reg_tokens[s][slot_reg_len[s]++] = r;
      else
         slot_reg_len[s] = UINT8_MAX;
      pending |= (uint16_t)(1u << (s - 1));
   }
   for (unsigned i = 0; i < live_count; ++i) {
      const struct agx3_slot_live_range *range = &live[i];
      const uint8_t s = range->slot;
      const uint16_t bit = (uint16_t)(1u << (s - 1));
      for (unsigned r = range->first; r < range->first + range->count; ++r) {
         if (reg_slots[r])
            goto out_free;
         reg_slots[r] = bit;
         slot_reg_count[s]++;
         if (slot_reg_len[s] < AGX3_SLOT_TRACK_CAP)
            slot_reg_tokens[s][slot_reg_len[s]++] = (uint16_t)r;
         else
            slot_reg_len[s] = UINT8_MAX;
      }
      pending |= bit;
   }
   uint16_t entry_pending = pending;

   /* reader_slots[r] = the slots of the in-flight stores that latch
    * half-register r as payload. A store has no destination, so the result
    * bookkeeping above never covers its payload: the transform feedback copy
    * program reuses one payload quad for all sixteen captured varyings, and
    * the next varying's setup raced the outstanding store. */
   bool reader_slots_init = false;
   uint16_t slot_reader_count[9] = {0};
   uint16_t slot_reader_tokens[9][AGX3_SLOT_TRACK_CAP];
   uint8_t slot_reader_len[9] = {0};
   uint16_t active_reader_slots = 0;

   /* slot_waited[s] = the slot has been synchronised since it was last
    * allocated, so later consumers need not wait it again. */
   bool slot_waited[9] = {false};

   /* slot_reissuable[s] = the slot's outstanding generation was issued by an
    * instruction that reissues live slots itself. */
   bool slot_reissuable[9] = {false};
   uint8_t slot_join_class[9] = {0};
   uint8_t slot_join_count[9] = {0};

   /* Per-slot live ordered non-coherent device loads. */
   struct agx3_slot_live_load slot_loads[9][AGX3_SLOT_MAX_LOADS];
   uint8_t slot_load_count[9] = {0};
   bool slot_load_overflow[9] = {false};
   uint16_t active_load_slots = 0;

   /* Slots whose outstanding generation includes a texture_read. A bit can
    * outlive its generation; it is only used together with `pending` and
    * cleared when the slot starts a new generation. */
   uint16_t texture_read_slots = 0;

   unsigned next = 0; /* round-robin cursor into 0..nslots-1 */
   unsigned depth = 0; /* open structured control-flow levels */

#define AGX3_CLEAR_REG_SLOT(S)                                                \
   do {                                                                       \
      const unsigned _s = (S);                                                \
      if (slot_reg_count[_s]) {                                               \
         const uint16_t _mask = (uint16_t)~(1u << (_s - 1));                  \
         if (slot_reg_len[_s] != UINT8_MAX) {                                 \
            for (unsigned _k = 0; _k < slot_reg_len[_s]; ++_k)                \
               reg_slots[slot_reg_tokens[_s][_k]] &= _mask;                   \
         } else {                                                             \
            for (unsigned _r = 0; _r < token_count; ++_r)                     \
               reg_slots[_r] &= _mask;                                        \
         }                                                                    \
         slot_reg_count[_s] = 0;                                              \
      }                                                                       \
      slot_reg_len[_s] = 0;                                                   \
   } while (0)

#define AGX3_CLEAR_READER_MASK(MASK)                                          \
   do {                                                                       \
      const uint16_t _cm = (MASK) & active_reader_slots;                      \
      if (_cm) {                                                              \
         bool _need_full = false;                                             \
         u_foreach_bit(_b, _cm) {                                             \
            if (slot_reader_count[_b + 1] &&                                  \
                slot_reader_len[_b + 1] == UINT8_MAX) {                       \
               _need_full = true;                                             \
               break;                                                         \
            }                                                                 \
         }                                                                    \
         if (_need_full) {                                                    \
            for (unsigned _r = 0; _r < token_count; ++_r)                     \
               reader_slots[_r] &= (uint16_t)~_cm;                            \
            u_foreach_bit(_b, _cm) {                                          \
               slot_reader_count[_b + 1] = 0;                                 \
               slot_reader_len[_b + 1] = 0;                                   \
            }                                                                 \
         } else {                                                             \
            u_foreach_bit(_b, _cm) {                                          \
               const unsigned _s = _b + 1;                                    \
               const uint16_t _rm = (uint16_t)~(1u << _b);                    \
               for (unsigned _k = 0; _k < slot_reader_len[_s]; ++_k)          \
                  reader_slots[slot_reader_tokens[_s][_k]] &= _rm;            \
               slot_reader_count[_s] = 0;                                     \
               slot_reader_len[_s] = 0;                                       \
            }                                                                 \
         }                                                                    \
         active_reader_slots &= (uint16_t)~_cm;                               \
      }                                                                       \
   } while (0)

#define AGX3_CLEAR_LOAD_MASK(MASK)                                            \
   do {                                                                       \
      const uint16_t _cm = (MASK) & active_load_slots;                        \
      if (_cm) {                                                              \
         u_foreach_bit(_b, _cm) {                                             \
            slot_load_count[_b + 1] = 0;                                      \
            slot_load_overflow[_b + 1] = false;                               \
         }                                                                    \
         active_load_slots &= (uint16_t)~_cm;                                 \
      }                                                                       \
   } while (0)

   for (unsigned i = 0; i < n; ++i) {
      const struct agx3_slot_instr *I = &instrs[i];
      if (I->cf != AGX3_SLOT_CF_NONE && I->cf != AGX3_SLOT_CF_DRAIN)
         goto out_free;
      if (I->nr_srcs > AGX3_SLOT_MAX_REGS || I->nr_dsts > AGX3_SLOT_MAX_REGS)
         goto out_free;
      if (I->preferred_slot > nslots || (!I->is_async && I->preferred_slot))
         goto out_free;
      if (I->coalesce_src > I->nr_srcs || (!I->is_async && I->coalesce_src))
         goto out_free;
      if (I->join_class == AGX3_SLOT_JOIN_MIXED ||
          (I->join_class && (!I->is_async || !I->join_limit || I->join_limit > 8)) ||
          (!I->join_class && (I->join_limit || I->prefer_join)))
         goto out_free;
      const uint16_t valid_slots = (uint16_t)((1u << nslots) - 1u);
      const unsigned cap =
         I->max_slot && I->max_slot < nslots ? I->max_slot : nslots;
      const uint16_t cap_slots = (uint16_t)((1u << cap) - 1u);
      if ((I->nr_srcs < 32 && (I->late_src_mask >> I->nr_srcs)) ||
          (!I->is_async && I->late_src_mask))
         goto out_free;
      if ((I->transient_slots & ~valid_slots) ||
          (I->preferred_slot &&
           (I->transient_slots & (1u << (I->preferred_slot - 1)))) ||
          (I->is_async && !I->preferred_slot &&
           !(cap_slots & ~I->transient_slots)))
         goto out_free;
      if (I->load_order.active &&
          (!I->is_async ||
           I->load_order.byte_end <= I->load_order.byte_start ||
           (!I->load_order.base_is_uniform &&
            I->load_order.base_reg > AGX3_SLOT_GPR_TOKENS - 4u) ||
           (I->load_order.has_idx_reg &&
            I->load_order.idx_reg > AGX3_SLOT_GPR_TOKENS - 2u)))
         goto out_free;
      if (I->texture_read && !I->is_async)
         goto out_free;

      out[i].pending_before = pending;
      uint16_t wait_mask = 0;
      if (I->drain) {
         wait_mask = pending;
         for (unsigned slot = 1; slot <= nslots; ++slot)
            if (pending & (1u << (slot - 1)))
               slot_waited[slot] = true;
      }
      /* Write-after-read through memory: a texture read still in flight may
       * observe a later image write to the same texel, so the write waits
       * for those reads even when it does not consume their results. */
      if (I->after_texture_reads) {
         u_foreach_bit(b, texture_read_slots & pending) {
            if (!slot_waited[b + 1]) {
               wait_mask |= (uint16_t)(1u << b);
               slot_waited[b + 1] = true;
            }
         }
      }
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         const uint16_t r = I->src[s];
         if (r >= AGX3_SLOT_NUM_TOKENS)
            goto out_free;
         u_foreach_bit(b, reg_slots[r]) {
            if (!slot_waited[b + 1]) {
               wait_mask |= (uint16_t)(1u << b);
               slot_waited[b + 1] = true;
            }
         }
      }

      /*
       * Write-after-write. An async result that is still in flight for this
       * register lands LATER than this instruction, so a synchronous write
       * here is silently overwritten by the load when it retires -- and any
       * consumer that waits the slot then reads the loaded word instead of
       * the computed one. Mesa's own AGX2 pass checks this case explicitly
       * (agx_insert_waits.c, "Check for write-after-write"); omitting it here
       * produced no diagnostic, just wrong values on hardware.
       *
       * This runs before the bookkeeping below, so reg_slots[] still names the
       * previous writers rather than this instruction.
       */
      for (unsigned d = 0; d < I->nr_dsts; ++d) {
         const uint16_t r = I->dst[d];
         if (r >= AGX3_SLOT_NUM_TOKENS)
            goto out_free;
         u_foreach_bit(b, reg_slots[r]) {
            if (!slot_waited[b + 1]) {
               wait_mask |= (uint16_t)(1u << b);
               slot_waited[b + 1] = true;
            }
         }

         /* Write-after-read: retire every async op still reading this
          * register before redefining it. */
         if (active_reader_slots) {
            uint16_t readers = reader_slots[r];
            while (readers) {
               const unsigned bit = (unsigned)(readers & (~readers + 1u));
               const uint8_t reader = (uint8_t)(__builtin_ctz(bit) + 1);
               readers &= (uint16_t)~bit;
               if (!slot_waited[reader]) {
                  wait_mask |= (uint16_t)bit;
                  slot_waited[reader] = true;
               }
            }
         }
      }

      /* AGX3 non-coherent device-load ordering: retire any still-pending slot
       * holding a same-base/same-index load whose byte range is not strictly
       * below this load. */
      if (I->load_order.active && active_load_slots) {
         u_foreach_bit(b, active_load_slots) {
            const unsigned slot = b + 1;
            if (slot_waited[slot])
               continue;
            if (agx3_slot_load_conflicts(&I->load_order, slot_loads[slot],
                                         slot_load_count[slot],
                                         slot_load_overflow[slot])) {
               wait_mask |= (uint16_t)(1u << b);
               slot_waited[slot] = true;
            }
         }
      }

      /* A compound instruction may use a scoreboard slot internally, for
       * example PACK_SMPIR/COPY producers followed by a TEX which waits for
       * them. Retire a prior generation before reusing the slot, then forget
       * its aliases: the prewait has made those GPR values synchronous and
       * the internal generation is consumed before this logical instruction
       * returns. */
      if (I->transient_slots) {
         u_foreach_bit(b, I->transient_slots) {
            const unsigned slot = b + 1;
            const uint16_t bit = (uint16_t)(1u << b);
            const bool live_slot =
               slot_reg_count[slot] != 0 || slot_reader_count[slot] != 0 ||
               (pending & bit) != 0;
            AGX3_CLEAR_REG_SLOT(slot);
            if (live_slot && !slot_waited[slot])
               wait_mask |= bit;
            slot_waited[slot] = true;
            slot_reissuable[slot] = false;
            slot_join_class[slot] = 0;
            slot_join_count[slot] = 0;
            slot_load_count[slot] = 0;
            slot_load_overflow[slot] = false;
            active_load_slots &= (uint16_t)~bit;
            pending &= (uint16_t)~bit;
         }
      }

      /* Every slot this instruction waited is now retired, so the registers
       * its async ops were reading are free again. */
      AGX3_CLEAR_READER_MASK(wait_mask);
      AGX3_CLEAR_LOAD_MASK(wait_mask);

      if (I->is_async) {
         /*
          * A slot names one generation at a time. Issuing it while an earlier
          * generation is still outstanding for a live result leaves that
          * result's consumer waiting on the new generation instead, so it can
          * read its register before the older operation has written it. The
          * round-robin allocation therefore skips such slots, and when every
          * slot is in that state it waits the old generation out first.
          *
          * A preferred slot keeps its witnessed protocol: Apple's fragment
          * tile loads, for one, issue slot 6 again for each tile read. So
          * does an instruction that reissues live slots, such as a fragment
          * coefficient load, which has no wait field: it only skips a slot
          * whose live generation some other kind of instruction issued, and
          * when every slot is in that state it takes the next one as before.
          */
         uint8_t slot = I->preferred_slot;
         if (!slot) {
            if (I->coalesce_src) {
               const unsigned source = I->src[I->coalesce_src - 1];
               /* Only a source with one possible producer. */
               const uint16_t producers = reg_slots[source];
               const uint8_t producer_slot =
                  util_bitcount(producers) == 1
                     ? (uint8_t)(__builtin_ctz(producers) + 1) : 0;
               if (producer_slot && producer_slot <= cap &&
                   slot_waited[producer_slot] &&
                   !(I->transient_slots & (1u << (producer_slot - 1))))
                  slot = producer_slot;
            }
            if (I->prefer_join && !slot) {
               for (unsigned t = 0; t < nslots && !slot; ++t) {
                  const uint8_t candidate = (uint8_t)((next + t) % nslots + 1);
                  if (candidate > cap ||
                      (I->transient_slots & (1u << (candidate - 1))))
                     continue;
                  if (!slot_waited[candidate] &&
                      slot_join_class[candidate] == I->join_class &&
                      slot_join_count[candidate] < I->join_limit)
                     slot = candidate;
               }
            }
            /* Prefer an already-waited or unused slot before joining or
             * reissuing a live generation, so independent instructions do not
             * unnecessarily serialize onto a single scoreboard slot. */
            for (unsigned t = 0; t < nslots && !slot; ++t) {
               const uint8_t candidate = (uint8_t)((next + t) % nslots + 1);
               if (candidate > cap ||
                   (I->transient_slots & (1u << (candidate - 1))))
                  continue;
               if (slot_waited[candidate] ||
                   (slot_reg_count[candidate] == 0 &&
                    slot_reader_count[candidate] == 0 &&
                    !(active_load_slots & (1u << (candidate - 1)))))
                  slot = candidate;
            }
            if (!slot && (I->reissues_live_slot || I->join_class)) {
               for (unsigned t = 0; t < nslots && !slot; ++t) {
                  const uint8_t candidate = (uint8_t)((next + t) % nslots + 1);
                  if (candidate > cap ||
                      (I->transient_slots & (1u << (candidate - 1))))
                     continue;
                  if ((I->reissues_live_slot && slot_reissuable[candidate]) ||
                      (I->join_class &&
                       slot_join_class[candidate] == I->join_class &&
                       slot_join_count[candidate] < I->join_limit))
                     slot = candidate;
               }
            }
            if (!slot) {
               for (unsigned t = 0; t < nslots && !slot; ++t) {
                  const uint8_t candidate = (uint8_t)((next + t) % nslots + 1);
                  if (candidate > cap ||
                      (I->transient_slots & (1u << (candidate - 1))))
                     continue;
                  slot = candidate;
               }
               if (!slot)
                  goto out_free;
               if (!I->reissues_live_slot) {
                  wait_mask |= (uint16_t)(1u << (slot - 1));
                  slot_waited[slot] = true;
               }
            }
            next = slot % nslots;
         }

         /* A preferred/reissuable native instruction may normally join an
          * in-region generation. The external loader's generation is not
          * part of that protocol: retire it before any slot reuse. */
         if ((entry_pending & (1u << (slot - 1))) && !slot_waited[slot]) {
            wait_mask |= (uint16_t)(1u << (slot - 1));
            slot_waited[slot] = true;
         }

         /* A joined queue must complete before an incompatible producer
          * replaces it. In particular, an SCS completion or a texture
          * publication must not inherit a pending device-read generation. */
         if (!slot_waited[slot] && slot_join_count[slot] &&
             ((slot_join_class[slot] != I->join_class) ||
              (I->join_class && slot_join_count[slot] >= I->join_limit))) {
            wait_mask |= (uint16_t)(1u << (slot - 1));
            slot_waited[slot] = true;
         }

         out[i].wait_mask = wait_mask;
         out[i].slot = slot;
         entry_pending &= (uint16_t)~wait_mask;
         pending &= (uint16_t)~wait_mask;
         pending |= (uint16_t)(1u << (slot - 1));

         /* Allocation can add a wait when every generation is occupied.
          * Retire its payload readers before recording this instruction. */
         AGX3_CLEAR_READER_MASK(wait_mask);
         AGX3_CLEAR_LOAD_MASK(wait_mask);

         /* Reusing an already-synchronized slot starts a new dependency
          * generation. Retire the old generation's register aliases before
          * publishing the new result, otherwise an unrelated later write can
          * consume the new generation's wait and hide it from its consumer. */
         const bool new_join = slot_waited[slot] ||
                               slot_join_class[slot] != I->join_class;
         const uint16_t slot_bit = (uint16_t)(1u << (slot - 1));
         if (slot_waited[slot]) {
            AGX3_CLEAR_REG_SLOT(slot);
            AGX3_CLEAR_LOAD_MASK(slot_bit);
            texture_read_slots &= (uint16_t)~slot_bit;
         }
         /* A live generation the slot is reissued over keeps its texture
          * reads: one wait of the slot retires both. */
         if (I->texture_read)
            texture_read_slots |= slot_bit;
         agx3_slot_invalidate_loads(slot_loads, slot_load_count,
                                    slot_load_overflow, &active_load_slots,
                                    I->dst, I->nr_dsts);
         slot_waited[slot] = false; /* freshly outstanding */
         slot_reissuable[slot] = I->reissues_live_slot;
         slot_join_count[slot] = I->join_class ?
            (new_join ? 1 : slot_join_count[slot] + 1) : 0;
         slot_join_class[slot] = I->join_class;
         if (I->load_order.active) {
            const struct agx3_slot_live_load entry =
               agx3_slot_live_load_from_order(&I->load_order);
            agx3_slot_add_live_load(slot_loads[slot], &slot_load_count[slot],
                                    &slot_load_overflow[slot], &entry);
            active_load_slots |= slot_bit;
         }
         for (unsigned d = 0; d < I->nr_dsts; ++d) {
            const uint16_t r = I->dst[d];
            if (r >= AGX3_SLOT_NUM_TOKENS)
               goto out_free;
            const uint16_t old = reg_slots[r];
            if (old) {
               u_foreach_bit(ob, old)
                  slot_reg_count[ob + 1]--;
            }
            reg_slots[r] = slot_bit;
            slot_reg_count[slot]++;
            if (slot_reg_len[slot] < AGX3_SLOT_TRACK_CAP)
               slot_reg_tokens[slot][slot_reg_len[slot]++] = r;
            else
               slot_reg_len[slot] = UINT8_MAX;
         }
         if ((I->latches_srcs || I->late_src_mask) && I->nr_srcs) {
            if (!reader_slots_init) {
               memset(reader_slots, 0, token_count * sizeof(reader_slots[0]));
               reader_slots_init = true;
            }
            active_reader_slots |= slot_bit;
            for (unsigned s = 0; s < I->nr_srcs; ++s) {
               if (I->latches_srcs || (I->late_src_mask & (UINT32_C(1) << s))) {
                  const uint16_t r = I->src[s];
                  if (!(reader_slots[r] & slot_bit)) {
                     reader_slots[r] |= slot_bit;
                     slot_reader_count[slot]++;
                     if (slot_reader_len[slot] < AGX3_SLOT_TRACK_CAP)
                        slot_reader_tokens[slot][slot_reader_len[slot]++] = r;
                     else
                        slot_reader_len[slot] = UINT8_MAX;
                  }
               }
            }
         }
      } else {
         out[i].wait_mask = wait_mask;
         out[i].slot = 0;
         entry_pending &= (uint16_t)~wait_mask;
         pending &= (uint16_t)~wait_mask;
         agx3_slot_invalidate_loads(slot_loads, slot_load_count,
                                    slot_load_overflow, &active_load_slots,
                                    I->dst, I->nr_dsts);
         for (unsigned d = 0; d < I->nr_dsts; ++d) {
            const uint16_t r = I->dst[d];
            if (r >= AGX3_SLOT_NUM_TOKENS)
               goto out_free;
            const uint16_t old = reg_slots[r];
            if (old) {
               u_foreach_bit(ob, old)
                  slot_reg_count[ob + 1]--;
               reg_slots[r] = 0; /* synchronous result, no wait needed */
            }
         }
      }

      /* Emission retires every outstanding generation before a draining
       * control-flow boundary. Start the code after it from that empty
       * scoreboard, so allocation neither skips nor waits for generations
       * the drain already retired. */
      if (I->cf != AGX3_SLOT_CF_NONE) {
         for (unsigned slot = 1; slot <= nslots; ++slot)
            AGX3_CLEAR_REG_SLOT(slot);
         AGX3_CLEAR_READER_MASK(active_reader_slots);
         AGX3_CLEAR_LOAD_MASK(active_load_slots);
         pending = 0;
         entry_pending = 0;
         texture_read_slots = 0;
         for (unsigned slot = 1; slot <= nslots; ++slot) {
            slot_waited[slot] = true;
            slot_reissuable[slot] = false;
            slot_join_count[slot] = 0;
            slot_join_class[slot] = 0;
         }
      }

      /* The arms of an if join (enum agx3_slot_cf): each starts from the
       * state at the if, an else's arm also from what the first arm left in
       * flight, and the code after the pop from both arms' ends. A path no
       * lane takes still contributes its state, since its waits did not
       * run. */
#define AGX3_SLOT_SAVE(S)                                                     \
   do {                                                                       \
      memcpy((S)->reg_slots, reg_slots, token_count * sizeof(reg_slots[0])); \
      if (active_reader_slots)                                                \
         memcpy((S)->reader_slots, reader_slots,                              \
                token_count * sizeof(reader_slots[0]));                       \
      (S)->pending = pending;                                                \
      (S)->entry_pending = entry_pending;                                    \
      (S)->active_reader_slots = active_reader_slots;                        \
      (S)->active_load_slots = active_load_slots;                            \
      (S)->texture_read_slots = texture_read_slots;                          \
      if (active_load_slots) {                                               \
         memcpy((S)->load_count, slot_load_count, sizeof(slot_load_count));  \
         memcpy((S)->load_overflow, slot_load_overflow,                      \
                sizeof(slot_load_overflow));                                 \
         u_foreach_bit(_b, active_load_slots) {                              \
            const unsigned _s = _b + 1;                                      \
            if (slot_load_count[_s])                                         \
               memcpy((S)->loads[_s], slot_loads[_s],                        \
                      slot_load_count[_s] * sizeof(slot_loads[_s][0]));      \
         }                                                                   \
      }                                                                      \
      memcpy((S)->waited, slot_waited, sizeof(slot_waited));                 \
      memcpy((S)->reissuable, slot_reissuable, sizeof(slot_reissuable));     \
      memcpy((S)->join_class, slot_join_class, sizeof(slot_join_class));     \
      memcpy((S)->join_count, slot_join_count, sizeof(slot_join_count));     \
      memcpy((S)->reg_count, slot_reg_count, sizeof(slot_reg_count));        \
      memcpy((S)->reader_count, slot_reader_count,                           \
             sizeof(slot_reader_count));                                      \
   } while (0)
#define AGX3_SLOT_RESTORE(S)                                                  \
   do {                                                                       \
      memcpy(reg_slots, (S)->reg_slots, token_count * sizeof(reg_slots[0])); \
      if ((S)->active_reader_slots) {                                         \
         memcpy(reader_slots, (S)->reader_slots,                              \
                token_count * sizeof(reader_slots[0]));                       \
         reader_slots_init = true;                                            \
      } else if (active_reader_slots) {                                       \
         memset(reader_slots, 0, token_count * sizeof(reader_slots[0]));      \
      }                                                                       \
      pending = (S)->pending;                                                \
      entry_pending = (S)->entry_pending;                                    \
      active_reader_slots = (S)->active_reader_slots;                        \
      active_load_slots = (S)->active_load_slots;                            \
      texture_read_slots = (S)->texture_read_slots;                          \
      if (active_load_slots) {                                               \
         memcpy(slot_load_count, (S)->load_count, sizeof(slot_load_count));  \
         memcpy(slot_load_overflow, (S)->load_overflow,                      \
                sizeof(slot_load_overflow));                                 \
         u_foreach_bit(_b, active_load_slots) {                              \
            const unsigned _s = _b + 1;                                      \
            if (slot_load_count[_s])                                         \
               memcpy(slot_loads[_s], (S)->loads[_s],                        \
                      slot_load_count[_s] * sizeof(slot_loads[_s][0]));      \
         }                                                                   \
      } else {                                                               \
         memset(slot_load_count, 0, sizeof(slot_load_count));                \
         memset(slot_load_overflow, 0, sizeof(slot_load_overflow));          \
      }                                                                      \
      memcpy(slot_waited, (S)->waited, sizeof(slot_waited));                 \
      memcpy(slot_reissuable, (S)->reissuable, sizeof(slot_reissuable));     \
      memcpy(slot_join_class, (S)->join_class, sizeof(slot_join_class));     \
      memcpy(slot_join_count, (S)->join_count, sizeof(slot_join_count));     \
      memcpy(slot_reg_count, (S)->reg_count, sizeof(slot_reg_count));        \
      memcpy(slot_reader_count, (S)->reader_count,                           \
             sizeof(slot_reader_count));                                      \
      for (unsigned _s = 1; _s <= nslots; ++_s) {                             \
         slot_reg_len[_s] = slot_reg_count[_s] ? UINT8_MAX : 0;               \
         slot_reader_len[_s] = slot_reader_count[_s] ? UINT8_MAX : 0;         \
      }                                                                       \
   } while (0)
#define AGX3_SLOT_JOIN(S)                                                     \
   do {                                                                       \
      for (unsigned r = 0; r < token_count; ++r) {                           \
         const uint16_t _old = reg_slots[r];                                 \
         const uint16_t _add = (S)->reg_slots[r] & (uint16_t)~_old;          \
         if (_add) {                                                         \
            reg_slots[r] = (uint16_t)(_old | _add);                          \
            u_foreach_bit(_b, _add)                                          \
               slot_reg_count[_b + 1]++;                                     \
         }                                                                   \
      }                                                                      \
      if ((S)->active_reader_slots) {                                        \
         if (!reader_slots_init) {                                           \
            memset(reader_slots, 0, token_count * sizeof(reader_slots[0]));  \
            reader_slots_init = true;                                        \
         }                                                                   \
         for (unsigned r = 0; r < token_count; ++r) {                        \
            const uint16_t _old = reader_slots[r];                           \
            const uint16_t _add = (S)->reader_slots[r] & (uint16_t)~_old;    \
            if (_add) {                                                      \
               reader_slots[r] = (uint16_t)(_old | _add);                    \
               u_foreach_bit(_b, _add)                                       \
                  slot_reader_count[_b + 1]++;                               \
            }                                                                \
         }                                                                   \
      }                                                                      \
      for (unsigned slot = 1; slot <= nslots; ++slot) {                      \
         const uint16_t bit = (uint16_t)(1u << (slot - 1));                  \
         const bool here = pending & bit, there = (S)->pending & bit;        \
         if (here && there) {                                                \
            slot_reissuable[slot] &= (S)->reissuable[slot];                  \
            if (slot_join_class[slot] != (S)->join_class[slot]) {            \
               slot_join_class[slot] = AGX3_SLOT_JOIN_MIXED;                 \
               slot_join_count[slot] = 1;                                    \
            } else {                                                         \
               slot_join_count[slot] =                                       \
                  MAX2(slot_join_count[slot], (S)->join_count[slot]);        \
            }                                                                \
         } else if (there) {                                                 \
            slot_reissuable[slot] = (S)->reissuable[slot];                   \
            slot_join_class[slot] = (S)->join_class[slot];                   \
            slot_join_count[slot] = (S)->join_count[slot];                   \
         }                                                                   \
         /* Synchronised exactly when no joined path left it pending. */    \
         slot_waited[slot] = !here && !there;                                \
         if (slot_reg_count[slot])                                           \
            slot_reg_len[slot] = UINT8_MAX;                                  \
         if (slot_reader_count[slot])                                        \
            slot_reader_len[slot] = UINT8_MAX;                               \
      }                                                                      \
      texture_read_slots = (uint16_t)((texture_read_slots & pending) |       \
                                      ((S)->texture_read_slots &             \
                                       (S)->pending));                       \
      pending |= (S)->pending;                                               \
      entry_pending |= (S)->entry_pending;                                   \
      active_reader_slots |= (S)->active_reader_slots;                       \
      if (active_load_slots) {                                               \
         u_foreach_bit(_b, active_load_slots) {                              \
            const unsigned _s = _b + 1;                                      \
            for (unsigned _k = 0; _k < slot_load_count[_s]; ++_k)            \
               slot_loads[_s][_k].flags |= AGX3_SLOT_LOAD_CF_PINNED;         \
         }                                                                   \
      }                                                                      \
      if ((S)->active_load_slots) {                                          \
         u_foreach_bit(_b, (S)->active_load_slots) {                         \
            const unsigned _s = _b + 1;                                      \
            active_load_slots |= (uint16_t)(1u << _b);                       \
            if ((S)->load_overflow[_s]) {                                    \
               slot_load_overflow[_s] = true;                                \
            } else if (!slot_load_overflow[_s]) {                            \
               for (unsigned _k = 0; _k < (S)->load_count[_s]; ++_k) {       \
                  struct agx3_slot_live_load _e = (S)->loads[_s][_k];        \
                  _e.flags |= AGX3_SLOT_LOAD_CF_PINNED;                      \
                  agx3_slot_add_live_load(slot_loads[_s],                    \
                                          &slot_load_count[_s],              \
                                          &slot_load_overflow[_s], &_e);     \
               }                                                             \
            }                                                                \
         }                                                                   \
      }                                                                      \
   } while (0)
      /* A break's lanes resume at its loop's pop with what they left in
       * flight; the lanes that stay continue with the same state. */
      if (I->cf_break) {
         if (I->cf_break > depth)
            goto out_free;
         struct agx3_slot_level *L = &lv->levels[depth - I->cf_break];
         if (!L->loop)
            goto out_free;
         if (!L->has_break) {
            AGX3_SLOT_SAVE(&L->breaks);
            L->has_break = true;
         } else {
            AGX3_SLOT_SAVE(&lv->scratch);
            AGX3_SLOT_JOIN(&L->breaks);
            AGX3_SLOT_SAVE(&L->breaks);
            AGX3_SLOT_RESTORE(&lv->scratch);
         }
      }
      if (I->cf_else) {
         if (!depth)
            goto out_free;
         struct agx3_slot_level *L = &lv->levels[depth - 1];
         if (L->arm) {
            if (L->has_else)
               goto out_free;
            AGX3_SLOT_SAVE(&L->then_end);
            L->has_else = true;
            AGX3_SLOT_JOIN(&L->at_if);
         }
      }
      for (unsigned p = 0; p < I->cf_pop; ++p) {
         if (!depth)
            goto out_free;
         const struct agx3_slot_level *L = &lv->levels[--depth];
         /* An arm, or a loop's breaks, keep state only when its pop closes
          * it alone. */
         if ((L->arm || L->has_break) && I->cf_pop != 1)
            goto out_free;
         if (L->arm)
            AGX3_SLOT_JOIN(L->has_else ? &L->then_end : &L->at_if);
         if (L->has_break)
            AGX3_SLOT_JOIN(&L->breaks);
      }
      for (unsigned p = 0; p < I->cf_push; ++p) {
         if (depth >= lv->max_depth)
            goto out_free;
         struct agx3_slot_level *L = &lv->levels[depth++];
         L->arm = I->cf_arm;
         L->has_else = false;
         L->loop = I->cf_loop;
         L->has_break = false;
         if (L->arm)
            AGX3_SLOT_SAVE(&L->at_if);
      }
#undef AGX3_SLOT_JOIN
#undef AGX3_SLOT_RESTORE
#undef AGX3_SLOT_SAVE
#undef AGX3_CLEAR_LOAD_MASK
#undef AGX3_CLEAR_READER_MASK
#undef AGX3_CLEAR_REG_SLOT
   }

   ok = true;

out_free:
   if (reg_slots != stack_reg_slots)
      free(reg_slots);
   if (reader_slots != stack_reader_slots)
      free(reader_slots);
   return ok;
}

/* Size the per-level snapshots like agx3_slot_assign_core() sizes its token
 * domain, run it, and free them. */
static bool
agx3_slot_assign_initial(const struct agx3_slot_instr *instrs, unsigned n,
                         unsigned nslots, const struct agx3_slot_entry *entry,
                         unsigned entry_count,
                         const struct agx3_slot_live_range *live,
                         unsigned live_count, struct agx3_slot_result *out)
{
   if (instrs == NULL || out == NULL || nslots < 1 || nslots > 8 ||
       (entry_count && entry == NULL) || entry_count > AGX3_SLOT_NUM_TOKENS ||
       (live_count && live == NULL) || live_count > AGX3_SLOT_NUM_TOKENS)
      return false;

   size_t instr_bytes = 0, out_bytes = 0, entry_bytes = 0, live_bytes = 0;
   if (!agx3_slot_span_bytes(n, sizeof(*instrs), &instr_bytes) ||
       !agx3_slot_span_bytes(n, sizeof(*out), &out_bytes) ||
       !agx3_slot_span_bytes(entry_count, sizeof(*entry), &entry_bytes) ||
       !agx3_slot_span_bytes(live_count, sizeof(*live), &live_bytes))
      return false;
   if (agx3_slot_spans_overlap(out, out_bytes, instrs, instr_bytes) ||
       agx3_slot_spans_overlap(out, out_bytes, entry, entry_bytes) ||
       agx3_slot_spans_overlap(out, out_bytes, live, live_bytes))
      return false;

   unsigned depth = 0, max_depth = 0;
   for (unsigned i = 0; i < n; ++i) {
      if (instrs[i].cf_pop > depth)
         return false;
      depth -= instrs[i].cf_pop;
      if (instrs[i].cf_push > UINT_MAX - depth)
         return false;
      depth += instrs[i].cf_push;
      max_depth = MAX2(max_depth, depth);
   }

   unsigned stride = agx3_slot_token_count(instrs, n);
   for (unsigned i = 0; entry && i < entry_count; ++i)
      stride = MAX2(stride, (unsigned)entry[i].token + 1u);
   for (unsigned i = 0; live && i < live_count; ++i)
      stride = MAX2(stride, (unsigned)live[i].first + live[i].count);
   stride = MIN2(stride, AGX3_SLOT_NUM_TOKENS);

   struct agx3_slot_level stack_levels[8];
   uint16_t stack_arena[4096];
   struct agx3_slot_levels lv = {.max_depth = max_depth};
   uint16_t *arena = NULL;
   if (max_depth) {
      const size_t max_depth_sz = max_depth;
      if (max_depth_sz > SIZE_MAX / sizeof(*lv.levels) ||
          max_depth_sz > (SIZE_MAX - 1u) / 3u)
         return false;
      const size_t states = max_depth_sz * 3u + 1u;
      const size_t state_elems = (size_t)stride * 2u;
      if (state_elems == 0 || states > SIZE_MAX / state_elems)
         return false;
      const size_t arena_elems = states * state_elems;
      if (arena_elems > SIZE_MAX / sizeof(uint16_t))
         return false;
      lv.levels = max_depth <= ARRAY_SIZE(stack_levels)
                     ? stack_levels
                     : calloc(max_depth, sizeof(*lv.levels));
      arena = arena_elems <= ARRAY_SIZE(stack_arena)
                 ? stack_arena
                 : calloc(arena_elems, sizeof(uint16_t));
      if (!lv.levels || !arena) {
         if (lv.levels != stack_levels)
            free(lv.levels);
         if (arena != stack_arena)
            free(arena);
         return false;
      }
      if (lv.levels == stack_levels)
         memset(stack_levels, 0, max_depth * sizeof(*lv.levels));
      uint16_t *base = arena;
      lv.scratch.reg_slots = base;
      lv.scratch.reader_slots = base + stride;
      base += 2 * stride;
      for (unsigned d = 0; d < max_depth; ++d) {
         struct agx3_slot_state *level[] = {
            &lv.levels[d].at_if, &lv.levels[d].then_end, &lv.levels[d].breaks,
         };
         for (unsigned i = 0; i < ARRAY_SIZE(level); ++i, base += 2 * stride) {
            level[i]->reg_slots = base;
            level[i]->reader_slots = base + stride;
         }
      }
   }

   const bool ok = agx3_slot_assign_core(instrs, n, nslots, entry, entry_count,
                                         live, live_count, out, &lv, stride);
   if (lv.levels != stack_levels)
      free(lv.levels);
   if (arena != stack_arena)
      free(arena);
   return ok;
}

bool
agx3_slot_assign_with_entry(const struct agx3_slot_instr *instrs, unsigned n,
                            unsigned nslots, const struct agx3_slot_entry *entry,
                            unsigned entry_count, struct agx3_slot_result *out)
{
   return agx3_slot_assign_initial(instrs, n, nslots, entry, entry_count,
                                   NULL, 0, out);
}

bool
agx3_slot_assign_with_live(const struct agx3_slot_instr *instrs, unsigned n,
                           unsigned nslots,
                           const struct agx3_slot_live_range *live,
                           unsigned live_count, struct agx3_slot_result *out)
{
   return agx3_slot_assign_initial(instrs, n, nslots, NULL, 0,
                                   live, live_count, out);
}

bool
agx3_slot_assign(const struct agx3_slot_instr *instrs, unsigned n,
                 unsigned nslots, struct agx3_slot_result *out)
{
   return agx3_slot_assign_with_entry(instrs, n, nslots, NULL, 0, out);
}

void
agx3_slot_cf_drains(const struct agx3_slot_instr *instrs, unsigned n,
                    const struct agx3_slot_result *res, bool *drained)
{
   if (!n || !instrs || !res || !drained)
      return;

   size_t instr_bytes = 0, res_bytes = 0, drained_bytes = 0;
   if (!agx3_slot_span_bytes(n, sizeof(*instrs), &instr_bytes) ||
       !agx3_slot_span_bytes(n, sizeof(*res), &res_bytes) ||
       !agx3_slot_span_bytes(n, sizeof(*drained), &drained_bytes))
      return;
   if (agx3_slot_spans_overlap(drained, drained_bytes, instrs, instr_bytes) ||
       agx3_slot_spans_overlap(drained, drained_bytes, res, res_bytes))
      return;

   for (unsigned i = 0; i < n; ++i) {
      drained[i] = instrs[i].cf == AGX3_SLOT_CF_DRAIN &&
                   (res[i].pending_before & ~res[i].wait_mask);
   }
}
