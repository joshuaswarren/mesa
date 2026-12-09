/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_funop_core.h"

#include "agx3_binder.h"

#include <stddef.h>
#include <string.h>

#define KV(f, v) {(uint16_t)(f), (uint64_t)(v)}
#define NELEM(a) (sizeof(a) / sizeof((a)[0]))

static bool
ranges_overlap(const void *a, size_t a_len, const void *b, size_t b_len)
{
   if (a == NULL || b == NULL || a_len == 0 || b_len == 0)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start <= b_start)
      return (b_start - a_start) < a_len;
   return (a_start - b_start) < b_len;
}

/*
 * Per-mnemonic canonical baselines, taken verbatim from the decoded bare
 * witnesses (transcendental-int-re analysis.json `baselines`, corpus_frag for
 * the gradients). f9/f10/f25/f26 select the operand shape. The legacy replay
 * entry point preserves the witnesses' f11/f27/f29 lifetime fields and
 * f40(b)/f42(c) waits. G17G runtime encoding overrides them with the actual
 * post-RA lifetimes and scheduler dependencies. On AGX3c the class
 * discriminator f33=3 plus the f34
 * op-select join the baseline (f32sinc uses a distinct word0 without f42).
 */
struct funop_form {
   enum agx3_mnemonic mnemonic;
   int rint_mode;                     /* f43, or -1 when not f32rint */
   bool wait_ok;                      /* wait fields grade A in the map */
   const struct agx3_field_kv *base_b;
   unsigned nbase_b;
   const struct agx3_field_kv *base_c;
   unsigned nbase_c;
};

/* AGX3b: the four-mode f32rint / f32log2 / f32exp2 share one shape. */
static const struct agx3_field_kv b_rint_like[] = {
   KV(9, 2), KV(10, 2), KV(25, 2), KV(26, 2), KV(29, 1), KV(40, 1),
};
/* f32sinc and f32dfdx carry the f11/f27 source-hint pair instead. */
static const struct agx3_field_kv b_sinc_like[] = {
   KV(9, 2), KV(10, 2), KV(11, 1), KV(25, 2), KV(26, 2), KV(27, 1),
};
/* The canonical f32dfdy witness has f11 but not f27. */
static const struct agx3_field_kv b_dfdy[] = {
   KV(9, 2), KV(10, 2), KV(11, 1), KV(25, 2), KV(26, 2),
};

/* AGX3c: same shapes plus the f33=3 class selector and per-op f34. */
static const struct agx3_field_kv c_rint[] = {
   KV(9, 2),  KV(10, 2), KV(25, 2), KV(26, 2), KV(29, 1),
   KV(33, 3), KV(34, 65), KV(42, 1),
};
static const struct agx3_field_kv c_log2[] = {
   KV(9, 2),  KV(10, 2), KV(25, 2), KV(26, 2), KV(29, 1),
   KV(33, 3), KV(34, 59), KV(42, 1),
};
static const struct agx3_field_kv c_exp2[] = {
   KV(9, 2),  KV(10, 2), KV(25, 2), KV(26, 2), KV(29, 1),
   KV(33, 3), KV(34, 52), KV(42, 1),
};
static const struct agx3_field_kv c_rsqrt[] = {
   KV(9, 2), KV(10, 2), KV(25, 2), KV(26, 2), KV(33, 3), KV(34, 66),
};
static const struct agx3_field_kv c_sqrt_step[] = {
   KV(9, 2), KV(10, 2), KV(25, 2), KV(26, 2), KV(33, 3), KV(34, 68),
};
static const struct agx3_field_kv c_sinc[] = {
   KV(9, 2),  KV(10, 2), KV(11, 1), KV(25, 2), KV(26, 2), KV(27, 1),
   KV(33, 3), KV(34, 67),
};
static const struct agx3_field_kv c_dfdx[] = {
   KV(9, 2),  KV(10, 2), KV(11, 1), KV(25, 2), KV(26, 2), KV(27, 1),
   KV(33, 3), KV(34, 49),
};
static const struct agx3_field_kv c_dfdy[] = {
   KV(9, 2),  KV(10, 2), KV(11, 1), KV(25, 2), KV(26, 2),
   KV(33, 3), KV(34, 50),
};

static const struct funop_form forms[AGX3_FUNOP_COUNT] = {
   [AGX3_FUNOP_FLOOR] = {AGX3_MN_f32rint, 3, true, b_rint_like, NELEM(b_rint_like),
                         c_rint, NELEM(c_rint)},
   [AGX3_FUNOP_CEIL] = {AGX3_MN_f32rint, 2, true, b_rint_like, NELEM(b_rint_like),
                        c_rint, NELEM(c_rint)},
   [AGX3_FUNOP_TRUNC] = {AGX3_MN_f32rint, 1, true, b_rint_like, NELEM(b_rint_like),
                         c_rint, NELEM(c_rint)},
   [AGX3_FUNOP_RINT] = {AGX3_MN_f32rint, 0, true, b_rint_like, NELEM(b_rint_like),
                        c_rint, NELEM(c_rint)},
   [AGX3_FUNOP_LOG2] = {AGX3_MN_f32log2, -1, true, b_rint_like, NELEM(b_rint_like),
                        c_log2, NELEM(c_log2)},
   [AGX3_FUNOP_EXP2] = {AGX3_MN_f32exp2, -1, true, b_rint_like, NELEM(b_rint_like),
                        c_exp2, NELEM(c_exp2)},
   /* f32sinc is grade B and dfdx/dfdy are absent in the wait-field map, so
    * they fail closed on any wait instead of guessing the bit positions. */
   [AGX3_FUNOP_SINC] = {AGX3_MN_f32sinc, -1, false, b_sinc_like, NELEM(b_sinc_like),
                        c_sinc, NELEM(c_sinc)},
   [AGX3_FUNOP_DFDX] = {AGX3_MN_f32dfdx, -1, false, b_sinc_like, NELEM(b_sinc_like),
                        c_dfdx, NELEM(c_dfdx)},
   [AGX3_FUNOP_DFDY] = {AGX3_MN_f32dfdy, -1, false, b_dfdy, NELEM(b_dfdy),
                        c_dfdy, NELEM(c_dfdy)},
   [AGX3_FUNOP_RSQRT] = {AGX3_MN_f32rsqrt, -1, true, NULL, 0,
                         c_rsqrt, NELEM(c_rsqrt)},
   [AGX3_FUNOP_SQRT_STEP] = {AGX3_MN_f32sqrtstep, -1, true, NULL, 0,
                             c_sqrt_step, NELEM(c_sqrt_step)},
};

static bool
is_b(enum agx_isa_encoding e)
{
   return e == AGX_ISA_ENCODING_AGX3B;
}

bool
agx3_funop_carries_wait(enum agx_isa_encoding enc, enum agx3_funop op)
{
   if ((enc != AGX_ISA_ENCODING_AGX3B && !agx_encoding_is_g17_class(enc)) ||
       (unsigned)op >= AGX3_FUNOP_COUNT)
      return false;

   if (is_b(enc) && forms[op].base_b == NULL)
      return false;

   return forms[op].wait_ok;
}

static bool
agx3_funop_encode_impl(enum agx_isa_encoding enc, enum agx3_funop op, uint16_t dest,
                  uint16_t src, bool src_abs, bool src_neg, bool saturate,
                  uint16_t wait_mask, bool src_live, const struct agx3_funop_runtime *runtime,
                  uint8_t out[AGX3_FUNOP_MAX_LENGTH],
                  uint8_t *len)
{
   if (out == NULL || len == NULL ||
       ranges_overlap(out, AGX3_FUNOP_MAX_LENGTH, len, sizeof(*len)))
      return false;

   const bool has_runtime = runtime != NULL;
   struct agx3_funop_runtime rt = {0};
   if (has_runtime)
      rt = *runtime;

   memset(out, 0, AGX3_FUNOP_MAX_LENGTH);
   *len = 0;

   /*
    * G18G (agx3d) takes the G17G runtime field vectors unchanged: the
    * f32rsqrt, f32rint, f32log2, f32exp2 and f32sqrtstep words of the aligned
    * applegpu_g17g/applegpu_g18g pairs of the j813-linux gpu/m5-*-reference
    * corpus (16 to 24 of each) differ only in their wait slot, and 12 of 16
    * are byte-identical; the glxgears normalize() is one of them
    * (27 00 04 58 2a 20 a3 12 30 00). Only that runtime entry point, whose
    * lifetimes and waits are the caller's, is admitted for agx3d.
    */
   if ((enc != AGX_ISA_ENCODING_AGX3B && !agx_encoding_is_g17_class(enc)) ||
        (unsigned)op >= AGX3_FUNOP_COUNT ||
        (enc == AGX_ISA_ENCODING_AGX3D && !has_runtime))
      return false;

   const bool root = op == AGX3_FUNOP_RSQRT || op == AGX3_FUNOP_SQRT_STEP;
   if (root && !has_runtime)
      return false;
   if (has_runtime && (!agx_encoding_is_g17_class(enc) ||
                       (op > AGX3_FUNOP_EXP2 && !root) ||
                       (rt.src_cache && rt.src_discard)))
      return false;

   const bool dest_16 = has_runtime && rt.dest_16;
   const bool src_16 = has_runtime && rt.src_16;
   if (has_runtime &&
       ((op <= AGX3_FUNOP_RINT && (dest_16 || src_16)) ||
        (op == AGX3_FUNOP_RSQRT && (dest_16 != src_16)) ||
        (op == AGX3_FUNOP_SQRT_STEP && (dest_16 || src_neg || saturate))))
      return false;

   /* Native scalar half registers may be odd; float registers are pairs,
    * so a 32-bit h254 operand encodes as h254:h255 and a 32-bit h255 is
    * refused.
    *
    * The runtime entry point (agx3_funop_encode_runtime() /
    * agx3_funop_encode_g17g()) admits the full eight-bit half-index
    * namespace (h0-h255) that the AGX3C packers, including
    * agx3_alu_unary_m5(), already use. The encoder helper itself supports
    * all five G17-class scalar register unary forms -- f32rint (including
    * AGX3_FUNOP_RINT), f32log2, f32exp2, f32rsqrt and f32sqrtstep -- each
    * of which deposits all of the destination and source index bits
    * identically in the AGX3C and AGX3D (G18G) tables. In production,
    * agx3_emit_funop() routes only G18G f32log2, f32exp2, f32rsqrt and
    * f32sqrtstep here (all four rounding ops fall through to
    * agx3_alu_unary_m5(), and SRSQRT and unsaturated RSQRT are caught
    * earlier in agx3_pack_binary.c by separate ALU helpers). Encodable is not
    * allocatable: RA caps AGX3C and AGX3D at 252 halves (AGX3C_NUM_REGS,
    * AGX3D_NUM_REGS), so h252-h255 only occur in encoder tests.
    *
    * The legacy entry point, agx3_funop_encode_source_lifetime(), keeps its
    * 128-half limit. It serves the fixed AGX3B/AGX3C replay forms and the
    * remaining qualified production forms, and RA constrains the SSA webs of
    * those forms to the low bank (texture_gpr in agx_register_allocate.c), so
    * 128 is the contract those forms are allocated against. */
   const unsigned nr_regs = has_runtime ? 256 : 128;
   if (dest >= nr_regs || src >= nr_regs || (!dest_16 && (dest & 1)) ||
       (!src_16 && (src & 1)))
      return false;

   const struct funop_form *F = &forms[op];

   /* Native saturate is witnessed only on AGX3c (f14); Apple emits a
    * separate saturating f32add on AGX3b. */
   if (saturate && is_b(enc))
      return false;

   const unsigned nslots = is_b(enc) ? 6 : 8;
   if (wait_mask & ~(uint16_t)((1u << nslots) - 1))
      return false;
   if (wait_mask && !F->wait_ok)
      return false;

   struct agx3_field_kv ov[22];
   unsigned n = 0;
   ov[n++] = (struct agx3_field_kv)KV(2, dest);
   ov[n++] = (struct agx3_field_kv)KV(18, src);
   /* G17P rounding/log/exp share f29 as the source-discard bit. Apple's
    * trunc(x) is 2f0056000200b0400600 when x dies and
    * 2f005600020490400600 when x is also stored: only the source register
    * changes and f29 clears. Floor, ceil, log2 and exp2 preserve x likewise.
    * Tessellation's int64 conversion rounds a coordinate which the position
    * calculation reads again, so the baseline's last-use hint is not safe. */
   if (is_b(enc) && op <= AGX3_FUNOP_EXP2)
      ov[n++] = (struct agx3_field_kv)KV(29, !src_live);
   if (src_abs)
      ov[n++] = (struct agx3_field_kv)KV(30, 1);
   if (src_neg)
      ov[n++] = (struct agx3_field_kv)KV(31, 1);
   if (saturate)
      ov[n++] = (struct agx3_field_kv)KV(14, 1);
   if (F->rint_mode >= 0)
      ov[n++] = (struct agx3_field_kv)KV(43, F->rint_mode);

   /* Apple applegpu_g17g witnesses log2(x)*x and exp2(x)*x retain the
    * source (f27=1, f29=0), while their last-use counterparts set f29.
    * The same fields are independently witnessed for all four rint modes.
    * Copying the canonical last-use template here discards live inputs. */
   if (has_runtime) {
      ov[n++] = (struct agx3_field_kv)KV(10, dest_16 ? 1 : 2);
      ov[n++] = (struct agx3_field_kv)KV(26, src_16 ? 1 : 2);
      ov[n++] = (struct agx3_field_kv)KV(11, rt.dest_cache);
      ov[n++] = (struct agx3_field_kv)KV(27, rt.src_cache);
      ov[n++] = (struct agx3_field_kv)KV(29, rt.src_discard);
   }
   /* Wait bits f35..f40 (b) / f35..f42 (c), one per scoreboard slot; on the
    * canonical AGX3b baseline the slot-6 field doubles as the f40 hint. */
   for (unsigned i = 0; i < nslots; ++i) {
      if (has_runtime || (wait_mask & (1u << i)))
         ov[n++] = (struct agx3_field_kv)KV(35 + i, !!(wait_mask & (1u << i)));
   }

   const struct agx3_field_kv *base = is_b(enc) ? F->base_b : F->base_c;
   const unsigned nbase = is_b(enc) ? F->nbase_b : F->nbase_c;

   uint8_t staged[2 * AGX3_MAX_WORDS] = {0};
   uint8_t staged_len = 0;
   if (!agx3_bind_compose(enc, F->mnemonic, agx3_bind_ep(enc, 0), base, nbase,
                          ov, n, staged, &staged_len) ||
       staged_len == 0 || staged_len > AGX3_FUNOP_MAX_LENGTH) {
      memset(out, 0, AGX3_FUNOP_MAX_LENGTH);
      *len = 0;
      return false;
   }

   memset(out, 0, AGX3_FUNOP_MAX_LENGTH);
   memcpy(out, staged, staged_len);
   *len = staged_len;
   return true;
}

bool
agx3_funop_encode(enum agx_isa_encoding enc, enum agx3_funop op, uint16_t dest,
                  uint16_t src, bool src_abs, bool src_neg, bool saturate,
                  uint16_t wait_mask, uint8_t out[AGX3_FUNOP_MAX_LENGTH],
                  uint8_t *len)
{
   return agx3_funop_encode_impl(enc, op, dest, src, src_abs, src_neg, saturate,
                                 wait_mask, false, NULL, out, len);
}

bool
agx3_funop_encode_g17g(enum agx3_funop op, uint16_t dest, uint16_t src,
                       bool src_abs, bool src_neg, bool saturate,
                       uint16_t wait_mask,
                       const struct agx3_funop_runtime *runtime,
                       uint8_t out[AGX3_FUNOP_MAX_LENGTH], uint8_t *len)
{
   return agx3_funop_encode_runtime(AGX_ISA_ENCODING_AGX3C, op, dest, src,
                                    src_abs, src_neg, saturate, wait_mask,
                                    runtime, out, len);
}

bool
agx3_funop_encode_runtime(enum agx_isa_encoding enc, enum agx3_funop op,
                          uint16_t dest, uint16_t src, bool src_abs,
                          bool src_neg, bool saturate, uint16_t wait_mask,
                          const struct agx3_funop_runtime *runtime,
                          uint8_t out[AGX3_FUNOP_MAX_LENGTH], uint8_t *len)
{
   if (out == NULL || len == NULL ||
       ranges_overlap(out, AGX3_FUNOP_MAX_LENGTH, len, sizeof(*len)))
      return false;

   if (!runtime) {
      memset(out, 0, AGX3_FUNOP_MAX_LENGTH);
      *len = 0;
      return false;
   }

   return agx3_funop_encode_impl(enc, op, dest, src, src_abs, src_neg,
                                 saturate, wait_mask, false, runtime, out,
                                 len);
}

bool
agx3_funop_encode_source_lifetime(
   enum agx_isa_encoding enc, enum agx3_funop op, uint16_t dest, uint16_t src,
   bool src_abs, bool src_neg, bool saturate, uint16_t wait_mask, bool src_live,
   uint8_t out[AGX3_FUNOP_MAX_LENGTH], uint8_t *len)
{
   return agx3_funop_encode_impl(enc, op, dest, src, src_abs, src_neg, saturate,
                                wait_mask, src_live, NULL, out, len);
}
