/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Random small-shader fuzzer for the AGX3 packer (rejects like
 * aurora-silicon/mesa#662 are what it hunts). Each iteration builds a
 * short instruction sequence with agx_builder and runs agx3_pack_binary()
 * on it; a false return is a packer reject. Rejects print their seed and
 * op trace so they can be replayed; the packer itself reports the full
 * refused operand shape on stderr under AGX_DBG_SHADERS, set below.
 *
 * The generator emits shapes inside the grounded select-core domain --
 * 32-bit even register operands under the encoding's compact bound
 * (192 on agx3b, 128 on agx3c), zero iadd/imad shift, tied fcmpsel
 * min/max selects, the four grounded convert pairs -- while a small
 * rate of single-knob mutations probes the envelope edges. A reject
 * therefore means either a probed edge or a real packer bug; both are
 * worth a look. The first run here found agx3c refusing plain f32
 * reg-reg fmul/ffma/roundeven with an operand in [128, 256), a class
 * agx3b packs outright.
 *
 * Usage: agx3_pack_fuzz [-s SEED] [-n COUNT] [-e agx3b|agx3c|all] [-v]
 *
 * Every shader gets its own stream splitmix64(seed ^ shader_index), so a
 * reject replays with `-s SEED` and the same -e. agx3d is excluded:
 * agx3_pack_binary refuses it wholesale by design.
 */

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_test.h"
#include "agx3_pack.h"
#include "agx_debug.h"
#include "asahi/lib/agx_chip.h"
#include "compiler/shader_enums.h"

static uint64_t
next64(uint64_t *s)
{
   uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
   z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
   z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
   return z ^ (z >> 31);
}

/* Edge probing toggle: -x turns every mutation off so that any residual
 * reject is a refusal of a plausibly-valid shape -- a candidate bug. */
static bool g_edge = true;

/* A register inside the grounded domain: even, under the encoding's
 * compact bound. agx3b's tightest band is 192 (iadd/asr); agx3c's
 * select-core f32 forms bound every operand at 128 -- the fuzzer found
 * fmul/ffma/roundeven refusing there, so 128..255 stays edge space for
 * agx3c. One roll in 32 probes an odd or out-of-range number instead. */

static unsigned g_reg_bound = 192;

static agx_index
rnd_reg_sz(uint64_t *s, enum agx_size sz)
{
   uint64_t v = next64(s);
   if (g_edge && (v & 0x1f) == 0)
      return agx_register(next64(s) % 256, sz);
   return agx_register(2 * (v % (g_reg_bound / 2)), sz);
}

static agx_index
rnd_reg32(uint64_t *s)
{
   return rnd_reg_sz(s, AGX_SIZE_32);
}

static enum agx_size
rnd_size_edge(uint64_t *s)
{
   /* Mostly 32 (in-domain); 16/64 probe the width envelope. */
   if (!g_edge)
      return AGX_SIZE_32;
   uint64_t v = next64(s) % 16;
   return v < 13 ? AGX_SIZE_32 : v < 15 ? AGX_SIZE_16 : AGX_SIZE_64;
}

static uint64_t
rnd_imm(uint64_t *s)
{
   uint64_t v = next64(s);
   switch (v % 8) {
   case 0: return 0;
   case 1: return 1;
   case 2: return 0xffffull;
   case 3: return 0xffffffffull;
   case 4: return 0xffffffffffffffffull;
   case 5: return 1ull << (v % 64);
   default: return v % 4096;
   }
}

#define N_OPS 14

static const char *
emit(uint64_t *s, agx_builder *b, unsigned op)
{
   switch (op) {
   case 0:
      agx_mov_imm_to(b, rnd_reg32(s), (uint32_t)rnd_imm(s));
      return "mov_imm";
   case 1:
   case 2:
   case 3: {
      /* fadd / fmul / ffma: the grounded forms are f32 reg reg (reg). */
      enum agx_size sz = rnd_size_edge(s);
      if (op == 1)
         agx_fadd_to(b, rnd_reg_sz(s, sz), rnd_reg_sz(s, sz),
                     rnd_reg_sz(s, sz));
      else if (op == 2)
         agx_fmul_to(b, rnd_reg_sz(s, sz), rnd_reg_sz(s, sz),
                     rnd_reg_sz(s, sz));
      else
         agx_ffma_to(b, rnd_reg_sz(s, sz), rnd_reg_sz(s, sz),
                     rnd_reg_sz(s, sz), rnd_reg_sz(s, sz));
      return op == 1 ? "fadd" : op == 2 ? "fmul" : "ffma";
   }
   case 4:
      /* iadd: shift must be 0; second source may be an imm8 constant. */
      if (next64(s) % 4) {
         agx_iadd_to(b, rnd_reg32(s), rnd_reg32(s), rnd_reg32(s),
                     g_edge && next64(s) % 16 == 0 ? next64(s) % 8 : 0);
      } else {
         agx_iadd_to(b, rnd_reg32(s), rnd_reg32(s),
                     agx_immediate(next64(s) % (g_edge ? 300 : 256)), 0);
      }
      return "iadd";
   case 5:
      agx_imad_to(b, rnd_reg32(s), rnd_reg32(s), rnd_reg32(s), rnd_reg32(s),
                  g_edge && next64(s) % 16 == 0 ? next64(s) % 8 : 0);
      return "imad";
   case 6:
      agx_asr_to(b, rnd_reg32(s), rnd_reg32(s), rnd_reg32(s));
      return "asr";
   case 7: {
      /* Low-nibble truth tables 8/e/6/5/a (and/or/xor/not/mov) have
       * grounded encodings; the rest of the byte is edge space. */
      static const uint8_t tts[] = {0x8, 0xe, 0x6, 0x5, 0xa};
      uint8_t tt = g_edge && next64(s) % 8 == 0
                      ? (uint8_t)next64(s)
                      : tts[next64(s) % ARRAY_SIZE(tts)];
      agx_bitop_to(b, rnd_reg32(s), rnd_reg32(s), rnd_reg32(s), tt);
      return "bitop";
   }
   case 8:
   case 9: {
      /* The backend spells a shift as bfi/bfeil(0, v, shift, mask); the
       * packers take u32 reg reg sll/lsr forms. With three sources the
       * select core cannot ground either -- kept as a known refusal. */
      if (!g_edge) {
         agx_asr_to(b, rnd_reg32(s), rnd_reg32(s), rnd_reg32(s));
         return "asr";
      }
      uint64_t shift = next64(s) % 33, mask = next64(s) % 33;
      if (op == 8)
         agx_bfi_to(b, rnd_reg32(s), agx_immediate(0), rnd_reg32(s),
                    agx_immediate(shift), mask);
      else
         agx_bfeil_to(b, rnd_reg32(s), agx_immediate(0), rnd_reg32(s),
                      agx_immediate(shift), mask);
      return op == 8 ? "bfi" : "bfeil";
   }
   case 10:
   case 11: {
      /* rcp / rsqrt / roundeven: f32 reg unary. */
      unsigned k = next64(s) % 3;
      if (k == 0)
         agx_rcp_to(b, rnd_reg32(s), rnd_reg32(s));
      else if (k == 1)
         agx_rsqrt_to(b, rnd_reg32(s), rnd_reg32(s));
      else
         agx_roundeven_to(b, rnd_reg32(s), rnd_reg32(s));
      return k == 0 ? "rcp" : k == 1 ? "rsqrt" : "roundeven";
   }
   case 12: {
      /* Only the tied select -- fmin/fmax -- is grounded: cond LTN/GTN
       * and each selected operand equal to its comparand. */
      agx_index a = rnd_reg32(s), c = rnd_reg32(s);
      agx_index t0 = g_edge && next64(s) % 8 == 0 ? rnd_reg32(s) : a;
      agx_index t1 = g_edge && next64(s) % 8 == 0 ? rnd_reg32(s) : c;
      static const enum agx_fcond conds[] = {
         AGX_FCOND_LTN, AGX_FCOND_LTN, AGX_FCOND_LTN, AGX_FCOND_LTN,
         AGX_FCOND_GTN, AGX_FCOND_GTN, AGX_FCOND_GTN, AGX_FCOND_GT,
         AGX_FCOND_EQ, AGX_FCOND_LE, AGX_FCOND_GE, AGX_FCOND_LT,
      };
      enum agx_fcond cond = conds[next64(s) % ARRAY_SIZE(conds)];
      if (!g_edge && cond != AGX_FCOND_LTN && cond != AGX_FCOND_GTN)
         cond = AGX_FCOND_LTN;
      agx_fcmpsel_to(b, rnd_reg32(s), a, c, t0, t1, cond);
      return "fcmpsel";
   }
   default: {
      /* The four grounded NIR cast forms dominate; two ungrounded
       * mode/round pairs stay in the mix as edge probes. */
      static const struct { unsigned mode; enum agx_round round; } cv[] = {
         {AGX_CONVERT_F_TO_S32, AGX_ROUND_RTZ},
         {AGX_CONVERT_F_TO_U32, AGX_ROUND_RTZ},
         {AGX_CONVERT_S32_TO_F, AGX_ROUND_RTE},
         {AGX_CONVERT_U32_TO_F, AGX_ROUND_RTE},
         {AGX_CONVERT_F_TO_S16, AGX_ROUND_RTZ},
         {AGX_CONVERT_U16_TO_F, AGX_ROUND_RTE},
      };
      unsigned k = next64(s) % (g_edge ? ARRAY_SIZE(cv) : 4);
      agx_convert_to(b, rnd_reg32(s), agx_immediate(cv[k].mode),
                     rnd_reg32(s), cv[k].round);
      return "convert";
   }
   }
}

static const mesa_shader_stage stages[] = {
   MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE,
};

int
main(int argc, char **argv)
{
   uint64_t seed = 0x662;
   unsigned count = 10000;
   int enc_mask = 0x3; /* bit0 agx3b, bit1 agx3c; agx3d refused by design */
   bool verbose = false;

   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "-s") && i + 1 < argc)
         seed = strtoull(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "-n") && i + 1 < argc)
         count = strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "-e") && i + 1 < argc) {
         const char *e = argv[++i];
         if (!strcmp(e, "agx3b")) enc_mask = 1;
         else if (!strcmp(e, "agx3c")) enc_mask = 2;
         else if (!strcmp(e, "all")) enc_mask = 3;
         else { fprintf(stderr, "unknown encoding %s\n", e); return 2; }
      } else if (!strcmp(argv[i], "-x"))
         g_edge = false;
      else if (!strcmp(argv[i], "-v"))
         verbose = true;
      else {
         fprintf(stderr, "usage: %s [-s SEED] [-n COUNT] "
                 "[-e agx3b|agx3c|all] [-x] [-v]\n", argv[0]);
         return 2;
      }
   }

   static const enum agx_isa_encoding encs[] = {
      AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C,
   };
   static const char *enc_names[] = {"agx3b", "agx3c"};

   /* The packer names refused instructions only under this flag; the full
    * backend sets it from AGX_MESA_DEBUG inside agx_compile_shader, which
    * the direct agx3_pack_binary call in this fuzzer never runs. */
   agx_compiler_debug = AGX_DBG_SHADERS;

   unsigned packed = 0, rejected = 0;

   for (unsigned i = 0; i < count; i++) {
      uint64_t s = seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(i + 1));
      unsigned e = next64(&s) % 2;
      while (!(enc_mask & (1 << e)))
         e = (e + 1) % 2;

      void *mem = ralloc_context(NULL);
      struct agx_shader_key key = {0};
      key.dev.encoding = encs[e];
      key.dev.chip = AGX_CHIP_G17P;

      /* agx3c's grounded select-core f32 forms bound operands at 128;
       * agx3b's iadd/asr band at 192. */
      g_reg_bound = encs[e] == AGX_ISA_ENCODING_AGX3C ? 128 : 192;

      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = stages[next64(&s) % ARRAY_SIZE(stages)];

      unsigned n = 1 + next64(&s) % 8;
      char trace[1024] = {0};
      size_t off = 0;
      for (unsigned j = 0; j < n; j++) {
         const char *name = emit(&s, b, next64(&s) % N_OPS);
         off += snprintf(trace + off, sizeof(trace) - off,
                         "%s%s", j ? "," : "", name);
      }
      agx_stop(b);

      struct util_dynarray bin;
      util_dynarray_init(&bin, mem);
      bool ok = agx3_pack_binary(b->shader, &bin);
      if (ok) {
         packed++;
      } else {
         rejected++;
         printf("REJECT seed=0x%" PRIx64 " shader=%u enc=%s stage=%u ops=%s\n",
                seed, i, enc_names[e], b->shader->stage, trace);
      }
      if (verbose)
         fprintf(stderr, "shader %u enc=%s ops=%s -> %s\n", i,
                 enc_names[e], trace, ok ? "ok" : "REJECT");
      ralloc_free(mem);
   }

   printf("%u shaders: %u packed, %u rejected (seed=0x%" PRIx64 ")\n",
          count, packed, rejected, seed);
   return rejected ? 1 : 0;
}
