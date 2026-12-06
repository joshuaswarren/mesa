/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * The G18G re-encoding cache against full re-encodings. The generators'
 * programs for one shader differ only in their uniform table addresses; for
 * each of many addresses, the cache must give exactly the bytes the
 * transcoder writes, whatever size the agx3d LDIMMs take for them, and it
 * must both hit and re-encode on a size it was not made with.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "asahi/compiler/agx3_compose/agx3_decode.h"
#include "asahi/compiler/agx3_graphics_program.h"
#include "asahi/compiler/agx3_reencode_cache.h"
#include "asahi/isa/disasm.h"
#include "asahi/lib/agx_ioto_state_core.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,    \
                 #x);                                                          \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static uint64_t rng = 0x9e3779b97f4a7c15ull;

static uint64_t
rnd(void)
{
   rng ^= rng << 13;
   rng ^= rng >> 7;
   rng ^= rng << 17;
   return rng;
}

#define CLASSES 6

/* The address of uniform range i in the k-th program of a class: one
 * running through a buffer 64 bytes a program, as a batch's uploads go;
 * then short or zero 32-bit halves and random 40-bit addresses, for which the
 * agx3d LDIMMs take other sizes; then a class picked for each address. */
static uint64_t
address(unsigned class, unsigned k, unsigned i)
{
   if (class == CLASSES - 1)
      class = 1 + rnd() % (CLASSES - 2);

   switch (class) {
   case 0:
      return UINT64_C(0x4000001000) + 0x1000 * i + 64 * k;
   case 1:
      return rnd() & 0xfff0; /* a short low half, a zero high half */
   case 2:
      return (rnd() & 0xff) << 32 | (rnd() & 0xff0); /* both halves short */
   case 3:
      return (rnd() & 0xff) << 32; /* a zero low half */
   default:
      return rnd() & 0xfffffffff0;
   }
}

struct counts {
   unsigned cases, hits, misses, refused;
};

/* One program through the cache and through the transcoder */
static int
check_program(struct agx3_reencode_cache *cache,
              const struct agx3_g17p_graphics_program *program,
              bool api_program, unsigned shader_gprs, struct counts *n)
{
   const struct agx3_transcode_ioto ioto = {
      .api_program = api_program,
      .shader_gprs = shader_gprs,
   };
   struct agx3_g17p_graphics_program full = *program, cached = *program;
   const char *why = NULL;
   unsigned at = 0;
   const bool ok = agx3_reencode_program(&full, &ioto, &why, &at);

   why = NULL;
   enum agx3_reencode_result r =
      agx3_reencode_cached(cache, &cached, &ioto, &why, &at);

   n->cases++;
   CHECK(r != AGX3_REENCODE_UNCACHEABLE);
   if (!ok) {
      CHECK(r == AGX3_REENCODE_REFUSED);
      CHECK(!memcmp(&cached, program, sizeof(cached)));
      n->refused++;
      return 0;
   }
   CHECK(r == AGX3_REENCODE_HIT || r == AGX3_REENCODE_MISS);
   CHECK(cached.length == full.length);
   CHECK(!memcmp(cached.bytes, full.bytes, full.length));
   if (r == AGX3_REENCODE_HIT)
      n->hits++;
   else
      n->misses++;
   return 0;
}

int
main(void)
{
   struct agx3_reencode_cache cache = AGX3_REENCODE_CACHE_INITIALIZER;
   struct counts n[CLASSES] = {0}, all = {0};

   for (unsigned fragment = 0; fragment < 2; ++fragment) {
      for (unsigned range_count = 1; range_count <= 4; ++range_count) {
         struct agx3_ioto_uniform_range ranges[4];
         struct agx3_g17p_graphics_program_desc desc = {
            .program_va = UINT64_C(0x10000100000),
            .shader_va =
               fragment ? UINT64_C(0x100000003c0) : UINT64_C(0x10000000480),
            .shader_binary_size = fragment ? 60 : 128,
            .nr_gprs = 16,
            .compiler_d_valid = true,
            .compiler_d = fragment ? 0 : 32,
            .fragment = fragment,
            .imageblock = AGX_IOTO_G17P_IMAGEBLOCK_8B_1X_32X32,
            .uniform_ranges = ranges,
            .uniform_range_count = range_count,
         };

         for (unsigned i = 0; i < range_count; ++i) {
            ranges[i].start_halfs = 4 * i;
            ranges[i].size_halfs = 4;
         }

         /* 100 programs of each class in turn */
         for (unsigned k = 0; k < 100 * CLASSES; ++k) {
            struct agx3_g17p_graphics_program program;
            struct counts *c = &n[k / 100];

            for (unsigned i = 0; i < range_count; ++i)
               ranges[i].address = address(k / 100, k % 100, i);

            /* A vertex or fragment program, as for a draw */
            CHECK(agx3_g18g_graphics_program_generate(&desc, &program));
            if (check_program(&cache, &program, true, desc.nr_gprs, c))
               return 1;

            /* A batch's background and end-of-tile programs */
            for (unsigned store = 0; fragment && store < 2; ++store) {
               CHECK(agx3_g18g_tile_program_generate(&desc, store, &program));
               if (check_program(&cache, &program, false, desc.nr_gprs, c))
                  return 1;
            }
         }
      }
   }

   for (unsigned c = 0; c < CLASSES; ++c) {
      printf("class %u: %u programs, %u hits, %u re-encoded in full, "
             "%u refused\n",
             c, n[c].cases, n[c].hits, n[c].misses, n[c].refused);
      all.cases += n[c].cases;
      all.hits += n[c].hits;
      all.misses += n[c].misses;
      all.refused += n[c].refused;
   }
   printf("all: %u programs, %u hits, %u re-encoded in full, %u refused\n",
          all.cases, all.hits, all.misses, all.refused);
   /* A running buffer hits; the other classes change sizes, so the cache
    * re-encodes in full far more often than for the first program of each
    * stage and range count (16) */
   CHECK(n[0].hits * 10 >= n[0].cases * 9);
   CHECK(all.hits > 0 && all.misses > 16 * CLASSES);
   agx3_reencode_cache_clear(&cache);

   /* G18G general HAL300 tile programs must keep the witnessed 0x200 SR14
    * helper base after agx3d re-encoding even on multi-cluster G18G devices
    * (2 clusters on J873, or 4 on wider parts), matching
    * agx3_g18g_tile_program_generate() byte for byte. */
   const unsigned g18_clusters[] = {2, 4};
   const struct agx3_transcode_ioto tile_ioto = {
      .api_program = false,
      .shader_gprs = 16,
   };
   for (unsigned store = 0; store < 2; ++store) {
      const struct agx3_g17p_graphics_program_desc ref_desc = {
         .program_va = UINT64_C(0x10000100000),
         .shader_va = UINT64_C(0x100000003c0),
         .shader_binary_size = 60,
         .nr_gprs = 16,
         .compiler_d_valid = true,
         .fragment = true,
         .imageblock = {.sample_size_B = 8, .nr_samples = 1, .tile_size_px = 1024},
      };
      struct agx3_g17p_graphics_program ref_prog;
      const char *why = NULL;
      unsigned at = 0;
      CHECK(agx3_g18g_tile_program_generate(&ref_desc, store, &ref_prog));
      CHECK(agx3_reencode_program(&ref_prog, &tile_ioto, &why, &at));

      for (unsigned ci = 0; ci < ARRAY_SIZE(g18_clusters); ++ci) {
         struct agx3_g17p_graphics_program_desc desc = ref_desc;
         desc.usc_clusters = g18_clusters[ci];
         struct agx3_g17p_graphics_program got_prog;
         why = NULL;
         at = 0;
         CHECK(agx3_g18g_general_tile_program_generate(&desc, store, &got_prog));
         CHECK(agx3_reencode_program(&got_prog, &tile_ioto, &why, &at));
         CHECK(got_prog.length == ref_prog.length);
         CHECK(!memcmp(got_prog.bytes, ref_prog.bytes, ref_prog.length));

         bool helper_base_next = false;
         unsigned sr14_bases = 0;
         for (unsigned off = 0; off < got_prog.length;) {
            const char *disp = NULL;
            const signed len = agx3d_instr_length(
               got_prog.bytes + off, got_prog.length - off, &disp);
            CHECK(len > 0);
            uint64_t f[AGX3_MAX_FIELDS];
            if (helper_base_next) {
               CHECK(agx3_decode(&agx3d_table, got_prog.bytes + off,
                                 (unsigned)len, AGX3_MN_ldimm, f) >= 0);
               CHECK(f[2] == 0 && f[14] == 0x200);
               sr14_bases++;
               helper_base_next = false;
            } else if (agx3_decode(&agx3d_table, got_prog.bytes + off,
                                   (unsigned)len, AGX3_MN_rld, f) >= 0 &&
                       f[21] == 14) {
               helper_base_next = true;
            }
            off += (unsigned)len;
         }
         CHECK(sr14_bases == 1);
      }
   }

   /* Transcode failures and buffer-overflow refusals must handle NULL why/at
    * outputs, overwrite stale *why on overflow, reject oversized lengths, and
    * fail closed on NULL arguments without corrupting caller state. */
   {
      struct agx3_g17p_graphics_program bad;
      memset(&bad, 0x5a, sizeof(bad));
      bad.bytes[0] = 0xff;
      bad.bytes[1] = 0xff;
      bad.length = 2;
      const struct agx3_g17p_graphics_program bad_before = bad;
      CHECK(!agx3_reencode_program(&bad, &tile_ioto, NULL, NULL));
      CHECK(!memcmp(&bad, &bad_before, sizeof(bad)));
      CHECK(agx3_reencode_cached(&cache, &bad, &tile_ioto, NULL, NULL) ==
            AGX3_REENCODE_UNCACHEABLE);
      CHECK(!memcmp(&bad, &bad_before, sizeof(bad)));
      CHECK(!agx3_reencode_template_create(NULL, &bad, &tile_ioto, NULL, 0,
                                           NULL, NULL));

      /* Find an agx3c instruction from a generated graphics program whose
       * agx3d encoding is strictly longer, then tile it to fill program.bytes
       * so transcoding succeeds while the output overflows program.bytes. */
      struct agx3_ioto_uniform_range ur = {
         .start_halfs = 0,
         .size_halfs = 4,
         .address = UINT64_C(0x4000001000),
      };
      struct agx3_g17p_graphics_program_desc gdesc = {
         .program_va = UINT64_C(0x10000100000),
         .shader_va = UINT64_C(0x10000000480),
         .shader_binary_size = 128,
         .nr_gprs = 16,
         .compiler_d_valid = true,
         .compiler_d = 32,
         .imageblock = AGX_IOTO_G17P_IMAGEBLOCK_8B_1X_32X32,
         .uniform_ranges = &ur,
         .uniform_range_count = 1,
      };
      const struct agx3_transcode_ioto api_ioto = {
         .api_program = true,
         .shader_gprs = 16,
      };
      struct agx3_g17p_graphics_program sample;
      CHECK(agx3_g18g_graphics_program_generate(&gdesc, &sample));
      uint8_t exp_instr[32];
      unsigned exp_len = 0;
      for (unsigned off = 0; off < sample.length;) {
         const signed n = agx3c_instr_length(sample.bytes + off,
                                             sample.length - off, NULL);
         CHECK(n > 0 && (unsigned)n <= sample.length - off);
         struct agx3_g17p_graphics_program one = {.length = (unsigned)n};
         memcpy(one.bytes, sample.bytes + off, (unsigned)n);
         if (agx3_reencode_program(&one, &api_ioto, NULL, NULL) &&
             one.length > (unsigned)n) {
            memcpy(exp_instr, sample.bytes + off, (unsigned)n);
            exp_len = (unsigned)n;
            break;
         }
         off += (unsigned)n;
      }
      CHECK(exp_len > 0);

      struct agx3_g17p_graphics_program expanding;
      memset(&expanding, 0, sizeof(expanding));
      const unsigned copies = AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE / exp_len;
      for (unsigned i = 0; i < copies; ++i)
         memcpy(expanding.bytes + exp_len * i, exp_instr, exp_len);
      expanding.length = exp_len * copies;
      const struct agx3_g17p_graphics_program expanding_before = expanding;

      const char *why = "stale error";
      unsigned at = 0xdeadbeefu;
      CHECK(!agx3_reencode_program(&expanding, &api_ioto, &why, &at));
      CHECK(why && !strcmp(why, "longer than the program buffer"));
      CHECK(!memcmp(&expanding, &expanding_before, sizeof(expanding)));
      CHECK(!agx3_reencode_program(&expanding, &api_ioto, NULL, NULL));
      CHECK(!memcmp(&expanding, &expanding_before, sizeof(expanding)));

      struct agx3_g17p_graphics_program oversized;
      memset(&oversized, 0, sizeof(oversized));
      oversized.length = sizeof(oversized.bytes) + 16u;
      why = "stale error";
      at = 0xdeadbeefu;
      CHECK(!agx3_reencode_program(&oversized, &tile_ioto, &why, &at));
      CHECK(why && !strcmp(why, "longer than the program buffer"));
      CHECK(at == 0);
      CHECK(!agx3_reencode_program(&oversized, &tile_ioto, NULL, NULL));

      why = "stale error";
      at = 0xdeadbeefu;
      CHECK(!agx3_reencode_program(NULL, &tile_ioto, &why, &at));
      CHECK(why && strcmp(why, "stale error") != 0);
      CHECK(!agx3_reencode_program(&bad, NULL, &why, &at));
      CHECK(agx3_reencode_cached(NULL, &bad, &tile_ioto, NULL, NULL) ==
            AGX3_REENCODE_UNCACHEABLE);
      CHECK(agx3_reencode_cached(&cache, NULL, &tile_ioto, NULL, NULL) ==
            AGX3_REENCODE_UNCACHEABLE);
      CHECK(agx3_reencode_cached(&cache, &bad, NULL, NULL, NULL) ==
            AGX3_REENCODE_UNCACHEABLE);
      agx3_reencode_cache_clear(NULL);
      CHECK(!agx3_reencode_template_create(NULL, NULL, &tile_ioto, NULL, 0,
                                           NULL, NULL));
      CHECK(!agx3_reencode_template_create(NULL, &bad, NULL, NULL, 0,
                                           NULL, NULL));
      CHECK(!agx3_reencode_template_create(NULL, &bad, &tile_ioto, NULL, 1,
                                           NULL, NULL));
      CHECK(agx3_reencode_template_fast_ldimms(NULL) == 0);
      CHECK(!agx3_reencode_template_emit(NULL, NULL, &bad));
   }
   return 0;
}
