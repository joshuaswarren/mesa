/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The in-tree AGX3 encoder must reproduce real Apple shader instructions. This
 * replays a pinned slice of the G16G/G17S corpus -- each instruction decoded to
 * its field vector by the Python composer -- and requires the C encoder to
 * produce identical bytes for every one. The G18G set does the same for the
 * agx3d table, over the committed test/native/g18g witness texts.
 */

#include "agx3_compose/agx3_compose.h"
#include "agx3_compose/agx3_decode.h"
#include "agx3_compose_corpus_vectors.c"
#include "agx3d_compose_corpus_vectors.c"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double
now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec * 1e9 + ts.tv_nsec;
}

/* Marks the fields that a predicate tests or a LUT maps in a node or in any
 * node under it. */
static void
mark_whole(const agx3_table *t, const agx3_node *node,
           bool whole[AGX3_MAX_FIELDS])
{
   for (unsigned j = 0; j < node->pred_n; j++)
      whole[agx3_pred_at(t, node->pred_off + j).field] = true;
   for (unsigned j = 0; j < node->cmd_n; j++) {
      const agx3_cmd *cmd = &t->cmds[node->cmd_off + j];
      if (cmd->lut_n)
         whole[cmd->field] = true;
   }
   for (unsigned j = 0; j < node->grp_n; j++) {
      const agx3_group *g = &t->groups[node->grp_off + j];
      for (unsigned a = 0; a < g->alt_n; a++)
         mark_whole(t, &t->nodes[g->alt_off + a], whole);
   }
}

/*
 * The encoder must refuse a value with bits that nothing accounts for. For a
 * field that no predicate tests and no LUT maps in any node the form can
 * reach, only direct deposits can account for bits, and the field does not
 * decide which of those nodes apply. So with every bit set that no direct
 * deposit of the table takes, the form does not encode, whatever else the
 * vector holds. Returns how many of those vectors the form encoded.
 */
static unsigned
uncovered_accepted(const agx3_table *t, uint32_t form,
                   uint64_t fields[AGX3_MAX_FIELDS], unsigned long *tried)
{
   /* Per table: the bits of each field that its direct deposits take. */
   static struct cover {
      bool done;
      uint64_t slices[AGX3_MAX_FIELDS];
   } covers[3];
   struct cover *cover =
      &covers[t == &agx3b_table ? 0 : t == &agx3c_table ? 1 : 2];
   if (!cover->done) {
      /* The roots of the forms are the last nodes. */
      uint32_t num_nodes = 0;
      for (uint32_t f = 0; f < t->num_forms; f++)
         num_nodes = t->forms[f].node >= num_nodes ? t->forms[f].node + 1
                                                   : num_nodes;
      for (uint32_t n = 0; n < num_nodes; n++) {
         const agx3_node *node = &t->nodes[n];
         for (unsigned j = 0; j < node->cmd_n; j++) {
            const agx3_cmd *cmd = &t->cmds[node->cmd_off + j];
            if (!cmd->lut_n)
               cover->slices[cmd->field] |= ((1ull << cmd->width) - 1)
                                            << cmd->src_shift;
         }
      }
      cover->done = true;
   }

   bool whole[AGX3_MAX_FIELDS] = {false};
   mark_whole(t, &t->nodes[t->forms[form].node], whole);

   unsigned accepted = 0;
   uint8_t out[AGX3_MAX_WORDS * 2];
   for (unsigned f = 0; f < AGX3_MAX_FIELDS; f++) {
      if (whole[f] || !~cover->slices[f])
         continue;
      const uint64_t was = fields[f];
      fields[f] |= ~cover->slices[f];
      accepted += agx3_compose(t, form, fields, out);
      fields[f] = was;
      (*tried)++;
   }
   return accepted;
}

/* `agx3_compose_corpus_test N` replays both corpora N times and prints what
 * one instruction costs in the fastest replay: fill the field vector, find
 * the form, encode. */
static int
bench(unsigned passes)
{
   uint8_t out[AGX3_MAX_WORDS * 2];
   unsigned sink = 0;
   double best = DBL_MAX, best_g18g = DBL_MAX;

   /* The vectors spell their mnemonics; an encoder has them as constants. */
   static enum agx3_mnemonic mnemonics[4096], mnemonics_g18g[4096];
   if (agx3_compose_corpus_case_count > 4096 ||
       agx3d_compose_corpus_case_count > 4096)
      return 1;
   for (size_t i = 0; i < agx3_compose_corpus_case_count; ++i)
      mnemonics[i] =
         agx3_mnemonic_from_name(agx3_compose_corpus_cases[i].mnemonic);
   for (size_t i = 0; i < agx3d_compose_corpus_case_count; ++i)
      mnemonics_g18g[i] =
         agx3_mnemonic_from_name(agx3d_compose_corpus_cases[i].mnemonic);

   for (unsigned pass = 0; pass < passes; ++pass) {
      double start = now_ns();
      for (size_t i = 0; i < agx3_compose_corpus_case_count; ++i) {
         const struct agx3_compose_corpus_case *c = &agx3_compose_corpus_cases[i];
         const agx3_table *t = c->enc == 0 ? &agx3b_table : &agx3c_table;
         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         for (uint16_t k = 0; k < c->nfields; ++k)
            fields[c->field_ids[k]] = c->field_vals[k];
         int32_t form = agx3_form_index(t, mnemonics[i], c->ep);
         sink += agx3_compose(t, (uint32_t)form, fields, out) + out[0];
      }
      double took = now_ns() - start;
      if (took < best)
         best = took;

      start = now_ns();
      for (size_t i = 0; i < agx3d_compose_corpus_case_count; ++i) {
         const struct agx3d_compose_corpus_case *c = &agx3d_compose_corpus_cases[i];
         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         for (uint8_t k = 0; k < c->nfields; ++k)
            fields[c->field_ids[k]] = c->field_vals[k];
         int32_t form = agx3_form_index(&agx3d_table, mnemonics_g18g[i], c->ep);
         sink += agx3_compose(&agx3d_table, (uint32_t)form, fields, out) + out[0];
      }
      took = now_ns() - start;
      if (took < best_g18g)
         best_g18g = took;
   }
   printf("agx3b/agx3c: %.1f ns per instruction\n",
          best / agx3_compose_corpus_case_count);
   printf("agx3d: %.1f ns per instruction\n",
          best_g18g / agx3d_compose_corpus_case_count);
   return sink == 0;
}

static unsigned
test_hardening(void)
{
   unsigned fail = 0;
   uint64_t fields[AGX3_MAX_FIELDS] = {0};
   uint64_t nonzero[3] = {0};
   uint8_t out[2 * AGX3_MAX_WORDS];
   memset(out, 0x5a, sizeof(out));

   const int32_t nop_form = agx3_form_index(&agx3b_table, AGX3_MN_nop, 0);
   if (nop_form < 0)
      return 1;

   /* NULL pointer guards across all public compose/decode entry points. */
   if (agx3_pred_holds(&agx3b_table, NULL, 0) ||
       agx3_form_preds_match(NULL, 0, fields) ||
       agx3_form_preds_match(&agx3b_table, 0, NULL) ||
       agx3_compose(NULL, (uint32_t)nop_form, fields, out) ||
       agx3_compose(&agx3b_table, (uint32_t)nop_form, NULL, out) ||
       agx3_compose(&agx3b_table, (uint32_t)nop_form, fields, NULL) ||
       agx3_compose_known(NULL, (uint32_t)nop_form, fields, nonzero, out) ||
       agx3_compose_known(&agx3b_table, (uint32_t)nop_form, NULL, nonzero,
                          out) ||
       agx3_compose_known(&agx3b_table, (uint32_t)nop_form, fields, NULL,
                          out) ||
       agx3_compose_known(&agx3b_table, (uint32_t)nop_form, fields, nonzero,
                          NULL) ||
       agx3_mnemonic_from_name(NULL) != AGX3_MN_NONE ||
       agx3_form_index(NULL, AGX3_MN_nop, 0) != -1 ||
       agx3_compose_apple_order(NULL, AGX3_MN_nop, fields, out) != -1 ||
       agx3_compose_apple_order(&agx3b_table, AGX3_MN_nop, NULL, out) != -1 ||
       agx3_compose_apple_order(&agx3b_table, AGX3_MN_nop, fields, NULL) != -1 ||
       agx3_compose_apple_order_known(NULL, AGX3_MN_nop, fields, nonzero,
                                      out) != -1 ||
       agx3_compose_apple_order_known(&agx3b_table, AGX3_MN_nop, NULL, nonzero,
                                      out) != -1 ||
       agx3_compose_apple_order_known(&agx3b_table, AGX3_MN_nop, fields, NULL,
                                      out) != -1 ||
       agx3_compose_apple_order_known(&agx3b_table, AGX3_MN_nop, fields, nonzero,
                                      NULL) != -1 ||
       agx3_decode(NULL, out, 2, AGX3_MN_nop, fields) != -1 ||
       agx3_decode(&agx3b_table, NULL, 2, AGX3_MN_nop, fields) != -1 ||
       agx3_decode(&agx3b_table, out, 2, AGX3_MN_nop, NULL) != -1) {
      fprintf(stderr, "FAIL NULL pointer guard\n");
      fail++;
   }

   /* High nonzero[2] bits (>= AGX3_MAX_FIELDS) must fail closed without
    * modifying out. */
   {
      uint8_t canary[2 * AGX3_MAX_WORDS];
      memset(canary, 0xa5, sizeof(canary));
      uint64_t bad_nz[3] = {0, 0, UINT64_C(1) << 32};
      if (agx3_compose_known(&agx3b_table, (uint32_t)nop_form, fields, bad_nz,
                             canary)) {
         fprintf(stderr, "FAIL high nonzero[2] bit accepted\n");
         fail++;
      }
      for (unsigned i = 0; i < sizeof(canary); ++i) {
         if (canary[i] != 0xa5) {
            fprintf(stderr, "FAIL high nonzero[2] mutated out\n");
            fail++;
            break;
         }
      }
   }

   /* agx3_pred_holds(): reject shift >= 64, width == 0, width > 64, and NULL
    * setpool; accept boundary shift == 63, width == 1; terminate cleanly when
    * setpool length p->b > UINT16_MAX. */
   {
      agx3_pred p;
      memset(&p, 0, sizeof(p));
      p.kind = 3;
      p.shift = 64;
      p.width = 4;
      p.a = 0;
      if (agx3_pred_holds(&agx3b_table, &p, 0x1234)) {
         fprintf(stderr, "FAIL pred_holds accepted shift=64\n");
         fail++;
      }
      p.shift = 0;
      p.width = 0;
      if (agx3_pred_holds(&agx3b_table, &p, 0)) {
         fprintf(stderr, "FAIL pred_holds accepted width=0\n");
         fail++;
      }
      p.width = 65;
      if (agx3_pred_holds(&agx3b_table, &p, 0)) {
         fprintf(stderr, "FAIL pred_holds accepted width=65\n");
         fail++;
      }
      /* Positive boundary control: shift=63, width=1 tests MSB. */
      p.shift = 63;
      p.width = 1;
      p.a = 1;
      if (!agx3_pred_holds(&agx3b_table, &p, UINT64_C(1) << 63) ||
          agx3_pred_holds(&agx3b_table, &p, (UINT64_C(1) << 63) - 1)) {
         fprintf(stderr, "FAIL pred_holds boundary shift=63\n");
         fail++;
      }

      /* Set predicate: NULL table / NULL setpool fail closed; b > UINT16_MAX
       * must not wrap a 16-bit loop counter. */
      memset(&p, 0, sizeof(p));
      p.kind = 1;
      p.a = 0;
      p.b = 4;
      agx3_table empty_t = {0};
      if (agx3_pred_holds(NULL, &p, 0) || agx3_pred_holds(&empty_t, &p, 0)) {
         fprintf(stderr, "FAIL pred_holds NULL setpool\n");
         fail++;
      }
      uint8_t *pool = calloc(65537, 1);
      if (!pool)
         return fail + 1;
      pool[65536] = 7;
      empty_t.setpool = pool;
      p.b = 65536;
      if (agx3_pred_holds(&empty_t, &p, 7)) {
         fprintf(stderr, "FAIL pred_holds b=65536 false positive\n");
         fail++;
      }
      p.b = 65537;
      if (!agx3_pred_holds(&empty_t, &p, 7)) {
         fprintf(stderr, "FAIL pred_holds b=65537 missed match at 65536\n");
         fail++;
      }
      free(pool);
   }

   /* Malformed custom table commands/predicates must fail closed without UB
    * in both compose and decode. */
   {
      static const agx3_cmd bad_cmds[] = {
         { .field = 0, .word = 0, .dst_shift = 32, .width = 1, .src_shift = 0 },
         { .field = 0, .word = 0, .dst_shift = 0, .width = 1, .src_shift = 64 },
         { .field = 0, .word = 0, .dst_shift = 15, .width = 2, .src_shift = 0 },
         { .field = 0, .word = 0, .dst_shift = 0, .width = 0, .src_shift = 0 },
         { .field = 0, .word = 1, .dst_shift = 0, .width = 1, .src_shift = 0 },
         { .field = AGX3_MAX_FIELDS, .word = 0, .dst_shift = 0, .width = 1, .src_shift = 0 },
      };
      static const uint64_t uses[6] = { 1, 0, 0, 0, 0, 0 };
      static const uint64_t slices[1] = { 1 };
      static const agx3_form fm = {
         .node = 0, .mnemonic = AGX3_MN_nop, .ep = 0, .size = 2,
      };
      for (unsigned i = 0; i < sizeof(bad_cmds) / sizeof(bad_cmds[0]); ++i) {
         const agx3_node node = { .cmd_off = 0, .cmd_n = 1 };
         const agx3_table custom = {
            .forms = &fm, .num_forms = 1, .nodes = &node,
            .cmds = &bad_cmds[i], .uses = uses, .slices = slices,
         };
         uint8_t raw[2] = { 0x00, 0x00 };
         uint64_t dec_fields[AGX3_MAX_FIELDS] = {0};
         if (agx3_compose(&custom, 0, fields, out) ||
             agx3_decode(&custom, raw, sizeof(raw), AGX3_MN_nop,
                         dec_fields) != -1) {
            fprintf(stderr, "FAIL malformed cmd %u accepted\n", i);
            fail++;
         }
      }

      /* Malformed bitfield predicate shift=64 in decode. */
      static const agx3_pred bad_pred = {
         .kind = 3, .field = 0, .shift = 64, .width = 1, .a = 0,
      };
      static const agx3_predref pref = { .field = AGX3_MAX_FIELDS, .value = 0 };
      static const agx3_node pnode = { .pred_off = 0, .pred_n = 1 };
      const agx3_table ptable = {
         .forms = &fm, .num_forms = 1, .nodes = &pnode,
         .predrefs = &pref, .preds = &bad_pred, .uses = uses,
      };
      uint8_t raw[2] = { 0x00, 0x00 };
      uint64_t dec_fields[AGX3_MAX_FIELDS] = {0};
      if (agx3_compose(&ptable, 0, fields, out) ||
          agx3_decode(&ptable, raw, sizeof(raw), AGX3_MN_nop,
                      dec_fields) != -1) {
         fprintf(stderr, "FAIL malformed pred shift=64 accepted\n");
         fail++;
      }
   }

   /* Transactional decode failure: caller's fields[] must remain untouched
    * when solve() rejects a candidate and agx3_decode() returns -1. */
   {
      static const agx3_predref prefs[2] = {
         { .field = 0, .value = 1 },
         { .field = 0, .value = 2 },
      };
      static const agx3_node node = { .pred_off = 0, .pred_n = 2 };
      static const agx3_form fm = {
         .node = 0, .mnemonic = AGX3_MN_nop, .ep = 0, .size = 2,
      };
      static const uint64_t uses[6] = { 1, 0, 0, 1, 0, 0 };
      const agx3_table custom = {
         .forms = &fm, .num_forms = 1, .nodes = &node,
         .predrefs = prefs, .uses = uses,
      };
      uint64_t canary[AGX3_MAX_FIELDS];
      for (unsigned i = 0; i < AGX3_MAX_FIELDS; ++i)
         canary[i] = UINT64_C(0xdeadbeef00000000) | i;
      uint8_t raw[2] = { 0x00, 0x00 };
      if (agx3_decode(&custom, raw, 2, AGX3_MN_nop, canary) != -1 ||
          agx3_decode(&agx3b_table, raw, 3, AGX3_MN_NONE, canary) != -1 ||
          agx3_decode(&agx3b_table, raw, 2, AGX3_MN_COUNT, canary) != -1) {
         fprintf(stderr, "FAIL invalid decode unexpectedly succeeded\n");
         fail++;
      }
      for (unsigned i = 0; i < AGX3_MAX_FIELDS; ++i) {
         if (canary[i] != (UINT64_C(0xdeadbeef00000000) | i)) {
            fprintf(stderr, "FAIL failed decode clobbered fields[%u]\n", i);
            fail++;
            break;
         }
      }
   }

   /* Aliasing safety in decode and compose (exact overlap, partial offset
    * overlap, and adjacent non-overlapping positive control) using real corpus
    * instructions. */
   if (agx3_compose_corpus_case_count > 0) {
      const struct agx3_compose_corpus_case *c = &agx3_compose_corpus_cases[0];
      const agx3_table *t = c->enc == 0 ? &agx3b_table : &agx3c_table;
      const enum agx3_mnemonic mn = agx3_mnemonic_from_name(c->mnemonic);
      uint64_t ref_fields[AGX3_MAX_FIELDS] = {0};
      const int32_t ref_form =
         agx3_decode(t, c->bytes, c->nbytes, mn, ref_fields);
      if (ref_form < 0) {
         fprintf(stderr, "FAIL reference corpus decode\n");
         fail++;
      } else {
         /* Exact overlap: data and fields share address 0. */
         union {
            uint8_t bytes[2 * AGX3_MAX_WORDS];
            uint64_t fields[AGX3_MAX_FIELDS];
         } exact;
         memset(&exact, 0xaa, sizeof(exact));
         memcpy(exact.bytes, c->bytes, c->nbytes);
         if (agx3_decode(t, exact.bytes, c->nbytes, mn, exact.fields) !=
                ref_form ||
             memcmp(exact.fields, ref_fields, sizeof(ref_fields)) != 0) {
            fprintf(stderr, "FAIL aliased exact-overlap decode\n");
            fail++;
         }

         /* Partial overlap: data placed inside fields buffer at +8 bytes. */
         uint64_t partial_buf[AGX3_MAX_FIELDS + 4];
         memset(partial_buf, 0x55, sizeof(partial_buf));
         uint8_t *partial_data = (uint8_t *)&partial_buf[1];
         memcpy(partial_data, c->bytes, c->nbytes);
         if (agx3_decode(t, partial_data, c->nbytes, mn, partial_buf) !=
                ref_form ||
             memcmp(partial_buf, ref_fields, sizeof(ref_fields)) != 0) {
            fprintf(stderr, "FAIL aliased partial-overlap decode\n");
            fail++;
         }

         /* Positive control: adjacent non-overlapping data and fields. */
         struct {
            uint8_t data[2 * AGX3_MAX_WORDS];
            uint64_t fields[AGX3_MAX_FIELDS];
         } adj;
         memset(&adj, 0xcc, sizeof(adj));
         memcpy(adj.data, c->bytes, c->nbytes);
         if (agx3_decode(t, adj.data, c->nbytes, mn, adj.fields) != ref_form ||
             memcmp(adj.fields, ref_fields, sizeof(ref_fields)) != 0) {
            fprintf(stderr, "FAIL adjacent non-overlapping decode\n");
            fail++;
         }

         /* Exact overlap in compose: out aliases fields. */
         memcpy(exact.fields, ref_fields, sizeof(ref_fields));
         if (!agx3_compose(t, (uint32_t)ref_form, exact.fields, exact.bytes) ||
             memcmp(exact.bytes, c->bytes, c->nbytes) != 0) {
            fprintf(stderr, "FAIL aliased compose\n");
            fail++;
         }
      }
   }

   return fail;
}

int
main(int argc, char **argv)
{
   if (argc > 1)
      return bench((unsigned)atoi(argv[1]));

   unsigned pass = 0, fail = test_hardening();

   const agx3_table *tables[] = {&agx3b_table, &agx3c_table, &agx3d_table};
   for (unsigned table = 0; table < 3; ++table) {
      const agx3_table *t = tables[table];
      const char letter = "bcd"[table];

      for (uint32_t i = 0; i < t->num_forms; ++i) {
         const agx3_form *f = &t->forms[i];
         const char *name = agx3_mnemonic_name(f->mnemonic);
         if (agx3_mnemonic_from_name(name) != f->mnemonic ||
             agx3_form_index(t, f->mnemonic, f->ep) != (int32_t)i) {
            fprintf(stderr, "FAIL form lookup %s.ep%u (agx3%c)\n", name,
                    f->ep, letter);
            fail++;
         }

         if (f->size % 2 || f->size / 2 > AGX3_MAX_WORDS) {
            fprintf(stderr, "FAIL form size %s.ep%u = %u (agx3%c)\n",
                    name, f->ep, f->size, letter);
            fail++;
         }

         /* apple_order has each mnemonic's forms in the mnemonic's own
          * range of the table, by ascending size, then ep. */
         const agx3_form *o = &t->forms[t->apple_order[i]];
         const agx3_form *po = i > 0 ? &t->forms[t->apple_order[i - 1]] : NULL;
         if (t->apple_order[i] >= t->num_forms || o->mnemonic != f->mnemonic ||
             (po && po->mnemonic == o->mnemonic &&
              (po->size > o->size ||
               (po->size == o->size && po->ep >= o->ep)))) {
            fprintf(stderr, "FAIL form order at %s.ep%u (agx3%c)\n", name,
                    f->ep, letter);
            fail++;
         }

         if (i > 0) {
            const agx3_form *prev = &t->forms[i - 1];
            if (prev->mnemonic > f->mnemonic ||
                (prev->mnemonic == f->mnemonic && prev->ep >= f->ep)) {
               fprintf(stderr, "FAIL unsorted forms %s.ep%u, %s.ep%u "
                               "(agx3%c)\n",
                       agx3_mnemonic_name(prev->mnemonic), prev->ep, name,
                       f->ep, letter);
               fail++;
            }
         }
      }

      if (agx3_mnemonic_from_name("") != AGX3_MN_NONE ||
          agx3_mnemonic_from_name("~unknown") != AGX3_MN_NONE ||
          strcmp(agx3_mnemonic_name(AGX3_MN_NONE), "?") ||
          strcmp(agx3_mnemonic_name(AGX3_MN_COUNT), "?") ||
          agx3_form_index(t, AGX3_MN_NONE, 0) != -1 ||
          agx3_form_index(t, AGX3_MN_COUNT, UINT8_MAX) != -1) {
         fprintf(stderr, "FAIL unknown form lookup (agx3%c)\n", letter);
         fail++;
      }
   }

   unsigned long refused = 0;
   for (size_t i = 0; i < agx3_compose_corpus_case_count; ++i) {
      const struct agx3_compose_corpus_case *c = &agx3_compose_corpus_cases[i];
      const agx3_table *t = c->enc == 0 ? &agx3b_table : &agx3c_table;

      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      for (uint16_t k = 0; k < c->nfields; ++k)
         fields[c->field_ids[k]] = c->field_vals[k];

      int32_t form =
         agx3_form_index(t, agx3_mnemonic_from_name(c->mnemonic), c->ep);
      uint8_t out[AGX3_MAX_WORDS * 2];

      if (form < 0 || !agx3_compose(t, (uint32_t)form, fields, out) ||
          memcmp(out, c->bytes, c->nbytes) != 0) {
         if (fail < 8)
            fprintf(stderr, "FAIL case %zu: %s.ep%d (agx3%c)\n", i, c->mnemonic,
                    c->ep, c->enc == 0 ? 'b' : 'c');
         fail++;
      } else if (uncovered_accepted(t, (uint32_t)form, fields, &refused)) {
         if (fail < 8)
            fprintf(stderr, "FAIL case %zu: %s.ep%d (agx3%c) encodes with "
                            "bits nothing accounts for\n",
                    i, c->mnemonic, c->ep, c->enc == 0 ? 'b' : 'c');
         fail++;
      } else {
         pass++;
      }
   }

   unsigned g18g_pass = 0;
   for (size_t i = 0; i < agx3d_compose_corpus_case_count; ++i) {
      const struct agx3d_compose_corpus_case *c = &agx3d_compose_corpus_cases[i];
      const agx3_table *t = &agx3d_table;

      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      for (uint8_t k = 0; k < c->nfields; ++k)
         fields[c->field_ids[k]] = c->field_vals[k];

      int32_t form =
         agx3_form_index(t, agx3_mnemonic_from_name(c->mnemonic), c->ep);
      uint8_t out[AGX3_MAX_WORDS * 2];

      if (form < 0 || t->forms[form].size != c->nbytes ||
          !agx3_compose(t, (uint32_t)form, fields, out) ||
          memcmp(out, c->bytes, c->nbytes) != 0) {
         if (fail < 8)
            fprintf(stderr, "FAIL G18G case %zu: %s.ep%u (%s+0x%x)\n", i,
                    c->mnemonic, c->ep, c->text, c->offset);
         fail++;
      } else if (uncovered_accepted(t, (uint32_t)form, fields, &refused)) {
         if (fail < 8)
            fprintf(stderr, "FAIL G18G case %zu: %s.ep%u encodes with bits "
                            "nothing accounts for\n",
                    i, c->mnemonic, c->ep);
         fail++;
      } else {
         g18g_pass++;
      }
   }

   if (fail) {
      fprintf(stderr, "agx3_compose corpus: %u of %zu failed\n", fail,
              agx3_compose_corpus_case_count +
                 agx3d_compose_corpus_case_count);
      return 1;
   }
   printf("agx3_compose corpus: all %u instructions reproduced\n", pass);
   printf("agx3_compose G18G corpus: all %u instructions reproduced\n",
          g18g_pass);
   printf("agx3_compose: all %lu vectors with uncovered bits refused\n",
          refused);
   return 0;
}
