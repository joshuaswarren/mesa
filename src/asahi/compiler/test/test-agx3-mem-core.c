/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The AGX3 memory encoders must reproduce real Apple lddev/stdev instructions.
 * Each vector is a device load/store decoded from the G16G/G17S corpus; the
 * encoder rebuilds its bytes from the normalized descriptor.
 */

#include "agx3_mem_core.h"
#include "agx3_mem_core_vectors.c"

#include <stdio.h>
#include <string.h>

int
main(void)
{
   unsigned pass = 0, fail = 0;

   /* Native M5 m5_copy_indexed_buffers: the first store keeps its value
    * and base live for the next store, discards its index, and waits slot8. */
   {
      const uint8_t expected[] = {
         0x0f,0x08,0x03,0x0e,0xe1,0x0e,0x00,0x80,0x00,0x20,
      };
      const struct agx3_mem_desc d = {
         .data = 0, .width = AGX3_MEM_W32, .mask = 15,
         .base = 8, .idx_kind = AGX3_MEM_IDX_REG,
         .idx_reg = 14, .idx_kill = true, .shift = 4, .wait_mask = 128,
      };
      uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
      if (!agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &d, out, &len) ||
          len != sizeof(expected) || memcmp(out, expected, sizeof(expected))) {
         fprintf(stderr, "FAIL M5 register-base store extended wait\n");
         fail++;
      } else {
         pass++;
      }
   }

   /* AGX3c table composition of a descriptor load at uniform12+244,
    * preserving four words and both producer waits1+4. The compact ep0
    * cannot represent that dependency set; native form order selects ep1. */
   {
      const uint8_t expected[] = {0x4f,0x0c,0x03,0x00,0x78,0xac,0x80,0xbe,0x00,0x20};
      const struct agx3_mem_desc d = {
         .data = 8, .width = AGX3_MEM_W32, .mask = 15,
         .base_is_uniform = true, .base = 12,
         .idx_kind = AGX3_MEM_IDX_IMM, .byte_off = 244,
         .slot = 4, .wait_mask = 9,
      };
      uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
      if (agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &d, 0, out, &len) ||
          !agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &d, out, &len) ||
          len != sizeof(expected) || memcmp(out, expected, sizeof(expected))) {
         fprintf(stderr, "FAIL M5 descriptor load extended waits\n");
         fail++;
      } else {
         pass++;
      }
   }

   for (size_t i = 0; i < mem_vec_count; ++i) {
      const struct mem_vec *v = &mem_vecs[i];
      const enum agx_isa_encoding e =
         v->enc == 0 ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX3C;

      struct agx3_mem_desc d = {
         .data = (uint16_t)v->data,
         .width = (enum agx3_mem_width)v->width,
         .mask = (uint8_t)v->mask,
         .shift = (uint8_t)v->shift,
         .base_is_uniform = v->base_uni != 0,
         .base = (uint16_t)v->base,
         .base_kill = v->base_kill != 0,
         .idx_kind = v->idx_reg ? AGX3_MEM_IDX_REG : AGX3_MEM_IDX_IMM,
         .idx_scaled = v->scaled != 0,
         .byte_off = v->byte_off,
         .elem_idx = v->elem_idx,
         .idx_reg = (uint16_t)v->idx_reg_v,
         .idx_signed = v->idx_signed != 0,
         .idx_kill = v->idx_kill != 0,
         .slot = (uint8_t)v->slot,
         .wait_mask = (uint16_t)v->wait,
      };

      uint8_t out[AGX3_MEM_MAX_LENGTH];
      uint8_t len = 0;
      bool ok = v->is_load ? agx3_mem_encode_load(e, &d, out, &len)
                           : agx3_mem_encode_store(e, &d, out, &len);

      if (!ok || len != v->nbytes || memcmp(out, v->bytes, v->nbytes) != 0) {
         if (fail < 10)
            fprintf(stderr, "FAIL %s i=%zu enc=%d\n",
                    v->is_load ? "lddev" : "stdev", i, v->enc);
         fail++;
      } else {
         pass++;
      }
   }

   /* Apple's complete G17P float2-position VS: its sole/final LDDEV uses
    * normalized f79=2, signals slot 6, and waits for vertex_id in slot 1. */
   {
      static const uint8_t expected[] = {
         0x67, 0x10, 0x44, 0x00, 0x00, 0x80, 0x20,
         0x00, 0x59, 0x01, 0x00, 0x40, 0x48, 0x00,
      };
      struct agx3_mem_desc d = {
         .data = 0,
         .width = AGX3_MEM_W32,
         .mask = 3,
         .shift = 3,
         .base_is_uniform = true,
         .base = 0,
         .idx_kind = AGX3_MEM_IDX_REG,
         .idx_reg = 0,
         .idx_kill = true,
         .slot = 6,
         .wait_mask = 1,
         .last_load = true,
      };
      uint8_t out[AGX3_MEM_MAX_LENGTH];
      uint8_t len = 0;
      const bool ok = agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &d, out,
                                           &len);
      if (!ok || len != sizeof(expected) || memcmp(out, expected, len)) {
         fprintf(stderr, "FAIL G17P final vertex LDDEV\n");
         fail++;
      } else {
         pass++;
      }

      if (agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B, &d, out, &len) ||
          agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &d, out, &len)) {
         fprintf(stderr, "FAIL final-load store guard\n");
         fail++;
      } else {
         pass += 2;
      }
   }

   /* Apple Metal, applegpu_g17g (gpu/m5-xfb-alu-reference.metal). The final
    * LDDEV of a program is the 14-byte ep2 form with f82=2; every earlier
    * load keeps the 8-byte ep0 form. Same descriptor fields otherwise. */
   {
      static const struct {
         const char *name;
         uint16_t data, base, idx_reg;
         uint8_t width, mask, shift, slot;
         uint16_t wait;
         bool last;
         uint8_t nbytes;
         uint8_t bytes[14];
      } vecs[] = {
         /* m5_xfb_load_uint4_indexed: out[id] = table[index[id]] */
         {"index[id]", 0, 4, 8, AGX3_MEM_W32, 1, 2, 8, 1, false, 8,
          {0x0f, 0x04, 0x03, 0x08, 0x18, 0x22, 0x10, 0x40}},
         {"table[index]", 0, 0, 0, AGX3_MEM_W32, 15, 4, 8, 0x80, true, 14,
          {0x0f, 0x00, 0x03, 0x00, 0x78, 0x0a, 0x10, 0x80, 0x41, 0x20, 0x80,
           0x00, 0x00, 0x00}},
         /* m5_xfb_imad64: a[id] then b[id] */
         {"a[id]", 2, 0, 4, AGX3_MEM_W32, 1, 2, 8, 1, false, 8,
          {0x1f, 0x00, 0x03, 0x04, 0x18, 0x22, 0x10, 0x40}},
         {"b[id]", 0, 4, 4, AGX3_MEM_W32, 1, 2, 8, 0, true, 14,
          {0x0f, 0x04, 0x03, 0x04, 0x18, 0x02, 0x10, 0xc0, 0x41, 0x00, 0x80,
           0x00, 0x00, 0x00}},
         /* m5_xfb_ctz: a 16-bit element, sole load */
         {"ushort a[id]", 2, 0, 0, AGX3_MEM_W16, 1, 1, 8, 1, true, 14,
          {0x17, 0x00, 0x03, 0x00, 0x18, 0x22, 0x10, 0x80, 0xc1, 0x00, 0x80,
           0x00, 0x00, 0x00}},
      };
      for (size_t i = 0; i < sizeof(vecs) / sizeof(vecs[0]); ++i) {
         struct agx3_mem_desc d = {
            .data = vecs[i].data,
            .width = (enum agx3_mem_width)vecs[i].width,
            .mask = vecs[i].mask,
            .shift = vecs[i].shift,
            .base_is_uniform = true,
            .base = vecs[i].base,
            .idx_kind = AGX3_MEM_IDX_REG,
            .idx_reg = vecs[i].idx_reg,
            .slot = vecs[i].slot,
            .wait_mask = vecs[i].wait,
            .last_load = vecs[i].last,
         };
         uint8_t out[AGX3_MEM_MAX_LENGTH];
         uint8_t len = 0;
         if (!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &d, out, &len) ||
             len != vecs[i].nbytes || memcmp(out, vecs[i].bytes, len)) {
            fprintf(stderr, "FAIL G17G %s load\n", vecs[i].name);
            fail++;
         } else {
            pass++;
         }
      }
   }

   /* Fresh G17P: *(device uint *)(byte_base + offsets[id]). The
    * 32-bit access uses an unscaled byte index, not an element index. */
   {
      const uint8_t expected[]={0x67,0x00,0x46,0x00,0x01,0x80,0x20,
                                0x00,0x51,0x01,0x00,0x40,0x42,0x00};
      struct agx3_mem_desc d={.data=0,.width=AGX3_MEM_W32,.mask=1,
         .base_is_uniform=true,.base=4,.idx_kind=AGX3_MEM_IDX_REG,
         .idx_reg=0,.idx_kill=true,.shift=0,.slot=6,.wait_mask=32,
         .last_load=true};
      uint8_t out[AGX3_MEM_MAX_LENGTH],len=0;
      if(!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B,&d,out,&len)||
         len!=sizeof(expected)||memcmp(out,expected,len)){
         fprintf(stderr,"FAIL G17P byte-indexed u32 load\n");fail++;
      }else pass++;
   }

   /* Apple Metal 32023.917, applegpu_g17p, exact `device uchar *` scalar
    * load from buffer(1). The byte result occupies the low half of an
    * aligned GPR; the sole/final load carries f79=2. */
   {
      static const uint8_t expected[] = {
         0x67, 0x10, 0x44, 0x02, 0x01, 0x00, 0x20,
         0x00, 0x61, 0x01, 0x00, 0x40, 0x42, 0x00,
      };
      struct agx3_mem_desc d = {
         .data = 2,
         .width = AGX3_MEM_W8,
         .mask = 1,
         .shift = 0,
         .base_is_uniform = true,
         .base = 4,
         .idx_kind = AGX3_MEM_IDX_REG,
         .idx_reg = 0,
         .slot = 6,
         .wait_mask = 1,
         .last_load = true,
      };
      uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
      if (!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &d, out, &len) ||
          len != sizeof(expected) || memcmp(out, expected, len)) {
         fprintf(stderr, "FAIL G17P scalar-byte LDDEV\n");
         fail++;
      } else {
         pass++;
      }
   }

   /* Apple Metal 32023.917, applegpu_g17p. A relaxed atomic store/load uses
    * the ordinary STDEV/LDDEV family with one coherency field set: f75 for a
    * store and f77 for a load. The plain uint variants differ in exactly the
    * corresponding bit. */
   {
      static const uint8_t expected_store[] = {
         0xe7, 0x00, 0x54, 0x0c, 0x05, 0x02, 0x20,
         0x00, 0x11, 0x00, 0x00, 0xa0, 0x11, 0x00,
      };
      static const uint8_t expected_load[] = {
         0x67, 0x00, 0x44, 0x0a, 0x05, 0x85, 0x20,
         0x00, 0x51, 0x01, 0x00, 0x80, 0x46, 0x00,
      };
      struct agx3_mem_desc store = {
         .data = 12,
         .width = AGX3_MEM_W32,
         .mask = 1,
         .shift = 2,
         .base_is_uniform = true,
         .base = 20,
         .idx_kind = AGX3_MEM_IDX_REG,
         .idx_reg = 4,
         .coherent = true,
      };
      struct agx3_mem_desc load = {
         .data = 10,
         .width = AGX3_MEM_W32,
         .mask = 1,
         .shift = 2,
         .base_is_uniform = true,
         .base = 20,
         .idx_kind = AGX3_MEM_IDX_REG,
         .idx_reg = 10,
         .idx_kill = true,
         .slot = 6,
         .coherent = true,
         .agx3b_last_load = true,
      };
      uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
      if (!agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B, &store, out, &len) ||
          len != sizeof(expected_store) || memcmp(out, expected_store, len)) {
         fprintf(stderr, "FAIL G17P coherent STDEV\n");
         fail++;
      } else {
         pass++;
      }
      if (!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &load, out, &len) ||
          len != sizeof(expected_load) || memcmp(out, expected_load, len)) {
         fprintf(stderr, "FAIL G17P coherent LDDEV\n");
         fail++;
      } else {
         pass++;
      }
   }

   /* Negative and positive regression controls for enum validation,
    * wait_mask bounds, encoding allowlist, NULL guards, and aliasing. */
   {
      const struct agx3_mem_desc valid_load = {
         .data = 0,
         .width = AGX3_MEM_W32,
         .mask = 1,
         .shift = 2,
         .base_is_uniform = true,
         .base = 0,
         .idx_kind = AGX3_MEM_IDX_REG,
         .idx_reg = 0,
         .slot = 1,
         .wait_mask = 0,
      };
      const struct agx3_mem_desc valid_store = {
         .data = 0,
         .width = AGX3_MEM_W32,
         .mask = 1,
         .shift = 2,
         .base_is_uniform = true,
         .base = 0,
         .idx_kind = AGX3_MEM_IDX_REG,
         .idx_reg = 0,
         .wait_mask = 0,
      };
      uint8_t ref_load_c[AGX3_MEM_MAX_LENGTH], ref_store_c[AGX3_MEM_MAX_LENGTH];
      uint8_t ref_load_c_len = 0, ref_store_c_len = 0;
      if (!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &valid_load, ref_load_c,
                                &ref_load_c_len) ||
          !agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &valid_store,
                                 ref_store_c, &ref_store_c_len)) {
         fprintf(stderr, "FAIL reference AGX3C encode\n");
         fail++;
      } else {
         pass += 2;
      }

      /* 1. Invalid idx_kind enum values must fail closed without touching
       *    outputs (including odd/OOB idx_reg that previously bypassed checks). */
      static const enum agx3_mem_index bad_idx_kinds[] = {
         (enum agx3_mem_index)2,
         (enum agx3_mem_index)99,
         (enum agx3_mem_index)-1,
         (enum agx3_mem_index)0x100,
      };
      for (size_t i = 0; i < sizeof(bad_idx_kinds) / sizeof(bad_idx_kinds[0]);
           ++i) {
         struct agx3_mem_desc bad_l = valid_load;
         struct agx3_mem_desc bad_s = valid_store;
         bad_l.idx_kind = bad_idx_kinds[i];
         bad_l.idx_reg = (i & 1) ? 1 : 2;
         bad_s.idx_kind = bad_idx_kinds[i];
         bad_s.idx_reg = (i & 1) ? 193 : 2;
         uint8_t out[AGX3_MEM_MAX_LENGTH], canary[AGX3_MEM_MAX_LENGTH];
         memset(canary, 0xa5, sizeof(canary));
         memcpy(out, canary, sizeof(out));
         uint8_t len = 0x5a;
         if (agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &bad_l, out, &len) ||
             agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &bad_l, out, &len) ||
             agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &bad_l, 0, out,
                                       &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B, &bad_s, out, &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &bad_s, out, &len) ||
             len != 0x5a || memcmp(out, canary, sizeof(out)) != 0) {
            fprintf(stderr, "FAIL invalid idx_kind guard i=%zu\n", i);
            fail++;
         } else {
            pass += 5;
         }
      }

      /* 2. Out-of-range wait_mask bits must fail closed on AGX3B (6 slots),
       *    AGX3C (8 slots), and AGX3D (8 slots, single-bit). */
      static const uint16_t bad_waits_b[] = {
         0x0040, 0x0080, 0x0100, 0x0101, 0x8000, 0xffff,
      };
      for (size_t i = 0; i < sizeof(bad_waits_b) / sizeof(bad_waits_b[0]); ++i) {
         struct agx3_mem_desc bad_l = valid_load;
         struct agx3_mem_desc bad_s = valid_store;
         bad_l.wait_mask = bad_waits_b[i];
         bad_s.wait_mask = bad_waits_b[i];
         uint8_t out[AGX3_MEM_MAX_LENGTH], canary[AGX3_MEM_MAX_LENGTH];
         memset(canary, 0x5c, sizeof(canary));
         memcpy(out, canary, sizeof(out));
         uint8_t len = 0x33;
         if (agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &bad_l, out, &len) ||
             agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3B, &bad_l, 0, out,
                                       &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B, &bad_s, out, &len) ||
             len != 0x33 || memcmp(out, canary, sizeof(out)) != 0) {
            fprintf(stderr, "FAIL AGX3B wait_mask OOB 0x%x\n", bad_waits_b[i]);
            fail++;
         } else {
            pass += 3;
         }
      }

      static const uint16_t bad_waits_c[] = {
         0x0100, 0x0101, 0x0200, 0x8000, 0xffff,
      };
      for (size_t i = 0; i < sizeof(bad_waits_c) / sizeof(bad_waits_c[0]); ++i) {
         struct agx3_mem_desc bad_l = valid_load;
         struct agx3_mem_desc bad_s = valid_store;
         bad_l.wait_mask = bad_waits_c[i];
         bad_s.wait_mask = bad_waits_c[i];
         uint8_t out[AGX3_MEM_MAX_LENGTH], canary[AGX3_MEM_MAX_LENGTH];
         memset(canary, 0x5c, sizeof(canary));
         memcpy(out, canary, sizeof(out));
         uint8_t len = 0x33;
         if (agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &bad_l, out, &len) ||
             agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &bad_l, 0, out,
                                       &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &bad_s, out, &len) ||
             agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3D, &bad_l, out, &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3D, &bad_s, out, &len) ||
             len != 0x33 || memcmp(out, canary, sizeof(out)) != 0) {
            fprintf(stderr, "FAIL AGX3C/D wait_mask OOB 0x%x\n",
                    bad_waits_c[i]);
            fail++;
         } else {
            pass += 5;
         }
      }

      /* Positive boundary controls: max valid wait_mask still succeeds. */
      {
         struct agx3_mem_desc max_b = valid_load;
         struct agx3_mem_desc max_c = valid_load;
         max_b.wait_mask = 0x003f;
         max_c.wait_mask = 0x00ff;
         uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
         if (!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &max_b, out, &len) ||
             len == 0 || len > AGX3_MEM_MAX_LENGTH ||
             !agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &max_c, out, &len) ||
             len == 0 || len > AGX3_MEM_MAX_LENGTH) {
            fprintf(stderr, "FAIL max valid wait_mask boundary\n");
            fail++;
         } else {
            pass += 2;
         }
      }

      /* 3. Unsupported encodings and NULL pointer guards. */
      {
         uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
         if (agx3_mem_encode_load(AGX_ISA_ENCODING_UNKNOWN, &valid_load, out,
                                  &len) ||
             agx3_mem_encode_load((enum agx_isa_encoding)99, &valid_load, out,
                                  &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_UNKNOWN, &valid_store, out,
                                   &len) ||
             agx3_mem_encode_store((enum agx_isa_encoding)99, &valid_store, out,
                                   &len) ||
             agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, NULL, out, &len) ||
             agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &valid_load, NULL,
                                  &len) ||
             agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &valid_load, out,
                                  NULL) ||
             agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &valid_load, 0,
                                       NULL, &len) ||
             agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &valid_load, 0,
                                       out, NULL) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, NULL, out, &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &valid_store, NULL,
                                   &len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &valid_store, out,
                                   NULL)) {
            fprintf(stderr, "FAIL encoding/NULL guards\n");
            fail++;
         } else {
            pass += 12;
         }
      }

      /* 4. Output-to-output aliasing (len inside out[0..AGX3_MEM_MAX_LENGTH-1])
       *    must fail closed without mutating the buffer. */
      static const size_t alias_offsets[] = {
         0, 1, 7, AGX3_MEM_MAX_LENGTH - 1,
      };
      for (size_t i = 0; i < sizeof(alias_offsets) / sizeof(alias_offsets[0]);
           ++i) {
         uint8_t out[AGX3_MEM_MAX_LENGTH], canary[AGX3_MEM_MAX_LENGTH];
         memset(canary, 0xc3, sizeof(canary));
         memcpy(out, canary, sizeof(out));
         uint8_t *aliased_len = &out[alias_offsets[i]];
         if (agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &valid_load, out,
                                  aliased_len) ||
             agx3_mem_encode_load_form(AGX_ISA_ENCODING_AGX3C, &valid_load, 0,
                                       out, aliased_len) ||
             agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &valid_store, out,
                                   aliased_len) ||
             memcmp(out, canary, sizeof(out)) != 0) {
            fprintf(stderr, "FAIL out/len aliasing offset=%zu\n",
                    alias_offsets[i]);
            fail++;
         } else {
            pass += 3;
         }
      }

      /* 5. Positive aliasing controls: adjacent non-overlapping out/len and
       *    input-to-output aliasing (out or len overlapping desc) succeed
       *    losslessly and reproduce reference bytes. */
      {
         uint8_t buf[AGX3_MEM_MAX_LENGTH + 2];
         /* len immediately after out */
         memset(buf, 0, sizeof(buf));
         if (!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &valid_load, buf,
                                   &buf[AGX3_MEM_MAX_LENGTH]) ||
             buf[AGX3_MEM_MAX_LENGTH] != ref_load_c_len ||
             memcmp(buf, ref_load_c, ref_load_c_len) != 0) {
            fprintf(stderr, "FAIL adjacent out+len (len after out)\n");
            fail++;
         } else {
            pass++;
         }
         /* len immediately before out */
         memset(buf, 0, sizeof(buf));
         if (!agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &valid_store,
                                    buf + 1, &buf[0]) ||
             buf[0] != ref_store_c_len ||
             memcmp(buf + 1, ref_store_c, ref_store_c_len) != 0) {
            fprintf(stderr, "FAIL adjacent out+len (len before out)\n");
            fail++;
         } else {
            pass++;
         }
         /* out aliasing desc */
         union {
            struct agx3_mem_desc desc;
            uint8_t out[AGX3_MEM_MAX_LENGTH];
         } alias_in;
         uint8_t len = 0;
         alias_in.desc = valid_load;
         if (!agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &alias_in.desc,
                                   alias_in.out, &len) ||
             len != ref_load_c_len ||
             memcmp(alias_in.out, ref_load_c, ref_load_c_len) != 0) {
            fprintf(stderr, "FAIL out aliasing desc (load)\n");
            fail++;
         } else {
            pass++;
         }
         alias_in.desc = valid_store;
         len = 0;
         if (!agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3C, &alias_in.desc,
                                    alias_in.out, &len) ||
             len != ref_store_c_len ||
             memcmp(alias_in.out, ref_store_c, ref_store_c_len) != 0) {
            fprintf(stderr, "FAIL out aliasing desc (store)\n");
            fail++;
         } else {
            pass++;
         }
      }
   }

   /* AGX3B stdev encodes four-half-aligned uniform bases across u0..u508
    * (agx3b_tables.txt group 819: 32[2+7]>2.0) and rejects unaligned or
    * out-of-range uniform bases. */
   {
      static const uint16_t valid_bases[] = {0, 252, 256, 384, 508};
      for (size_t bi = 0; bi < sizeof(valid_bases) / sizeof(valid_bases[0]); ++bi) {
         struct agx3_mem_desc d = {
            .data = 4,
            .width = AGX3_MEM_W32,
            .mask = 1,
            .base_is_uniform = true,
            .base = valid_bases[bi],
            .idx_kind = AGX3_MEM_IDX_IMM,
            .byte_off = 0,
         };
         uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
         if (!agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B, &d, out, &len) ||
             len != 14) {
            fprintf(stderr, "FAIL AGX3B stdev high uniform base u%u\n",
                    valid_bases[bi]);
            fail++;
            continue;
         }
         const uint16_t word2 = (uint16_t)out[4] | ((uint16_t)out[5] << 8);
         const uint16_t encoded_base = (word2 & 0x7fu) << 2;
         if (encoded_base != valid_bases[bi]) {
            fprintf(stderr, "FAIL AGX3B stdev base bits: got u%u want u%u\n",
                    encoded_base, valid_bases[bi]);
            fail++;
         } else {
            pass++;
         }
      }

      static const uint16_t invalid_bases[] = {2, 254, 258, 510, 512};
      for (size_t bi = 0; bi < sizeof(invalid_bases) / sizeof(invalid_bases[0]); ++bi) {
         struct agx3_mem_desc d = {
            .data = 4,
            .width = AGX3_MEM_W32,
            .mask = 1,
            .base_is_uniform = true,
            .base = invalid_bases[bi],
            .idx_kind = AGX3_MEM_IDX_IMM,
            .byte_off = 0,
         };
         uint8_t out[AGX3_MEM_MAX_LENGTH], len = 0;
         if (agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B, &d, out, &len)) {
            fprintf(stderr, "FAIL AGX3B stdev accepted invalid uniform base u%u\n",
                    invalid_bases[bi]);
            fail++;
         } else {
            pass++;
         }
      }
   }

   if (fail) {
      fprintf(stderr, "agx3_mem_core: %u of %zu failed\n", fail, mem_vec_count);
      return 1;
   }
   printf("agx3_mem_core: all %u corpus memory ops reproduced\n", pass);
   return 0;
}
