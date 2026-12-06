/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_atomic_core.h"

#include "agx3_binder.h"

#include <stddef.h>
#include <string.h>

#define KV(f, v) {(uint16_t)(f), (uint64_t)(v)}

static bool
spans_overlap(const void *a, size_t a_size, const void *b, size_t b_size)
{
   if (!a || !b || a_size == 0 || b_size == 0)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   const uintptr_t a_end =
      a_size > UINTPTR_MAX - a_start ? UINTPTR_MAX : a_start + a_size;
   const uintptr_t b_end =
      b_size > UINTPTR_MAX - b_start ? UINTPTR_MAX : b_start + b_size;
   return a_start < b_end && b_start < a_end;
}

static bool
outputs_ok(const uint8_t *out, const uint8_t *len)
{
   return out != NULL && len != NULL &&
          !spans_overlap(out, AGX3_ATOMIC_MAX_LENGTH, len, sizeof(*len));
}

/* Scoreboard slots are machine behaviour: eight on every G17-class part.
 * Device atomics retain the agx3b/agx3c boundary. */
static unsigned
slot_count(enum agx_isa_encoding enc)
{
   return agx_encoding_is_g17_class(enc) ? 8 : 6;
}

static bool
op_ok(enum agx3_atomic_op op)
{
   return op >= AGX3_ATOMIC_ADD && op <= AGX3_ATOMIC_FADD;
}

static bool
standalone_return_form(const struct agx3_device_atomic_desc *d)
{
   return d->op == AGX3_ATOMIC_XCHG ||
          (d->returns_value && d->op >= AGX3_ATOMIC_UMIN &&
           d->op <= AGX3_ATOMIC_IMAX);
}

static unsigned
append_waits(uint16_t wait_mask, struct agx3_field_kv *fields, unsigned n)
{
   for (unsigned i = 0; i < 8; ++i) {
      if (wait_mask & (1u << i))
         fields[n++] = (struct agx3_field_kv)KV(76 + i, 1);
   }

   return n;
}

static bool
compose_staged(enum agx_isa_encoding enc, enum agx3_mnemonic mnemonic, int ep,
               const struct agx3_field_kv *fields, unsigned nfields,
               uint8_t out[AGX3_ATOMIC_MAX_LENGTH], uint8_t *len)
{
   uint8_t staged[2 * AGX3_MAX_WORDS];
   uint8_t staged_len = 0;

   if (!agx3_bind_compose(enc, mnemonic, ep, fields, nfields, NULL, 0, staged,
                          &staged_len) ||
       staged_len == 0 || staged_len > AGX3_ATOMIC_MAX_LENGTH)
      return false;

   memcpy(out, staged, staged_len);
   *len = staged_len;
   return true;
}

static bool
compose_first(enum agx_isa_encoding enc, enum agx3_mnemonic mnemonic,
              const struct agx3_field_kv *fields, unsigned nfields,
              uint8_t out[AGX3_ATOMIC_MAX_LENGTH], uint8_t *len)
{
   if (enc == AGX_ISA_ENCODING_AGX3D)
      return compose_staged(enc, mnemonic, AGX3_BIND_APPLE_ORDER, fields,
                            nfields, out, len);

   /* The encoding points to try are a per-table layout: twelve agx3c
    * atomicdev/atomictg forms, one agx3b form, none elsewhere. */
   const unsigned count = enc == AGX_ISA_ENCODING_AGX3C   ? 12
                          : enc == AGX_ISA_ENCODING_AGX3B ? 1
                                                          : 0;

   for (unsigned ep = 0; ep < count; ++ep) {
      if (compose_staged(enc, mnemonic, ep, fields, nfields, out, len))
         return true;
   }

   return false;
}

bool
agx3_atomic_encode_device(enum agx_isa_encoding enc,
                          const struct agx3_device_atomic_desc *d,
                          uint8_t out[AGX3_ATOMIC_MAX_LENGTH], uint8_t *len)
{
   if (!outputs_ok(out, len))
      return false;

   if (d == NULL) {
      memset(out, 0, AGX3_ATOMIC_MAX_LENGTH);
      *len = 0;
      return false;
   }

   /* Snapshot input before clearing outputs so descriptor/output aliasing
    * remains lossless. */
   const struct agx3_device_atomic_desc desc = *d;
   memset(out, 0, AGX3_ATOMIC_MAX_LENGTH);
   *len = 0;

   /* AGX3b has a 192-half GPR file; AGX3c/AGX3d address the full 256-half file
    * (matching agx3_mem_core.c). */
   const bool wide = agx_encoding_is_g17_class(enc);
   const unsigned file_halves = wide ? 256u : 192u;
   const unsigned base_max = wide ? 252u : 188u;
   const unsigned idx_max = wide ? 254u : 190u;
   const unsigned value_halves = desc.op == AGX3_ATOMIC_CMPXCHG ? 4u : 2u;

   if (!agx_isa_is_agx3(enc) || !op_ok(desc.op) ||
       (desc.op == AGX3_ATOMIC_FADD && enc != AGX_ISA_ENCODING_AGX3B) ||
       (desc.value & 1u) != 0 ||
       (unsigned)desc.value + value_halves > file_halves ||
       desc.index_shift > 4 || desc.byte_offset < -32768 ||
       desc.byte_offset > 32767 ||
       (desc.wait_mask & ~((1u << slot_count(enc)) - 1u)))
      return false;

   if (desc.returns_value) {
      if (desc.slot < 1 || desc.slot > slot_count(enc) ||
          (desc.result & 1u) != 0 || (unsigned)desc.result + 2u > file_halves)
         return false;
      if (enc == AGX_ISA_ENCODING_AGX3B && desc.result != desc.value)
         return false;
      if ((desc.result_tps_half & 1u) || desc.result_tps_half > 0x1fffe ||
          (enc != AGX_ISA_ENCODING_AGX3B && desc.result_tps_half))
         return false;
   } else if (desc.result != 0 || desc.slot != 0 || desc.result_tps_half) {
      return false;
   }

   if (desc.base_kind == AGX3_ATOMIC_BASE_UNIFORM) {
      if ((desc.base & 3u) != 0 || desc.base > 508u)
         return false;
   } else if (desc.base_kind == AGX3_ATOMIC_BASE_REGISTER) {
      if ((desc.base & 1u) != 0 || desc.base > base_max)
         return false;
   } else {
      return false;
   }

   switch (desc.index_kind) {
   case AGX3_ATOMIC_INDEX_IMMEDIATE:
      if (desc.index_kill)
         return false;
      break;
   case AGX3_ATOMIC_INDEX_REGISTER:
      if ((desc.index & 1u) != 0 || desc.index > idx_max)
         return false;
      break;
   case AGX3_ATOMIC_INDEX_UNIFORM:
      if (desc.index_kill || (unsigned)desc.index + 2u > 512u)
         return false;
      break;
   default:
      return false;
   }

   struct agx3_field_kv f[48];
   unsigned n = 0;

   /* Cross-generation constants and named roles. */
   f[n++] = (struct agx3_field_kv)KV(10, 2); /* witnessed 32-bit form */
   f[n++] = (struct agx3_field_kv)KV(16, desc.value);
   f[n++] = (struct agx3_field_kv)KV(23, 2);
   f[n++] = (struct agx3_field_kv)KV(24, 2);
   f[n++] = (struct agx3_field_kv)KV(27, desc.value_kill ? 1 : 0);
   f[n++] = (struct agx3_field_kv)KV(37, desc.index_kind);
   f[n++] = (struct agx3_field_kv)KV(
      38, desc.index_kind == AGX3_ATOMIC_INDEX_IMMEDIATE && desc.index == 0
             ? 1
             : 2);
   f[n++] = (struct agx3_field_kv)KV(52, desc.base_kind);
   f[n++] = (struct agx3_field_kv)KV(53, 3);
   f[n++] = (struct agx3_field_kv)KV(68, 1);
   f[n++] = (struct agx3_field_kv)KV(88, desc.op);
   f[n++] = (struct agx3_field_kv)KV(90, 1);
   f[n++] = (struct agx3_field_kv)KV(92, desc.index_shift);
   f[n++] =
      (struct agx3_field_kv)KV(93, (uint16_t)desc.byte_offset);

   f[n++] = (struct agx3_field_kv)KV(
      desc.base_kind == AGX3_ATOMIC_BASE_UNIFORM ? 46 : 45, desc.base);
   f[n++] = (struct agx3_field_kv)KV(
      desc.index_kind == AGX3_ATOMIC_INDEX_IMMEDIATE
         ? 29
         : (desc.index_kind == AGX3_ATOMIC_INDEX_REGISTER ? 30 : 31),
      desc.index);
   if (desc.index_kill)
      f[n++] = (struct agx3_field_kv)KV(41, 1);

   /* The same physical field is also scoreboard slot 6/8.  Xchg always uses
    * the standalone family. Returned min/max join that family, while returned
    * cmpxchg uses the masked arithmetic family. Non-returning cmpxchg remains
    * independently witnessed in the standalone family. */
   if (standalone_return_form(&desc) ||
       (!desc.returns_value && desc.op == AGX3_ATOMIC_CMPXCHG))
      f[n++] = (struct agx3_field_kv)KV(
         enc == AGX_ISA_ENCODING_AGX3C ? 83 : 81, 1);

   if (desc.returns_value) {
      f[n++] = (struct agx3_field_kv)KV(9,
         enc == AGX_ISA_ENCODING_AGX3C ? 2 : 4);
      f[n++] = (struct agx3_field_kv)KV(12, desc.slot);
      if (enc == AGX_ISA_ENCODING_AGX3B)
         f[n++] = (struct agx3_field_kv)KV(4, desc.result_tps_half);
      f[n++] = (struct agx3_field_kv)KV(89, 1);
      if (enc == AGX_ISA_ENCODING_AGX3C) {
         f[n++] = (struct agx3_field_kv)KV(2, desc.result);
         f[n++] = (struct agx3_field_kv)KV(75, 1);
         f[n++] = (struct agx3_field_kv)KV(102, 1);
      }
   }

   if (enc == AGX_ISA_ENCODING_AGX3C) {
      f[n++] = (struct agx3_field_kv)KV(59, 15);
      f[n++] = (struct agx3_field_kv)KV(67, 1);
      f[n++] = (struct agx3_field_kv)KV(73, 6);
      f[n++] = (struct agx3_field_kv)KV(
         74, desc.op == AGX3_ATOMIC_CMPXCHG ? 3 : 1);
   }

   /* On AGX3b, f76 also selects the elected/partial-execution arithmetic
    * family. Native returned xchg/min/max keep their standalone form even
    * inside the same compiler-generated first-lane block. */
   const uint16_t waits =
      desc.wait_mask |
      ((enc == AGX_ISA_ENCODING_AGX3B && desc.exec_masked &&
        !standalone_return_form(&desc))
          ? 1
          : 0);
   n = append_waits(waits, f, n);
   return compose_first(enc, AGX3_MN_atomicdev, f, n, out, len);
}

/* g18g admits the G18G-witnessed returning form that kills its register
 * byte address; agx3d is G18G only, so it always does. */
static bool
encode_local(enum agx_isa_encoding enc, const struct agx3_local_atomic_desc *d,
             bool g18g, uint8_t out[AGX3_ATOMIC_MAX_LENGTH], uint8_t *len)
{
   if (!outputs_ok(out, len))
      return false;

   if (d == NULL) {
      memset(out, 0, AGX3_ATOMIC_MAX_LENGTH);
      *len = 0;
      return false;
   }

   /* Snapshot input before clearing outputs so descriptor/output aliasing
    * remains lossless. */
   const struct agx3_local_atomic_desc desc = *d;
   memset(out, 0, AGX3_ATOMIC_MAX_LENGTH);
   *len = 0;

   g18g = g18g || enc == AGX_ISA_ENCODING_AGX3D;
   const unsigned file_halves = agx_encoding_is_g17_class(enc) ? 256u : 192u;
   const unsigned reg_max = file_halves - 1u;
   const unsigned value_halves = desc.op == AGX3_ATOMIC_CMPXCHG ? 4u : 2u;

   if ((!agx_isa_is_agx3(enc) && enc != AGX_ISA_ENCODING_AGX3D) ||
       !op_ok(desc.op) || desc.op == AGX3_ATOMIC_FADD ||
       (desc.value & 1u) != 0 ||
       (unsigned)desc.value + value_halves > file_halves ||
       (desc.wait_mask & ~((1u << slot_count(enc)) - 1u)))
      return false;

   if (desc.returns_value) {
      if ((desc.result & 1u) != 0 ||
          (unsigned)desc.result + 2u > file_halves || desc.slot < 1 ||
          desc.slot > slot_count(enc) ||
          (desc.address_kind != AGX3_ATOMIC_INDEX_IMMEDIATE &&
           desc.address_kind != AGX3_ATOMIC_INDEX_REGISTER) ||
          (desc.address_kind == AGX3_ATOMIC_INDEX_IMMEDIATE &&
           ((desc.address & 3u) != 0 || desc.address_kill)) ||
          (desc.address_kind == AGX3_ATOMIC_INDEX_REGISTER &&
           desc.address > reg_max) ||
          (desc.address_kill &&
           (!g18g || enc == AGX_ISA_ENCODING_AGX3B ||
            desc.address_kind != AGX3_ATOMIC_INDEX_REGISTER)))
         return false;
   } else {
      /* G17G-family (agx3c) also has a no-result form at an immediate byte
       * address. G17G/G18G programs selecting between two threadgroup
       * pointers establish the register byte-base form for all eleven
       * operations, with and without a result; resultless forms omit the
       * result registers and producer slot. */
      if (desc.result != 0 || desc.slot != 0)
         return false;

      if (desc.address_kind == AGX3_ATOMIC_INDEX_IMMEDIATE) {
         if (desc.address_kill || (desc.address & 3u) != 0)
            return false;
      } else if (desc.address_kind == AGX3_ATOMIC_INDEX_REGISTER) {
         if (desc.address > reg_max)
            return false;
      } else {
         return false;
      }
   }

   struct agx3_field_kv f[40];
   unsigned n = 0;
   f[n++] = (struct agx3_field_kv)KV(10, 2);
   f[n++] = (struct agx3_field_kv)KV(16, desc.value);
   f[n++] = (struct agx3_field_kv)KV(23, 2);
   f[n++] = (struct agx3_field_kv)KV(24, 2);
   f[n++] = (struct agx3_field_kv)KV(27, desc.value_kill ? 1 : 0);
   f[n++] = (struct agx3_field_kv)KV(37, 1);
   f[n++] = (struct agx3_field_kv)KV(38, 1);
   f[n++] = (struct agx3_field_kv)KV(53, 1);
   f[n++] = (struct agx3_field_kv)KV(68, 1);
   f[n++] = (struct agx3_field_kv)KV(84, desc.op);
   f[n++] = (struct agx3_field_kv)KV(86, 1);

   if (desc.address_kind == AGX3_ATOMIC_INDEX_REGISTER) {
      f[n++] = (struct agx3_field_kv)KV(52, 2);
      f[n++] = (struct agx3_field_kv)KV(45, desc.address);
      if (desc.address_kill)
         f[n++] = (struct agx3_field_kv)KV(56, 1);
   } else {
      f[n++] = (struct agx3_field_kv)KV(52, 1);
      f[n++] = (struct agx3_field_kv)KV(89, desc.address);
   }

   if (desc.returns_value) {
      f[n++] = (struct agx3_field_kv)KV(2, desc.result);
      f[n++] = (struct agx3_field_kv)KV(9, 2);
      f[n++] = (struct agx3_field_kv)KV(12, desc.slot);
      f[n++] = (struct agx3_field_kv)KV(85, 1);
   }

   if ((desc.op == AGX3_ATOMIC_XCHG || desc.op == AGX3_ATOMIC_CMPXCHG) &&
       enc != AGX_ISA_ENCODING_AGX3D)
      f[n++] = (struct agx3_field_kv)KV(
         enc == AGX_ISA_ENCODING_AGX3C ? 83 : 81, 1);

   if (agx_encoding_is_g17_class(enc)) {
      if (desc.returns_value)
         f[n++] = (struct agx3_field_kv)KV(11, 1);
      f[n++] = (struct agx3_field_kv)KV(59, 15);
      f[n++] = (struct agx3_field_kv)KV(67, 1);
      f[n++] = (struct agx3_field_kv)KV(73, 7);
      f[n++] = (struct agx3_field_kv)KV(
         74, desc.op == AGX3_ATOMIC_CMPXCHG ? 3 : 1);
      if (desc.returns_value)
         f[n++] = (struct agx3_field_kv)KV(75, 1);
      f[n++] = (struct agx3_field_kv)KV(95, 2);
      f[n++] = (struct agx3_field_kv)KV(98, 1);
   }

   n = append_waits(desc.wait_mask, f, n);
   return compose_first(enc, AGX3_MN_atomictg, f, n, out, len);
}

bool
agx3_atomic_encode_local(enum agx_isa_encoding enc,
                         const struct agx3_local_atomic_desc *d,
                         uint8_t out[AGX3_ATOMIC_MAX_LENGTH], uint8_t *len)
{
   return encode_local(enc, d, false, out, len);
}

bool
agx3_atomic_encode_local_g18g(enum agx_isa_encoding enc,
                              const struct agx3_local_atomic_desc *d,
                              uint8_t out[AGX3_ATOMIC_MAX_LENGTH],
                              uint8_t *len)
{
   return encode_local(enc, d, true, out, len);
}
