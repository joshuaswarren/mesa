/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "agx_nir.h"
}

/* A robust buffer access is bounds-checked in software on its 32-bit offset,
 * built by nir_lower_explicit_io as amul(index, stride) plus member offsets.
 * The check sees that offset modulo 2^32, so an index such as 0x40000001 into
 * a uint[] passes it at offset 4. With checked offsets, agx_nir_lower_address
 * must address every access at base + that same 32-bit offset, for every
 * index: never at the unwrapped index * stride, which lies 4 GiB away.
 * Without checked offsets an access is valid, and only valid offsets (below
 * 2^31) must keep their address.
 */

namespace {

enum shape {
   ARRAY,          /* amul(x, d)            a[x] */
   MEMBER,         /* amul(x, d) + c        s[x].m, or a header before a[] */
   SHIFTED,        /* amul(x + k, d)        a[x + k] */
   SHIFTED_MEMBER, /* amul(x + k, d) + c    s[x + k].m */
};

enum kind { LOAD, STORE, ATOMIC };

struct access {
   unsigned bit_size, comps;
   enum kind kind;
};

struct form {
   enum shape shape;
   uint32_t d;
   int32_t k, c;
};

/* The 32-bit offset as the shader computes it, and the check tests it. */
static uint32_t
offset32(const struct form &f, uint32_t x)
{
   const bool shifted = f.shape == SHIFTED || f.shape == SHIFTED_MEMBER;
   const bool member = f.shape == MEMBER || f.shape == SHIFTED_MEMBER;
   const uint32_t i = shifted ? x + (uint32_t)f.k : x;
   return i * f.d + (member ? (uint32_t)f.c : 0);
}

/* The same offset without wrapping, as a valid access has it. */
static int64_t
offset_unwrapped(const struct form &f, uint32_t x)
{
   const bool shifted = f.shape == SHIFTED || f.shape == SHIFTED_MEMBER;
   const bool member = f.shape == MEMBER || f.shape == SHIFTED_MEMBER;
   const int64_t i = shifted ? (int64_t)x + f.k : (int64_t)x;
   return i * f.d + (member ? f.c : 0);
}

static nir_def *
build_offset(nir_builder *b, const struct form &f, nir_def *x)
{
   const bool shifted = f.shape == SHIFTED || f.shape == SHIFTED_MEMBER;
   const bool member = f.shape == MEMBER || f.shape == SHIFTED_MEMBER;
   nir_def *i = shifted ? nir_iadd_imm(b, x, f.k) : x;
   nir_def *o = nir_amul_imm(b, i, f.d);
   return member ? nir_iadd_imm(b, o, f.c) : o;
}

struct result {
   bool ok;
   uint64_t address;
};

/* The address of the access, from its lowered form */
static uint64_t
lowered_address(nir_intrinsic_instr *intr, unsigned base_src,
                const struct access &acc)
{
   const uint64_t base = nir_src_as_uint(intr->src[base_src]);
   const uint32_t idx = nir_src_as_uint(intr->src[base_src + 1]);
   const uint64_t ext = nir_intrinsic_sign_extend(intr)
                           ? (uint64_t)(int64_t)(int32_t)idx
                           : (uint64_t)idx;
   if (acc.kind == ATOMIC)
      return base + (ext << util_logbase2(acc.bit_size / 8));

   const unsigned mem_base = nir_intrinsic_base(intr);
   const enum pipe_format format = nir_intrinsic_format(intr);
   const unsigned fs = util_logbase2(util_format_get_blocksize(format));
   const unsigned scale =
      (mem_base & AGX_NIR_MEMORY_INDEX_BYTES) ? 0 : fs + (mem_base & 7);
   return base + (ext << scale) +
          (uint64_t)(int64_t)(int16_t)(mem_base >>
                                       AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
}

/* Lower base + u2u64(offset), with offset built by build() from x, and give
 * the address of the access for p_value and x_value. */
template <typename F>
static struct result
lower(F build, struct access acc, bool byte_indices, bool byte_offsets,
      bool checked, uint64_t p_value, uint32_t x_value)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "checked");
   nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *addr = nir_iadd(&b, p, nir_u2u64(&b, build(&b, x)));
   const unsigned align = acc.bit_size / 8;
   if (acc.kind == STORE) {
      nir_store_global(&b, nir_imm_zero(&b, acc.comps, acc.bit_size), addr,
                       .align_mul = align);
   } else {
      nir_def *v = acc.kind == ATOMIC
                      ? nir_global_atomic(&b, acc.bit_size, addr,
                                          nir_imm_intN_t(&b, 1, acc.bit_size),
                                          .atomic_op = nir_atomic_op_iadd)
                      : nir_load_global(&b, acc.comps, acc.bit_size, addr,
                                        .align_mul = align);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = align);
   }
   agx_nir_lower_address(b.shader, byte_indices, byte_offsets, checked);

   nir_intrinsic_instr *intr = NULL;
   unsigned base_src = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
         if ((i->intrinsic == nir_intrinsic_load_agx && acc.kind == LOAD) ||
             (i->intrinsic == nir_intrinsic_global_atomic_agx &&
              acc.kind == ATOMIC)) {
            intr = i;
            base_src = 0;
         } else if (i->intrinsic == nir_intrinsic_store_agx &&
                    acc.kind == STORE) {
            intr = i;
            base_src = 1;
         }
      }
   }

   struct result r = {false, 0};
   if (intr) {
      b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
      nir_def_rewrite_uses(p, nir_imm_int64(&b, p_value));
      nir_def_rewrite_uses(x, nir_imm_int(&b, x_value));
      nir_opt_constant_folding(b.shader);
      if (nir_src_is_const(intr->src[base_src]) &&
          nir_src_is_const(intr->src[base_src + 1])) {
         r.address = lowered_address(intr, base_src, acc);
         r.ok = true;
      }
   }
   ralloc_free(b.shader);
   return r;
}

static struct result
lower_form(const struct form &f, struct access acc, bool byte_indices,
           bool byte_offsets, bool checked, uint64_t p, uint32_t x)
{
   return lower([&](nir_builder *b, nir_def *xd) { return build_offset(b, f, xd); },
                acc, byte_indices, byte_offsets, checked, p, x);
}

static const uint32_t xs[] = {
   0u,          1u,          2u,          0x0fffffffu, 0x10000000u,
   0x1fffffffu, 0x3fffffffu, 0x40000000u, 0x40000001u, 0x55555555u,
   0x55555556u,
   0x7fffffffu, 0x80000000u, 0xaaaaaaabu, 0xefffffffu, 0xf0000000u,
   0xfffffffeu, 0xffffffffu,
};

static const struct access accesses[] = {
   {32, 1, LOAD},  {32, 4, LOAD},  {16, 1, LOAD},  {8, 1, LOAD},
   {32, 1, STORE}, {16, 2, STORE}, {8, 1, STORE},  {32, 1, ATOMIC},
};

/* {byte_indices, byte_offsets}: AGX2, AGX3B, M5 */
static const bool option_sets[][2] = {
   {false, false}, {true, false}, {false, true}, {true, true}};

static std::vector<struct form>
forms(const struct access &acc)
{
   const uint32_t size = acc.bit_size / 8;
   std::vector<struct form> out;
   for (uint32_t d : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 32u, 48u, 64u}) {
      if (d % size)
         continue;
      out.push_back({ARRAY, d, 0, 0});
      for (int32_t c : {(int32_t)size, 4, 8, 12, 16, 0x7ff0})
         if (c % size == 0)
            out.push_back({MEMBER, d, 0, c});
      for (int32_t k : {-1, 1, 3}) {
         out.push_back({SHIFTED, d, k, 0});
         out.push_back({SHIFTED_MEMBER, d, k, (int32_t)size});
         out.push_back({SHIFTED_MEMBER, d, k, 16});
      }
   }
   return out;
}

/* Checked: every index, wrapping or not, reaches base + the checked offset.
 * This is what keeps a robust access within the buffer its check tested. */
TEST(LowerAddressCheckedOffsets, EveryAccessGoesWhereItWasChecked)
{
   const uint64_t p = 0x0000123400000000ull;
   for (struct access acc : accesses) {
      for (const struct form &f : forms(acc)) {
         for (const bool *o : option_sets) {
            for (uint32_t x : xs) {
               struct result r = lower_form(f, acc, o[0], o[1], true, p, x);
               ASSERT_TRUE(r.ok);
               EXPECT_EQ(r.address, p + offset32(f, x))
                  << std::hex << "shape " << f.shape << " d " << f.d << " k "
                  << std::dec << f.k << " c " << f.c << " bits "
                  << acc.bit_size << " kind " << acc.kind << " options "
                  << o[0] << o[1] << std::hex << " x 0x" << x;
            }
         }
      }
   }
}

/* The finding's examples, at the M5's options: each passes the check at a
 * small offset, and must be addressed there. */
TEST(LowerAddressCheckedOffsets, WrappingIndicesStayInTheBuffer)
{
   const uint64_t p = 0x0000123400000000ull;
   const struct access store = {32, 1, STORE};
   const struct {
      struct form f;
      uint32_t x, checked;
   } cases[] = {
      /* uint data[]; data[0x40000001] */
      {{ARRAY, 4, 0, 0}, 0x40000001u, 4},
      /* uvec4 data[]; data[0x10000000].y */
      {{MEMBER, 16, 0, 4}, 0x10000000u, 4},
      /* struct { uint n; uvec4 a[]; }; a[0x0fffffff].x */
      {{MEMBER, 16, 0, 16}, 0x0fffffffu, 0},
      /* uint data[]; data[i + 1], i = 0x3fffffff */
      {{SHIFTED, 4, 1, 0}, 0x3fffffffu, 0},
      /* uvec4 data[]; data[i + 1].y, i = 0x0fffffff */
      {{SHIFTED_MEMBER, 16, 1, 4}, 0x0fffffffu, 4},
      /* the same at a negative 64-bit index: i = 0xefffffff */
      {{SHIFTED_MEMBER, 16, 1, 4}, 0xefffffffu, 4},
   };
   for (const auto &t : cases) {
      ASSERT_EQ(offset32(t.f, t.x), t.checked);
      for (const bool *o : option_sets) {
         struct result r = lower_form(t.f, store, o[0], o[1], true, p, t.x);
         ASSERT_TRUE(r.ok);
         EXPECT_EQ(r.address, p + t.checked)
            << "shape " << t.f.shape << std::hex << " x 0x" << t.x;
      }
   }
}

/* Unchecked: a valid access (a nonnegative array index, an offset below
 * 2^31) keeps its address, and that includes the last bytes of a 2 GiB
 * buffer. */
TEST(LowerAddressCheckedOffsets, ValidOffsetsKeepTheirAddressUnchecked)
{
   const uint64_t p = 0x0000123400000000ull;
   for (struct access acc : accesses) {
      for (const struct form &f : forms(acc)) {
         /* x for the last valid element, and the elements around it */
         std::vector<uint32_t> vals(std::begin(xs), std::end(xs));
         const int64_t member = (f.shape == MEMBER || f.shape == SHIFTED_MEMBER)
                                   ? f.c
                                   : 0;
         const int64_t k = (f.shape == SHIFTED || f.shape == SHIFTED_MEMBER)
                              ? f.k
                              : 0;
         const int64_t last = (INT32_MAX - (acc.bit_size / 8) * acc.comps -
                               member) / f.d - k;
         for (int64_t dx = -2; dx <= 0; ++dx)
            vals.push_back((uint32_t)(last + dx));
         for (const bool *o : option_sets) {
            for (uint32_t x : vals) {
               /* A valid access has a nonnegative array index. */
               const int64_t v = offset_unwrapped(f, x);
               if ((int64_t)x + k < 0 || v < 0 ||
                   v + (acc.bit_size / 8) * acc.comps > INT32_MAX)
                  continue;
               struct result r = lower_form(f, acc, o[0], o[1], false, p, x);
               ASSERT_TRUE(r.ok);
               EXPECT_EQ(r.address, p + (uint64_t)v)
                  << std::hex << "shape " << f.shape << " d " << f.d << " k "
                  << std::dec << f.k << " c " << f.c << " bits "
                  << acc.bit_size << " kind " << acc.kind << " options "
                  << o[0] << o[1] << std::hex << " x 0x" << x;
            }
         }
      }
   }
}

/* Checked offsets ignore the shader's no-wrap flags: 0x40000001 << 2 marked
 * nuw still wraps to 4, and the access goes there. */
TEST(LowerAddressCheckedOffsets, NoWrapFlagsDoNotMoveACheckedAccess)
{
   const uint64_t p = 0x0000123400000000ull;
   const struct access load = {32, 1, LOAD};
   for (const bool *o : option_sets) {
      for (bool shl : {true, false}) {
         auto build = [&](nir_builder *b, nir_def *x) {
            nir_def *v = shl ? nir_ishl_imm(b, x, 2)
                             : nir_imul(b, x, nir_imm_int(b, 4));
            nir_def_as_alu(v)->no_unsigned_wrap = true;
            nir_def_as_alu(v)->no_signed_wrap = true;
            return v;
         };
         struct result r = lower(build, load, o[0], o[1], true, p, 0x40000001u);
         ASSERT_TRUE(r.ok);
         EXPECT_EQ(r.address, p + 4) << "shl " << shl;
      }
   }
}

/* Where the index's range proves the product cannot wrap, the checked access
 * still takes the index itself at the stride's scale: no shift back. */
TEST(LowerAddressCheckedOffsets, ProvenIndicesStayFolded)
{
   for (const bool *o : option_sets) {
      for (uint32_t d : {4u, 8u, 16u}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "proven");
         nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *x =
            nir_iand_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4),
                         UINT32_MAX / d);
         nir_def *v = nir_load_global(
            &b, 1, 32, nir_iadd(&b, p, nir_u2u64(&b, nir_amul_imm(&b, x, d))),
            .align_mul = 4);
         nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                          .align_mul = 4);
         agx_nir_lower_address(b.shader, o[0], o[1], true);

         bool found = false;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(instr)->intrinsic !=
                      nir_intrinsic_load_agx)
                  continue;
               nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
               EXPECT_EQ(ld->src[1].ssa, x) << "d " << d;
               EXPECT_EQ(2 + (nir_intrinsic_base(ld) & 7), util_logbase2(d));
               EXPECT_FALSE(nir_intrinsic_sign_extend(ld));
               found = true;
            }
         }
         EXPECT_TRUE(found);
         ralloc_free(b.shader);
      }
   }
}

/* Where the loop guard proves `i + c <= UINT32_MAX`, zero-extended AGX3B
 * loads fold `c` into the signed 16-bit byte offset without sign-extending
 * `i`; offsets that could wrap (or negative signed IV starts) stay unfolded. */
TEST(LowerAddressCheckedOffsets, ZeroExtendedByteOffsetGuardProof)
{
   auto run_u32_loop = [](uint32_t c, bool checked) -> int16_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zext-u32-guard");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *n = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *limit = nir_bcsel(&b, nir_uge(&b, n, nir_imm_int(&b, 224)),
                                 nir_iadd_imm(&b, n, -224), nir_imm_int(&b, 0));

      nir_variable *iv_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
      nir_variable *sum_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
      nir_store_var(&b, iv_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, sum_var, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *iv = nir_load_var(&b, iv_var);
      nir_break_if(&b, nir_uge(&b, iv, limit));
      nir_def *idx = nir_iadd_imm(&b, iv, c);
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 3));
      nir_def *v = nir_load_global(&b, 2, 32, addr, .align_mul = 8);
      nir_store_var(&b, sum_var,
                    nir_iadd(&b, nir_load_var(&b, sum_var), nir_channel(&b, v, 0)),
                    1);
      nir_store_var(&b, iv_var, nir_iadd_imm(&b, iv, 256), 1);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_load_var(&b, sum_var), out, .align_mul = 4);
      nir_lower_vars_to_ssa(b.shader);
      agx_nir_lower_address(b.shader, true, true, checked);

      int16_t folded = 0;
      bool found = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_agx)
               continue;
            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
            EXPECT_FALSE(nir_intrinsic_sign_extend(ld));
            folded = (int16_t)(nir_intrinsic_base(ld) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            found = true;
         }
      }
      EXPECT_TRUE(found);
      ralloc_free(b.shader);
      return folded;
   };

   /* max(iv) <= UINT32_MAX - 225, so +224 (+1792B) cannot wrap 32-bit unsigned. */
   EXPECT_EQ(run_u32_loop(224u, false), 1792);
   /* Exact boundary: +226 can wrap when n == UINT32_MAX and iv == UINT32_MAX - 225. */
   EXPECT_EQ(run_u32_loop(226u, false), 0);
   /* Checked offsets keep constant byte-offset folding disabled. */
   EXPECT_EQ(run_u32_loop(224u, true), 0);

   auto run_s32_loop = [](int32_t init_val, int32_t step_val, uint32_t c) -> int16_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zext-s32-guard");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *n = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *limit =
         nir_bcsel(&b, nir_ige(&b, n, nir_imm_int(&b, INT32_MIN + 16)),
                   nir_iadd_imm(&b, n, -16), nir_imm_int(&b, INT32_MIN));

      nir_variable *iv_var =
         nir_local_variable_create(b.impl, glsl_int_type(), "iv");
      nir_variable *sum_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
      nir_store_var(&b, iv_var, nir_imm_int(&b, init_val), 1);
      nir_store_var(&b, sum_var, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *iv = nir_load_var(&b, iv_var);
      nir_break_if(&b, nir_ige(&b, iv, limit));
      nir_def *idx = nir_iadd_imm(&b, iv, c);
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
      nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_store_var(&b, sum_var, nir_iadd(&b, nir_load_var(&b, sum_var), v), 1);
      nir_store_var(&b, iv_var, nir_iadd_imm(&b, iv, step_val), 1);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_load_var(&b, sum_var), out, .align_mul = 4);
      nir_lower_vars_to_ssa(b.shader);
      agx_nir_lower_address(b.shader, true, true, false);

      int16_t folded = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_agx)
               continue;
            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
            EXPECT_FALSE(nir_intrinsic_sign_extend(ld));
            folded = (int16_t)(nir_intrinsic_base(ld) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         }
      }
      ralloc_free(b.shader);
      return folded;
   };

   /* Positive: 0 <= iv <= INT32_MAX - 17, step 4 cannot wrap negative, +16 folds. */
   EXPECT_EQ(run_s32_loop(0, 4, 16u), 64);
   /* Negative control: negative init can wrap u32 on +16. */
   EXPECT_EQ(run_s32_loop(-4, 4, 16u), 0);
   /* Negative control: step 32 can wrap INT32_MAX to negative on next iteration. */
   EXPECT_EQ(run_s32_loop(0, 32, 16u), 0);
}

TEST(LowerAddressCheckedOffsets, UnsupportedExitConditionGivesNoProof)
{
   /* The loop exit proves `iv + 224` cannot wrap only when it is a recognized
    * comparison. An exit on an unsupported unary op (fisfinite) proves
    * nothing, so the constant byte offset must not fold. */
   for (bool unary : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unary-exit");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *n = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *limit = nir_bcsel(&b, nir_uge(&b, n, nir_imm_int(&b, 224)),
                                 nir_iadd_imm(&b, n, -224), nir_imm_int(&b, 0));

      nir_variable *iv_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
      nir_variable *sum_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
      nir_store_var(&b, iv_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, sum_var, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *iv = nir_load_var(&b, iv_var);
      nir_break_if(&b, unary ? nir_fisfinite(&b, nir_ixor(&b, iv, n))
                             : nir_uge(&b, iv, limit));
      nir_def *idx = nir_iadd_imm(&b, iv, 224);
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 3));
      nir_def *v = nir_load_global(&b, 2, 32, addr, .align_mul = 8);
      nir_store_var(&b, sum_var,
                    nir_iadd(&b, nir_load_var(&b, sum_var), nir_channel(&b, v, 0)),
                    1);
      nir_store_var(&b, iv_var, nir_iadd_imm(&b, iv, 256), 1);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_load_var(&b, sum_var), out, .align_mul = 4);
      nir_lower_vars_to_ssa(b.shader);
      agx_nir_lower_address(b.shader, true, true, false);
      nir_validate_shader(b.shader, "unary-exit");

      int16_t folded = 0;
      bool found = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_agx)
               continue;
            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
            folded = (int16_t)(nir_intrinsic_base(ld) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            found = true;
         }
      }
      EXPECT_TRUE(found) << "unary=" << unary;
      EXPECT_EQ(folded, unary ? 0 : 1792) << "unary=" << unary;
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressCheckedOffsets, OuterConstantOffsetFoldsAndChecksRange)
{
   const uint64_t p_val = 0x0000123400000000ull;
   const uint32_t x_val = 7u;
   const struct access load4 = {32, 4, LOAD};

   /* Reassociated ((p + u2u64(x << 4)) + c) folds c into the hardware byte
    * offset when byte_offsets is enabled, and preserves the exact address
    * across all option combinations. */
   for (int64_t outer_c : {16, 48, -16}) {
      for (const bool *o : option_sets) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "outer-const");
         nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *idx = nir_iand_imm(&b, x, 0xfff);
         /* (p + (u2u64(idx) << 4)) fuses to ulea_agx(p, idx, 4), leaving the
          * outer + outer_c add to be peeled by agx_nir_lower_address(). */
         nir_def *inner =
            nir_iadd(&b, p, nir_ishl_imm(&b, nir_u2u64(&b, idx), 4));
         nir_def *addr = nir_iadd_imm(&b, inner, outer_c);
         nir_def *v = nir_load_global_constant(&b, 4, 32, addr, .align_mul = 16);
         nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                          .align_mul = 16);
         agx_nir_lower_address(b.shader, o[0], o[1], false);
         nir_validate_shader(b.shader, "outer-const");

         nir_intrinsic_instr *ld = NULL;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_constant_agx)
                  ld = nir_instr_as_intrinsic(instr);
            }
         }
         ASSERT_NE(ld, nullptr);
         if (o[1]) {
            const int16_t bo = (int16_t)(nir_intrinsic_base(ld) >>
                                         AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            EXPECT_EQ(bo, (int16_t)outer_c);
            EXPECT_EQ(ld->src[0].ssa, p);
         }

         b.cursor = nir_before_impl(b.impl);
         nir_def_rewrite_uses(p, nir_imm_int64(&b, p_val));
         nir_def_rewrite_uses(x, nir_imm_int(&b, x_val));
         nir_opt_constant_folding(b.shader);
         ASSERT_TRUE(nir_src_is_const(ld->src[0]));
         ASSERT_TRUE(nir_src_is_const(ld->src[1]));
         EXPECT_EQ(lowered_address(ld, 0, load4),
                   p_val + ((uint64_t)x_val << 4) + (uint64_t)outer_c);
         ralloc_free(b.shader);
      }
   }

   /* Combined inner + outer byte offset exceeding INT16_MAX must not wrap into
    * a negative int16_t byte offset; it must fall back and keep exact address. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "outer-const-overflow");
      nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *idx = nir_iadd_imm(&b, nir_iand_imm(&b, x, 0xfff), 2047);
      nir_def *inner =
         nir_iadd(&b, p, nir_ishl_imm(&b, nir_u2u64(&b, idx), 4));
      nir_def *addr = nir_iadd_imm(&b, inner, 32);
      nir_def *v = nir_load_global_constant(&b, 4, 32, addr, .align_mul = 16);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 16);
      agx_nir_lower_address(b.shader, true, true, false);
      nir_validate_shader(b.shader, "outer-const-overflow");

      nir_intrinsic_instr *ld = NULL;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx)
               ld = nir_instr_as_intrinsic(instr);
         }
      }
      ASSERT_NE(ld, nullptr);
      const int16_t bo = (int16_t)(nir_intrinsic_base(ld) >>
                                   AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
      EXPECT_EQ(bo, 0);

      b.cursor = nir_before_impl(b.impl);
      nir_def_rewrite_uses(p, nir_imm_int64(&b, p_val));
      nir_def_rewrite_uses(x, nir_imm_int(&b, x_val));
      nir_opt_constant_folding(b.shader);
      ASSERT_TRUE(nir_src_is_const(ld->src[0]));
      ASSERT_TRUE(nir_src_is_const(ld->src[1]));
      EXPECT_EQ(lowered_address(ld, 0, load4),
                p_val + ((uint64_t)(x_val + 2047u) << 4) + 32u);
      ralloc_free(b.shader);
   }

   /* Signed-index 32-bit wraparound with checked_offsets=true must not be lost
    * by outer constant peeling: (p + sext32(INT32_MAX + 1)) + 16 addresses
    * p - 2^31 + 16. */
   {
      const struct access load1 = {8, 1, LOAD};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "outer-const-signed-wrap");
      nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *inner =
         nir_iadd(&b, p, nir_i2i64(&b, nir_iadd_imm(&b, x, 1)));
      nir_def *addr = nir_iadd_imm(&b, inner, 16);
      nir_def *v = nir_load_global(&b, 1, 8, addr, .align_mul = 1);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 1);
      agx_nir_lower_address(b.shader, true, true, true);
      nir_validate_shader(b.shader, "outer-const-signed-wrap");

      nir_intrinsic_instr *ld = NULL;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_agx)
               ld = nir_instr_as_intrinsic(instr);
         }
      }
      ASSERT_NE(ld, nullptr);
      b.cursor = nir_before_impl(b.impl);
      nir_def_rewrite_uses(p, nir_imm_int64(&b, p_val));
      nir_def_rewrite_uses(x, nir_imm_int(&b, (uint32_t)INT32_MAX));
      nir_opt_constant_folding(b.shader);
      ASSERT_TRUE(nir_src_is_const(ld->src[0]));
      ASSERT_TRUE(nir_src_is_const(ld->src[1]));
      EXPECT_EQ(lowered_address(ld, 0, load1),
                p_val + (uint64_t)(int64_t)INT32_MIN + 16u);
      ralloc_free(b.shader);
   }

   /* Direct signed-index iadd.nsw with checked_offsets=true must also preserve
    * 32-bit wraparound at INT32_MAX + 1 rather than trusting no_signed_wrap. */
   {
      const struct access load1 = {8, 1, LOAD};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "direct-signed-nsw-wrap");
      nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *sum = nir_iadd_imm(&b, x, 1);
      nir_def_as_alu(sum)->no_signed_wrap = true;
      nir_def *addr = nir_iadd(&b, p, nir_i2i64(&b, sum));
      nir_def *v = nir_load_global(&b, 1, 8, addr, .align_mul = 1);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 1);
      agx_nir_lower_address(b.shader, true, true, true);
      nir_validate_shader(b.shader, "direct-signed-nsw-wrap");

      nir_intrinsic_instr *ld = NULL;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_agx)
               ld = nir_instr_as_intrinsic(instr);
         }
      }
      ASSERT_NE(ld, nullptr);
      b.cursor = nir_before_impl(b.impl);
      nir_def_rewrite_uses(p, nir_imm_int64(&b, p_val));
      nir_def_rewrite_uses(x, nir_imm_int(&b, (uint32_t)INT32_MAX));
      nir_opt_constant_folding(b.shader);
      ASSERT_TRUE(nir_src_is_const(ld->src[0]));
      ASSERT_TRUE(nir_src_is_const(ld->src[1]));
      EXPECT_EQ(lowered_address(ld, 0, load1),
                p_val + (uint64_t)(int64_t)INT32_MIN);
      ralloc_free(b.shader);
   }

   /* A 64-bit inner constant whose low 32 bits are zero must not trigger
    * 32-bit ctz(0) UB when paired with an outer constant offset. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "outer-const-hi64");
      nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *inner = nir_iadd_imm(&b, p, INT64_C(0x100000000));
      nir_def *addr = nir_iadd_imm(&b, inner, 16);
      nir_def *v = nir_load_global_constant(&b, 4, 32, addr, .align_mul = 16);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                       .align_mul = 16);
      agx_nir_lower_address(b.shader, true, true, false);
      nir_validate_shader(b.shader, "outer-const-hi64");

      nir_intrinsic_instr *ld = NULL;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx)
               ld = nir_instr_as_intrinsic(instr);
         }
      }
      ASSERT_NE(ld, nullptr);
      b.cursor = nir_before_impl(b.impl);
      nir_def_rewrite_uses(p, nir_imm_int64(&b, p_val));
      nir_opt_constant_folding(b.shader);
      ASSERT_TRUE(nir_src_is_const(ld->src[0]));
      ASSERT_TRUE(nir_src_is_const(ld->src[1]));
      EXPECT_EQ(lowered_address(ld, 0, load4),
                p_val + UINT64_C(0x100000010));
      ralloc_free(b.shader);
   }
}

static nir_intrinsic_instr *
find_load(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx)
            return nir_instr_as_intrinsic(instr);
      }
   }
   return NULL;
}

static unsigned
count_alu64(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->def.bit_size == 64;
      }
   }
   return n;
}

/* A constant outside a 64-bit sum that is no indexed address (p + q), or
 * outside an index whose own constant leaves no room for it in the byte
 * offset, is still the constant index of the access. The base must not add it
 * in 64-bit ALU. */
TEST(LowerAddressCheckedOffsets, OuterConstantFoldsWithoutIndexedSum)
{
   const uint64_t p_val = 0x0000123400000000ull;
   const uint64_t q_val = 0x0000000700000010ull;
   const uint32_t x_val = 7u;
   const struct access load4 = {32, 4, LOAD};

   enum { SUM64, SHIFTED64, STRIDE48, NO_ROOM };
   const struct {
      int kind;
      unsigned alu64; /* what the sum inside the constant costs */
      int32_t c;
      uint64_t inner; /* its value */
   } cases[] = {
      {SUM64, 1, 16, p_val + q_val},
      {SUM64, 1, -16, p_val + q_val},
      {SHIFTED64, 2, 16, p_val + (q_val << 4)},
      {STRIDE48, 3, 16, p_val + (uint64_t)x_val * 48},
      {NO_ROOM, 3, 32, p_val + ((uint64_t)(x_val + 2047) << 4)},
   };

   for (const auto &t : cases) {
      for (const bool *o : option_sets) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "outer-const-sum");
         nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
         const bool wide = t.kind == SUM64 || t.kind == SHIFTED64;
         nir_def *x = nir_load_preamble(&b, 1, wide ? 64 : 32, .base = 4);
         nir_def *i = x;
         if (t.kind == SHIFTED64) {
            i = nir_ishl_imm(&b, x, 4);
         } else if (t.kind == STRIDE48) {
            i = nir_imul_imm(&b, nir_u2u64(&b, x), 48);
         } else if (t.kind == NO_ROOM) {
            nir_def *idx = nir_iadd_imm(&b, nir_iand_imm(&b, x, 0xfff), 2047);
            i = nir_ishl_imm(&b, nir_u2u64(&b, idx), 4);
         }
         nir_def *addr = nir_iadd_imm(&b, nir_iadd(&b, p, i), t.c);
         nir_def *v = nir_load_global(&b, 4, 32, addr, .align_mul = 16);
         nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                          .align_mul = 16);
         agx_nir_lower_address(b.shader, o[0], o[1], false);
         nir_validate_shader(b.shader, "outer-const-sum");

         nir_intrinsic_instr *ld = find_load(b.shader);
         ASSERT_NE(ld, nullptr);
         EXPECT_EQ(count_alu64(b.shader), t.alu64)
            << "kind " << t.kind << " options " << o[0] << o[1];
         ASSERT_TRUE(nir_src_is_const(ld->src[1]));
         const unsigned mem_base = nir_intrinsic_base(ld);
         const int64_t imm =
            nir_src_as_int(ld->src[1]) * (INT64_C(1) << (2 + (mem_base & 7))) +
            (int16_t)(mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         EXPECT_EQ(imm, t.c)
            << "kind " << t.kind << " options " << o[0] << o[1];

         b.cursor = nir_before_impl(b.impl);
         nir_def_rewrite_uses(p, nir_imm_int64(&b, p_val));
         nir_def_rewrite_uses(
            x, wide ? nir_imm_int64(&b, q_val) : nir_imm_int(&b, x_val));
         nir_opt_constant_folding(b.shader);
         ASSERT_TRUE(nir_src_is_const(ld->src[0]));
         EXPECT_EQ(lowered_address(ld, 0, load4),
                   t.inner + (uint64_t)(int64_t)t.c);
         ralloc_free(b.shader);
      }
   }
}

/* sext(x + c) is sext(x) + c only if the 32-bit sum does not overflow. It may:
 * x + c can be unsigned arithmetic cast to int, and 0x7fffffff + 1 then reaches
 * the buffer from a pointer 2 GiB past it. So the constant is the byte offset
 * only where NoSignedWrap (without checked offsets) or the range of x says so,
 * and every other index keeps its 32-bit wraparound. */
TEST(LowerAddressCheckedOffsets, SignedIndexConstantNeedsNoWrapProof)
{
   const uint64_t buffer = 0x0000123400000000ull;

   enum { NONE, NSW, RANGE, RANGE_TOO_WIDE };
   for (unsigned scale : {0u, 2u}) {
      for (int32_t c : {1, 4, -4}) {
         for (int proof : {NONE, NSW, RANGE, RANGE_TOO_WIDE}) {
            for (bool checked : {false, true}) {
               const unsigned bits = 8u << scale;
               const struct access load = {bits, 1, LOAD};
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "signed-index");
               nir_def *p = nir_load_preamble(&b, 1, 64, .base = 0);
               nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
               nir_def *rest = x;
               if (proof == RANGE)
                  rest = nir_iand_imm(&b, x, INT32_MAX - MAX2(c, 0));
               else if (proof == RANGE_TOO_WIDE)
                  rest = nir_iand_imm(&b, x, c > 0 ? INT32_MAX : 0x80000003u);
               nir_def *sum = nir_iadd_imm(&b, rest, c);
               nir_def_as_alu(sum)->no_signed_wrap = proof == NSW;
               nir_def *addr =
                  nir_iadd(&b, p, nir_ishl_imm(&b, nir_i2i64(&b, sum), scale));
               nir_def *v = nir_load_global(&b, 1, bits, addr,
                                            .align_mul = bits / 8);
               nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                                .align_mul = bits / 8);
               agx_nir_lower_address(b.shader, true, true, checked);
               nir_validate_shader(b.shader, "signed-index");

               const bool folds = proof == RANGE || (proof == NSW && !checked);
               nir_intrinsic_instr *ld = find_load(b.shader);
               ASSERT_NE(ld, nullptr);
               EXPECT_TRUE(nir_intrinsic_sign_extend(ld));
               EXPECT_EQ(ld->src[0].ssa, p);
               EXPECT_EQ(ld->src[1].ssa, folds ? rest : sum)
                  << "proof " << proof << " checked " << checked << " c " << c;
               EXPECT_EQ((int16_t)(nir_intrinsic_base(ld) >>
                                   AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                         folds ? c * (1 << scale) : 0)
                  << "proof " << proof << " checked " << checked << " c " << c;

               /* x + c overflows; with a flag and no check that is undefined. */
               const uint32_t x_val = c > 0 ? INT32_MAX : 0x80000000u;
               if (proof != NSW || checked) {
                  uint32_t wrapped = x_val;
                  if (proof == RANGE)
                     wrapped &= INT32_MAX - MAX2(c, 0);
                  wrapped += (uint32_t)c;
                  const uint64_t p_val =
                     buffer - ((uint64_t)(int64_t)(int32_t)wrapped << scale);

                  b.cursor = nir_before_impl(b.impl);
                  nir_def_rewrite_uses(p, nir_imm_int64(&b, p_val));
                  nir_def_rewrite_uses(x, nir_imm_int(&b, x_val));
                  nir_opt_constant_folding(b.shader);
                  ASSERT_TRUE(nir_src_is_const(ld->src[0]));
                  ASSERT_TRUE(nir_src_is_const(ld->src[1]));
                  EXPECT_EQ(lowered_address(ld, 0, load), buffer)
                     << "proof " << proof << " checked " << checked << " c "
                     << c << " scale " << scale;
               }
               ralloc_free(b.shader);
            }
         }
      }
   }
}

TEST(LowerAddressCheckedOffsets, Agx3bByteScaleFoldKeepsZeroExtendPast2GiB)
{
   /* On AGX3B, storage bindings reach UINT32_MAX (4 GiB). Folding a constant
    * element addend into a byte-scale (scale == 0) access must keep the index
    * zero-extended so offsets >= 2 GiB (e.g. x = 63161284, stride 34, member 5
    * -> byte 2,147,483,729) do not wrap 4 GiB low, and must only fold when the
    * element addend provably does not wrap 32-bit unsigned. */
   for (bool shifted : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-byte-zext");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *idx = shifted ? nir_ushr_imm(&b, y, 5) : y;
      nir_def *off =
         nir_iadd_imm(&b, nir_amul(&b, nir_iadd_imm(&b, idx, 2), nir_imm_int(&b, 34)), 5);
      nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, off));
      nir_def *v = nir_load_global(&b, 1, 8, addr, .align_mul = 1);
      nir_store_global(&b, nir_u2u32(&b, v), out, .align_mul = 4);

      agx_nir_lower_address_ex(b.shader, true, true, false, true);
      nir_validate_shader(b.shader, "agx3b-byte-zext");

      bool found = false;
      int16_t folded = 0;
      bool sext = true;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_agx)
               continue;
            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
            folded = (int16_t)(nir_intrinsic_base(ld) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            sext = nir_intrinsic_sign_extend(ld);
            found = true;
         }
      }
      EXPECT_TRUE(found) << "shifted=" << shifted;
      EXPECT_FALSE(sext) << "shifted=" << shifted;
      EXPECT_EQ(folded, shifted ? 73 : 5) << "shifted=" << shifted;
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressCheckedOffsets, Agx3bScale1NegativeAddendPast2GiB)
{
   /* On AGX3B (4 GiB bindings), a 16-bit load at element scale (scale == 1)
    * using zero-extended amul(i - 1, 3) has valid element indices up to
    * 2^31 - 1 (e.g. i = 715827883 -> (i - 1) * 3 = 2147483646 -> byte
    * 4294967292). Folding c = -1 with sign_extend = true would turn i * 3 =
    * 0x80000001 negative and address 8 GiB too low, so c < 0 must not fold
    * at scale == 1 under full_u32_range, while c > 0 stays exact. */
   const uint64_t p = 0x0000123400000000ull;
   for (int32_t k : {-1, 1}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-scale1");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *i = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *elem = nir_amul(&b, nir_iadd_imm(&b, i, k), nir_imm_int(&b, 3));
      nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, elem), 1));
      nir_def *v = nir_load_global(&b, 1, 16, addr, .align_mul = 2);
      nir_store_global(&b, nir_u2u32(&b, v), out, .align_mul = 4);

      agx_nir_lower_address_ex(b.shader, true, true, false, true);
      nir_validate_shader(b.shader, "agx3b-scale1");

      nir_intrinsic_instr *ld = nullptr;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_agx)
               ld = nir_instr_as_intrinsic(instr);
         }
      }
      ASSERT_NE(ld, nullptr) << "k=" << k;
      int16_t folded =
         (int16_t)(nir_intrinsic_base(ld) >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
      bool sext = nir_intrinsic_sign_extend(ld);
      if (k < 0) {
         EXPECT_EQ(folded, 0);
         EXPECT_FALSE(sext);
      } else {
         EXPECT_EQ(folded, 6);
         EXPECT_TRUE(sext);
      }
      const uint32_t x = k < 0 ? 715827883u : 715827881u;
      b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
      nir_def_rewrite_uses(base, nir_imm_int64(&b, p));
      nir_def_rewrite_uses(i, nir_imm_int(&b, x));
      nir_opt_constant_folding(b.shader);
      ASSERT_TRUE(nir_src_is_const(ld->src[0]) && nir_src_is_const(ld->src[1]))
         << "k=" << k;
      const struct access acc = {16, 1, LOAD};
      EXPECT_EQ(lowered_address(ld, 0, acc), p + 4294967292ull) << "k=" << k;
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressCheckedOffsets, ShiftedIndexBindingRangeBound)
{
   /* Stride 18 at shift 5 spans 2^27 * 18 = 2.25 GiB across a wrap: safe under
    * M5's 2^31 binding limit, unsafe under AGX3B's 2^32 limit. Stride 34 at
    * shift 5 spans 4.25 GiB: safe under both. */
   struct {
      uint32_t stride;
      uint64_t range;
      bool expect;
   } cases[] = {
      {18, UINT64_C(1) << 31, true},
      {18, UINT64_C(1) << 32, false},
      {34, UINT64_C(1) << 32, true},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shifted-range");
      nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
         .align_mul = 16);
      nir_def *base =
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                nir_channel(&b, desc, 1));
      nir_def *s0 = nir_ushr_imm(&b, y, 5);
      nir_def *s1 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, 64), 5);
      nir_def *a0 = nir_iadd(
         &b, base,
         nir_u2u64(&b, nir_iadd_imm(&b, nir_amul(&b, s0, nir_imm_int(&b, tc.stride)), 5)));
      nir_def *a1 = nir_iadd(
         &b, base,
         nir_u2u64(&b, nir_iadd_imm(&b, nir_amul(&b, s1, nir_imm_int(&b, tc.stride)), 5)));
      nir_def *v0 = nir_load_global(&b, 1, 8, a0, .align_mul = 1);
      nir_def *v1 = nir_load_global(&b, 1, 8, a1, .align_mul = 1);
      nir_store_global(&b, nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1)),
                       out, .align_mul = 4);

      bool progress = agx_nir_opt_shifted_index(b.shader, tc.range);
      nir_validate_shader(b.shader, "shifted-range");
      EXPECT_EQ(progress, tc.expect)
         << "stride=" << tc.stride << " range=" << tc.range;
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressCheckedOffsets, ShiftedIndexRefusesDynamicAndWrappingOuterOffsets)
{
   /* Sibling byte offsets outside amul() can cancel the 32-bit wrap across
    * (y + 0) >> 5 and (y + 64) >> 5: at y = 0xffffffc0, s0 * 18 = 0x8fffffdc
    * and s1 * 18 = 0, so adding 0x70000024 puts access 0 at byte 0 while
    * access 1 is at byte 0 (or 0x70000024 < 2^31) — both in bounds. */
   enum outer_kind {
      OUTER_DYNAMIC,
      OUTER_WRAPPING_CONST_ONE,
      OUTER_WRAPPING_CONST_BOTH,
      OUTER_SMALL_FIELD_DIFF,
   };
   struct {
      outer_kind kind;
      bool expect;
   } cases[] = {
      {OUTER_DYNAMIC, false},
      {OUTER_WRAPPING_CONST_ONE, false},
      {OUTER_WRAPPING_CONST_BOTH, false},
      {OUTER_SMALL_FIELD_DIFF, true},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shifted-outer");
      nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *dyn_off = nir_load_preamble(&b, 1, 32, .base = 10);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
         .align_mul = 16);
      nir_def *base =
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                nir_channel(&b, desc, 1));
      nir_def *s0 = nir_ushr_imm(&b, y, 5);
      nir_def *s1 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, 64), 5);
      nir_def *m0 = nir_amul(&b, s0, nir_imm_int(&b, 18));
      nir_def *m1 = nir_amul(&b, s1, nir_imm_int(&b, 18));

      nir_def *off0 = m0;
      nir_def *off1 = m1;
      switch (tc.kind) {
      case OUTER_DYNAMIC:
         off0 = nir_iadd(&b, dyn_off, m0);
         break;
      case OUTER_WRAPPING_CONST_ONE:
         off0 = nir_iadd_imm(&b, m0, 0x70000024);
         break;
      case OUTER_WRAPPING_CONST_BOTH:
         off0 = nir_iadd_imm(&b, m0, 0x70000024);
         off1 = nir_iadd_imm(&b, m1, 0x70000024);
         break;
      case OUTER_SMALL_FIELD_DIFF:
         off1 = nir_iadd_imm(&b, m1, 4);
         break;
      }

      nir_def *v0 =
         nir_load_global(&b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                         .align_mul = 1);
      nir_def *v1 =
         nir_load_global(&b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, off1)),
                         .align_mul = 1);
      nir_store_global(&b, nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1)),
                       out, .align_mul = 4);

      bool progress = agx_nir_opt_shifted_index(b.shader, UINT64_C(1) << 31);
      nir_validate_shader(b.shader, "shifted-outer");
      EXPECT_EQ(progress, tc.expect) << "kind=" << tc.kind;
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressCheckedOffsets, ShiftedIndexOuterOffsetExactMaxProductBound)
{
   /* Verify the exact upper-product wrap bound m_hi + max_outer < 2^32:
    * 1) rest == 0, stride = 1023, s = 10, d = 64512 (step = 63):
    *    max_m = ((1 << 22) - 1) * 1023 = 0xffbffc01, headroom = 0x4003ff.
    *    outer_const = 0x4003ff wraps at y = 0xffffffff (must reject), while
    *    0x4003fe cannot wrap (must accept).
    * 2) rest != 0, stride = 18, s = 5, d = 64 (step = 2):
    *    max_m = floor((2^32 - 1) / 18) * 18 = 0xfffffffc, headroom = 4 < 18.
    *    outer_const = 4 or 100 wraps (must reject), while 3 cannot wrap
    *    (must accept).
    * 3) apart >= 2^32 (stride = 34, s = 5, d = 64): no wrap is possible under
    *    non-overflowing 32-bit amul, so outer_const >= stride still optimizes. */
   struct {
      bool has_rest;
      uint32_t stride;
      unsigned shift;
      uint32_t delta;
      uint32_t outer_const;
      uint64_t range;
      bool expect;
   } cases[] = {
      {false, 1023, 10, 64512, 0x4003ff, UINT64_C(1) << 31, false},
      {false, 1023, 10, 64512, 0x4003fe, UINT64_C(1) << 31, true},
      {true, 18, 5, 64, 4, UINT64_C(1) << 31, false},
      {true, 18, 5, 64, 100, UINT64_C(1) << 31, false},
      {true, 18, 5, 64, 3, UINT64_C(1) << 31, true},
      {false, 34, 5, 64, 64, UINT64_C(1) << 32, true},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shifted-max-m");
      nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *rest = nir_load_preamble(&b, 1, 32, .base = 10);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
         .align_mul = 16);
      nir_def *base =
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                nir_channel(&b, desc, 1));
      nir_def *s0 = nir_ushr_imm(&b, y, tc.shift);
      nir_def *s1 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, tc.delta), tc.shift);
      nir_def *i0 = tc.has_rest ? nir_iadd(&b, rest, s0) : s0;
      nir_def *i1 = tc.has_rest ? nir_iadd(&b, rest, s1) : s1;
      nir_def *off0 =
         nir_iadd_imm(&b, nir_amul(&b, i0, nir_imm_int(&b, tc.stride)),
                      tc.outer_const);
      nir_def *off1 =
         nir_iadd_imm(&b, nir_amul(&b, i1, nir_imm_int(&b, tc.stride)),
                      tc.outer_const);
      nir_def *v0 =
         nir_load_global(&b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                         .align_mul = 1);
      nir_def *v1 =
         nir_load_global(&b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, off1)),
                         .align_mul = 1);
      nir_store_global(&b, nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1)),
                       out, .align_mul = 4);

      bool progress = agx_nir_opt_shifted_index(b.shader, tc.range);
      nir_validate_shader(b.shader, "shifted-max-m");
      EXPECT_EQ(progress, tc.expect)
         << "has_rest=" << tc.has_rest << " stride=" << tc.stride
         << " outer=" << tc.outer_const;
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressCheckedOffsets, ShiftedIndexChainedRewriteEliminatesMiddleShift)
{
   /* Rewriting s1 -> s0 + 2 in group r0 must update later candidates sharing
    * s1 (in group r1) so s2 rewrites to s0 + 4 instead of resurrecting s1. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shifted-chain");
   nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *r0 = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *r1 = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *desc = nir_load_global_constant(
      &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
      .align_mul = 16);
   nir_def *base =
      nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                             nir_channel(&b, desc, 1));
   nir_def *s0 = nir_ushr_imm(&b, y, 5);
   nir_def *s1 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, 64), 5);
   nir_def *s2 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, 128), 5);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r0, s0), nir_imm_int(&b, 18))));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r0, s1), nir_imm_int(&b, 18))));
   nir_def *a2 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r1, s1), nir_imm_int(&b, 18))));
   nir_def *a3 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r1, s2), nir_imm_int(&b, 18))));

   nir_def *v0 = nir_load_global(&b, 1, 8, a0, .align_mul = 1);
   nir_def *v1 = nir_load_global(&b, 1, 8, a1, .align_mul = 1);
   nir_def *v2 = nir_load_global(&b, 1, 8, a2, .align_mul = 1);
   nir_def *v3 = nir_load_global(&b, 1, 8, a3, .align_mul = 1);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1)),
                           nir_iadd(&b, nir_u2u32(&b, v2), nir_u2u32(&b, v3)));
   nir_store_global(&b, sum, out, .align_mul = 4);

   ASSERT_TRUE(agx_nir_opt_shifted_index(b.shader, UINT64_C(1) << 31));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "shifted-chain");

   unsigned ushr_count = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ushr)
            ushr_count++;
      }
   }
   EXPECT_EQ(ushr_count, 1u);

   /* Verify the rewritten addresses evaluate identically for a concrete input. */
   b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
   nir_def_rewrite_uses(y, nir_imm_int(&b, 1024));
   nir_def_rewrite_uses(r0, nir_imm_int(&b, 10));
   nir_def_rewrite_uses(r1, nir_imm_int(&b, 20));
   nir_def_rewrite_uses(base, nir_imm_int64(&b, 0x100000));
   nir_opt_constant_folding(b.shader);
   const uint64_t expected_addrs[4] = {
      0x100000 + (10 + 32) * 18,
      0x100000 + (10 + 34) * 18,
      0x100000 + (20 + 34) * 18,
      0x100000 + (20 + 36) * 18,
   };
   unsigned idx = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_global)
            continue;
         ASSERT_LT(idx, 4u);
         ASSERT_TRUE(nir_src_is_const(intr->src[0]));
         EXPECT_EQ(nir_src_as_uint(intr->src[0]), expected_addrs[idx])
            << "load " << idx;
         idx++;
      }
   }
   EXPECT_EQ(idx, 4u);
   ralloc_free(b.shader);
}

TEST(LowerAddressCheckedOffsets, ShiftedIndexChainedRewriteKeepsTrueDeltaBound)
{
   /* s0 = y >> 14, s1 = (y + 49152) >> 14, s2 = (y - 16384) >> 14.
    * Group r0 rewrites s1 -> s0 + 3. Group r1 accesses s1 and s2, whose true
    * delta is -65536 (-0x10000, outside (-0x10000, 0x10000)), so s2 must NOT
    * be rewritten as if group r1 had constant 0 instead of 49152. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shifted-delta-bound");
   nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *r0 = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *r1 = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *desc = nir_load_global_constant(
      &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
      .align_mul = 16);
   nir_def *base =
      nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                             nir_channel(&b, desc, 1));
   nir_def *s0 = nir_ushr_imm(&b, y, 14);
   nir_def *s1 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, 49152), 14);
   nir_def *s2 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, -16384), 14);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r0, s0), nir_imm_int(&b, 8196))));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r0, s1), nir_imm_int(&b, 8196))));
   nir_def *a2 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r1, s1), nir_imm_int(&b, 8196))));
   nir_def *a3 = nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, nir_iadd(&b, r1, s2), nir_imm_int(&b, 8196))));

   nir_def *v0 = nir_load_global(&b, 1, 8, a0, .align_mul = 1);
   nir_def *v2 = nir_load_global(&b, 1, 8, a2, .align_mul = 1);
   nir_def *v1 = nir_load_global(&b, 1, 8, a1, .align_mul = 1);
   nir_def *v3 = nir_load_global(&b, 1, 8, a3, .align_mul = 1);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1)),
                           nir_iadd(&b, nir_u2u32(&b, v2), nir_u2u32(&b, v3)));
   nir_store_global(&b, sum, out, .align_mul = 4);

   ASSERT_TRUE(agx_nir_opt_shifted_index(b.shader, UINT64_C(1) << 31));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "shifted-delta-bound");

   unsigned ushr_count = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ushr)
            ushr_count++;
      }
   }
   /* s0 and s2 must remain; only s1 is eliminated. */
   EXPECT_EQ(ushr_count, 2u);
   ralloc_free(b.shader);
}

TEST(LowerAddressCheckedOffsets, ShiftedIndexShift31AndNegativeDelta)
{
   /* Shift 31 must not invoke signed 1 << 31 UB, and negative delta must
    * compute the exact unsigned-shifted negative step. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shifted-s31");
      nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
         .align_mul = 16);
      nir_def *base =
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                nir_channel(&b, desc, 1));
      nir_def *s0 = nir_ushr_imm(&b, y, 31);
      nir_def *s1 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, 1), 31);
      nir_def *v0 = nir_load_global(
         &b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, s0, nir_imm_int(&b, 16)))),
         .align_mul = 1);
      nir_def *v1 = nir_load_global(
         &b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, s1, nir_imm_int(&b, 16)))),
         .align_mul = 1);
      nir_store_global(&b, nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1)),
                       out, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_shifted_index(b.shader, UINT64_C(1) << 31));
      nir_validate_shader(b.shader, "shifted-s31");
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shifted-neg");
      nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
         .align_mul = 16);
      nir_def *base =
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                nir_channel(&b, desc, 1));
      nir_def *s0 = nir_ushr_imm(&b, nir_iadd_imm(&b, y, 64), 5);
      nir_def *s1 = nir_ushr_imm(&b, y, 5);
      nir_def *v0 = nir_load_global(
         &b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, s0, nir_imm_int(&b, 18)))),
         .align_mul = 1);
      nir_def *v1 = nir_load_global(
         &b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, nir_amul(&b, s1, nir_imm_int(&b, 18)))),
         .align_mul = 1);
      nir_store_global(&b, nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1)),
                       out, .align_mul = 4);

      ASSERT_TRUE(agx_nir_opt_shifted_index(b.shader, UINT64_C(1) << 31));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "shifted-neg");

      b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
      nir_def_rewrite_uses(y, nir_imm_int(&b, 1024));
      nir_def_rewrite_uses(base, nir_imm_int64(&b, 0x200000));
      nir_opt_constant_folding(b.shader);
      const uint64_t expected[2] = {0x200000 + 34 * 18, 0x200000 + 32 * 18};
      unsigned idx = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global)
               continue;
            ASSERT_LT(idx, 2u);
            ASSERT_TRUE(nir_src_is_const(intr->src[0]));
            EXPECT_EQ(nir_src_as_uint(intr->src[0]), expected[idx]);
            idx++;
         }
      }
      EXPECT_EQ(idx, 2u);
      ralloc_free(b.shader);
   }
}

TEST(LowerAddressCheckedOffsets, TrailingZeroAndUshrElisionUnderCheckedOffsets)
{
   auto run_case = [&](unsigned shift, uint32_t addend, bool use_ushr,
                       bool use_ior) -> std::pair<uint32_t, int16_t> {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "checked-tz");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *aligned = nir_ishl_imm(&b, idx, shift);
      nir_def *off = use_ior ? nir_ior_imm(&b, aligned, addend)
                             : nir_iadd_imm(&b, aligned, addend);
      nir_def *addr;
      if (use_ushr) {
         nir_def *words = nir_ushr_imm(&b, off, 2);
         addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, words), 2));
      } else {
         addr = nir_iadd(&b, base, nir_u2u64(&b, off));
      }
      nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_store_global(&b, v, out, .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, true);
      nir_validate_shader(b.shader, "checked-tz");

      uint32_t flags = 0;
      int16_t boff = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_agx)
               continue;
            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
            EXPECT_FALSE(nir_intrinsic_sign_extend(ld));
            uint32_t mb = nir_intrinsic_base(ld);
            flags = mb & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK;
            boff = (int16_t)(mb >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         }
      }
      ralloc_free(b.shader);
      return {flags, boff};
   };

   /* Positive: 6 trailing zeros guarantee +16, |24, and ushr(+40, 2) cannot wrap. */
   auto r_iadd = run_case(6, 16, false, false);
   EXPECT_EQ(r_iadd.first, AGX_NIR_MEMORY_INDEX_BYTES);
   EXPECT_EQ(r_iadd.second, 16);

   auto r_ior = run_case(6, 24, false, true);
   EXPECT_EQ(r_ior.first, AGX_NIR_MEMORY_INDEX_BYTES);
   EXPECT_EQ(r_ior.second, 24);

   auto r_ushr = run_case(6, 40, true, false);
   EXPECT_EQ(r_ushr.first, AGX_NIR_MEMORY_INDEX_BYTES);
   EXPECT_EQ(r_ushr.second, 40);

   /* Negative control: only 2 trailing zeros, so +4 can wrap 0xfffffffc -> 0. */
   auto r_wrap = run_case(2, 4, false, false);
   EXPECT_EQ(r_wrap.first, AGX_NIR_MEMORY_INDEX_BYTES);
   EXPECT_EQ(r_wrap.second, 0);
}

TEST(LowerAddressCheckedOffsets, ShareNearbyMaskAndLateByteOffsetFold)
{
   /* 1. Nearby mask sharing: ushr(iadd(raw, 16), 2) shares `raw & ~3` with a
    * subsequent bounds check in the same block. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "nearby-mask");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *raw = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *words = nir_ushr_imm(&b, nir_iadd_imm(&b, raw, 16), 2);
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, words), 2));
      nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *masked = nir_iand_imm(&b, raw, ~3u);
      nir_def *res = nir_iadd(&b, v, masked);
      nir_store_global(&b, res, out, .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, true);
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "nearby-mask");

      bool saw_ushr = false;
      bool saw_byte_load = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_ushr)
               saw_ushr = true;
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_agx) {
               uint32_t mb = nir_intrinsic_base(nir_instr_as_intrinsic(instr));
               saw_byte_load = (mb & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
            }
         }
      }
      EXPECT_FALSE(saw_ushr);
      EXPECT_TRUE(saw_byte_load);
      ralloc_free(b.shader);
   }

   /* 2. Late byte-offset fold on already-lowered load_agx: folds (x << 6) + 40
    * under checked_offsets, refuses (x << 2) + 4. */
   for (unsigned shift : {6u, 2u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "late-fold");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      uint32_t addend = shift == 6u ? 40u : 4u;
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, idx, shift), addend);
      nir_def *v = nir_load_agx(&b, 1, 32, base, off,
                                .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                .format = PIPE_FORMAT_R32_UINT);
      nir_store_global(&b, v, out, .align_mul = 4);

      bool changed = agx_nir_fold_agx_byte_offsets(b.shader, true);
      nir_validate_shader(b.shader, "late-fold");
      EXPECT_EQ(changed, shift == 6u);
      nir_intrinsic_instr *ld = nir_def_as_intrinsic(v);
      int16_t boff = (int16_t)(nir_intrinsic_base(ld) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
      EXPECT_EQ(boff, shift == 6u ? 40 : 0);
      ralloc_free(b.shader);
   }

   /* 3. Sign-extended masked add at the 32-bit sign boundary (x = 0x1fffffff):
    * ((x << 2) + 4) & ~3u wraps to 0x80000000 (-2^31 when sign-extended), so
    * +4 must NOT be folded outside i2i64 under either checked or unchecked. */
   for (bool checked : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sext-sign-boundary");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *sum = nir_iadd_imm(&b, nir_ishl_imm(&b, x, 2), 4);
      nir_def *masked = nir_iand_imm(&b, sum, ~3u);
      nir_def *addr = nir_iadd(&b, base, nir_i2i64(&b, masked));
      nir_def *v = nir_load_global(&b, 1, 8, addr, .align_mul = 1);
      nir_store_global(&b, nir_u2u32(&b, v), out, .align_mul = 4);

      agx_nir_lower_address(b.shader, true, true, checked);
      nir_validate_shader(b.shader, "sext-sign-boundary");

      bool saw_load = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_agx)
               continue;
            saw_load = true;
            int16_t boff = (int16_t)(nir_intrinsic_base(intr) >>
                                     AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            EXPECT_EQ(boff, 0) << "checked=" << checked;
         }
      }
      EXPECT_TRUE(saw_load);
      ralloc_free(b.shader);
   }
}

} // namespace
