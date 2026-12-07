#include <cstdint>
#include <cstring>
#include <functional>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "asahi/isa/disasm.h"
#include "agx_nir.h"
}

static float
as_float(uint32_t u)
{
   float f;
   memcpy(&f, &u, 4);
   return f;
}

static uint32_t
as_uint(float f)
{
   uint32_t u;
   memcpy(&u, &f, 4);
   return u;
}

/* Evaluate a 32-bit scalar expression over the input, as bits. */
static uint32_t
evaluate(nir_scalar v, nir_def *input, uint32_t x)
{
   v = nir_scalar_chase_movs(v);
   if (v.def == input)
      return x;
   if (nir_scalar_is_const(v))
      return nir_scalar_as_uint(v);
   if (!nir_scalar_is_alu(v)) {
      ADD_FAILURE() << "unexpected instruction";
      return 0;
   }
   auto src = [&](unsigned i) {
      return evaluate(nir_scalar_chase_alu_src(v, i), input, x);
   };
   switch (nir_scalar_alu_op(v)) {
   case nir_op_iand: return src(0) & src(1);
   case nir_op_ior: return src(0) | src(1);
   case nir_op_ushr: return src(0) >> (src(1) & 31);
   case nir_op_u2u32: return src(0) & 0xffff; /* from the 16-bit input */
   case nir_op_ubitfield_extract:
      return (src(0) >> (src(1) & 31)) & ((1u << src(2)) - 1);
   case nir_op_ubfe: {
      const uint32_t width = src(2) & 31;
      return width ? (src(0) >> (src(1) & 31)) & ((1u << width) - 1) : 0;
   }
   case nir_op_u2f32: return as_uint((float)src(0));
   case nir_op_fadd: return as_uint(as_float(src(0)) + as_float(src(1)));
   case nir_op_fmul: return as_uint(as_float(src(0)) * as_float(src(1)));
   default: ADD_FAILURE() << "unexpected opcode"; return 0;
   }
}

static unsigned
count(nir_function_impl *impl, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == op;
      }
   }
   return n;
}

static unsigned
count(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s)
      n += count(impl, op);
   return n;
}

struct u2f_case {
   const char *name;
   std::function<nir_def *(nir_builder *, nir_def *)> build;
   std::function<float(uint32_t)> reference;
   bool lowered;
};

static void
check(const u2f_case &c, unsigned input_bits)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", c.name);
   nir_def *input = agx_test_load_preamble(&b, 1, input_bits, 0);
   nir_def *keep = nir_mov(&b, c.build(&b, input));
   EXPECT_EQ(agx_nir_lower_bitfield_u2f(b.shader, false), c.lowered) << c.name;
   if (c.lowered) {
      EXPECT_EQ(count(b.shader, nir_op_u2f32), 0u) << c.name;
   }
   nir_validate_shader(b.shader, c.name);

   nir_scalar out = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
   auto test = [&](uint32_t x) {
      if (input_bits == 16)
         x &= 0xffff;
      EXPECT_EQ(evaluate(out, input, x), as_uint(c.reference(x)))
         << c.name << " x=" << std::hex << x;
   };
   for (uint32_t x = 0; x < 0x10000; ++x)
      test(x);
   uint32_t r = 0x98762341;
   for (unsigned i = 0; i < 20000; ++i) {
      r ^= r << 13; r ^= r >> 17; r ^= r << 5;
      test(r);
   }
   ralloc_free(b.shader);
}

TEST(BitfieldU2F, ExactForQ4Nibbles)
{
   const u2f_case cases[] = {
      {"ubfe+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 4, 4)), -8.0);
       }, [](uint32_t x) { return (float)((x >> 4) & 15) - 8.0f; }, true},
      {"ubfe high field", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 15, 8)), 0.5);
       }, [](uint32_t x) { return (float)((x >> 15) & 255) + 0.5f; }, true},
      {"ubfe without add", [](nir_builder *b, nir_def *x) {
          return nir_fmul_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 8, 4)), 3.0);
       }, [](uint32_t x) { return (float)((x >> 8) & 15) * 3.0f; }, true},
      {"iand+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_iand_imm(b, x, 0xf)), -8.0);
       }, [](uint32_t x) { return (float)(x & 15) - 8.0f; }, true},
      {"iand without add", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_iand_imm(b, x, 0xf0));
       }, [](uint32_t x) { return (float)(x & 0xf0); }, true},
      {"wide mask stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_iand_imm(b, x, 0xffffff));
       }, [](uint32_t x) { return (float)(x & 0xffffff); }, false},
      {"field past the mantissa stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 16, 8));
       }, [](uint32_t x) { return (float)((x >> 16) & 255); }, false},
      {"inexact constant does not fold", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 0, 4)), 1e-10);
       }, [](uint32_t x) { return (float)(x & 15) + 1e-10f; }, true},
   };
   for (const u2f_case &c : cases)
      check(c, 32);
}

TEST(BitfieldU2F, ShiftOfAHalfIsAField)
{
   check({"ushr of u2u32", [](nir_builder *b, nir_def *x) {
             return nir_fadd_imm(b, nir_u2f32(b, nir_ushr_imm(b, nir_u2u32(b, x), 12)), -8.0);
          }, [](uint32_t x) { return (float)((x & 0xffff) >> 12) - 8.0f; }, true}, 16);
}

/* agx_nir_fuse_algebraic_late forms ubfe, which takes offset and width
 * modulo 32: a constant field below bit 23 is the same field. */
TEST(BitfieldU2F, FusedUbfeIsAField)
{
   const u2f_case cases[] = {
      {"ubfe+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 4), nir_imm_int(b, 4))), -8.0);
       }, [](uint32_t x) { return (float)((x >> 4) & 15) - 8.0f; }, true},
      {"ubfe offset modulo 32", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 36), nir_imm_int(b, 4)));
       }, [](uint32_t x) { return (float)((x >> 4) & 15); }, true},
      {"ubfe of width 0 stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 4), nir_imm_int(b, 0)));
       }, [](uint32_t x) { return 0.0f; }, false},
      {"ubfe past the mantissa stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 16), nir_imm_int(b, 8)));
       }, [](uint32_t x) { return (float)((x >> 16) & 255); }, false},
   };
   for (const u2f_case &c : cases)
      check(c, 32);
}

/* agx_nir_opt_m5_narrow_to_float leaves a masked or shifted half as a 16-bit
 * iand or ushr: zero-extended, it is a field too. */
TEST(BitfieldU2F, NarrowedHalfIsAField)
{
   const u2f_case cases[] = {
      {"iand16+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_iand_imm(b, x, 0xf)), -8.0);
       }, [](uint32_t x) { return (float)(x & 15) - 8.0f; }, true},
      {"ushr16 top nibble", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ushr_imm(b, x, 12)), -8.0);
       }, [](uint32_t x) { return (float)((x & 0xffff) >> 12) - 8.0f; }, true},
      {"ushr16 wide field", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ushr_imm(b, x, 4));
       }, [](uint32_t x) { return (float)((x & 0xffff) >> 4); }, true},
   };
   for (const u2f_case &c : cases)
      check(c, 16);
}

/* A unary source (here u2u32) is no field: it has no second source to read. */
TEST(BitfieldU2F, UnarySourceStays)
{
   check({"u2f32 of u2u32 stays", [](nir_builder *b, nir_def *x) {
             return nir_u2f32(b, nir_u2u32(b, x));
          }, [](uint32_t x) { return (float)(x & 0xffff); }, false}, 16);
}

/* NIR's ubitfield_extract reads offset and width as signed and gives poison
 * for negative or out-of-range ones, and does not mask the offset: only a
 * well-defined field below bit 23 is rewritten, and nothing wraps.
 */
TEST(BitfieldU2F, OnlyWellDefinedFields)
{
   const struct {
      uint32_t offset, width;
      bool lowered;
   } cases[] = {
      {19, 4, true},           /* ends at bit 23 */
      {20, 4, false},          /* past the mantissa */
      {0, 24, false},
      {1, 0xffffffff, false},  /* offset + width wraps to 0 */
      {0xfffffff0, 20, false}, /* offset + width wraps to 4 */
      {33, 4, false},          /* past the bit size, not offset & 31 */
      {0xffffffe0, 4, false},  /* negative offset, & 31 = 0 */
      {0, 0xffffffff, false},  /* negative width */
      {4, 0, false},
   };
   for (const auto &c : cases) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "ubfe");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_mov(&b, nir_u2f32(&b, nir_ubitfield_extract(&b, x,
                                                      nir_imm_int(&b, c.offset),
                                                      nir_imm_int(&b, c.width))));
      EXPECT_EQ(agx_nir_lower_bitfield_u2f(b.shader, false), c.lowered)
         << "offset " << c.offset << " width " << c.width;
      nir_validate_shader(b.shader, "ubfe");
      ralloc_free(b.shader);
   }
}

/* Every implementation numbers its SSA defs from zero, and the range cache
 * is keyed by index. A bound proven in the entrypoint must not answer for the
 * def with the same index in the preamble, or u2f32(x >> 4) of an unbounded
 * x would lose bits 23 and up.
 */
TEST(BitfieldU2F, RangesStayInTheirImplementation)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "two");
   nir_def *bounded = nir_iand_imm(&b, agx_test_load_preamble(&b, 1, 32, 0), 0xff);
   nir_mov(&b, nir_u2f32(&b, nir_ushr_imm(&b, bounded, 4)));

   nir_function_impl *preamble = nir_shader_get_preamble(b.shader);
   nir_builder p = nir_builder_at(nir_after_impl(preamble));
   nir_def *unbounded =
      nir_iadd_imm(&p, agx_test_load_preamble(&p, 1, 32, 0), 0xff);
   nir_store_preamble(&p, nir_u2f32(&p, nir_ushr_imm(&p, unbounded, 4)), .base = 0);
   ASSERT_EQ(bounded->index, unbounded->index);

   EXPECT_TRUE(agx_nir_lower_bitfield_u2f(b.shader, false));
   EXPECT_EQ(count(nir_shader_get_entrypoint(b.shader), nir_op_u2f32), 0u);
   EXPECT_EQ(count(preamble, nir_op_u2f32), 1u);
   nir_validate_shader(b.shader, "two");
   ralloc_free(b.shader);
}

/* The pass runs on every generation: a compute shader dequantizing Q4_0
 * nibbles, float((q >> 4 * i) & 15) - 8, compiles on each encoding. */
TEST(BitfieldU2F, CompilesOnEachTarget)
{
   const struct {
      agx_isa_encoding encoding;
      agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G14G, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };
   for (const auto &t : targets) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "q4");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *q = nir_load_global(&b, 1, 32, addr);
      nir_def *f[4];
      for (unsigned i = 0; i < 4; ++i) {
         f[i] = nir_fadd_imm(
            &b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, q, 4 * i, 4)),
            -8.0);
      }
      nir_store_global(&b, nir_vec(&b, f, 4), nir_iadd_imm(&b, addr, 16),
                       .align_mul = 16);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      agx_shader_key key = {};
      key.dev.encoding = t.encoding;
      key.dev.chip = t.chip;
      key.dev.emit_agx3d = t.emit_agx3d;
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << "chip " << t.chip;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* When keep_u8_bytes is set (AGX3C non-G18G), byte-aligned 8-bit fields that
 * agx_emit_alu() converts natively stay as u2f32, while sub-byte (Q4 nibble),
 * unaligned, wrapped ubfe, and unshifted non-low-byte masks still lower. */
TEST(BitfieldU2F, KeepU8BytesForNativeByteConvert)
{
   const struct {
      const char *name;
      unsigned input_bits;
      nir_def *(*build)(nir_builder *, nir_def *);
      bool lowered_with_keep;
   } cases[] = {
      {"u32 byte 0 (iand 0xff)", 32,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_iand_imm(b, x, 0xff)); },
       false},
      {"u32 byte 1 (ubfe 8, 8)", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 8), nir_imm_int(b, 8)));
       },
       false},
      {"u32 byte 1 (ubitfield_extract 8, 8)", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 8, 8));
       },
       false},
      {"u32 byte 1 + fadd (ubfe 8, 8)", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(
             b, nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 8), nir_imm_int(b, 8))),
             -128.0);
       },
       false},
      {"u16 low byte (iand 0xff)", 16,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_iand_imm(b, x, 0xff)); },
       false},
      {"u16 high byte (ushr 8)", 16,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_ushr_imm(b, x, 8)); },
       false},
      {"u32 wrapped ubfe offset (40, 8) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 40), nir_imm_int(b, 8)));
       },
       true},
      {"u32 wrapped ubfe width (8, 40) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 8), nir_imm_int(b, 40)));
       },
       true},
      {"u32 nibble (ubfe 4, 4) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 4), nir_imm_int(b, 4)));
       },
       true},
      {"u32 unaligned 8-bit (ubfe 12, 8) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 12), nir_imm_int(b, 8)));
       },
       true},
      {"u32 unshifted 0xff00 mask still lowers", 32,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_iand_imm(b, x, 0xff00)); },
       true},
   };
   for (const auto &c : cases) {
      /* Without keep_u8_bytes, every case lowers cleanly. */
      {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        &agx_nir_options, "%s", c.name);
         nir_def *x = agx_test_load_preamble(&b, 1, c.input_bits, 0);
         nir_mov(&b, c.build(&b, x));
         EXPECT_TRUE(agx_nir_lower_bitfield_u2f(b.shader, false)) << c.name;
         EXPECT_EQ(count(b.shader, nir_op_u2f32), 0u) << c.name;
         nir_validate_shader(b.shader, c.name);
         ralloc_free(b.shader);
      }
      /* With keep_u8_bytes, native byte extracts survive intact. */
      {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        &agx_nir_options, "%s", c.name);
         nir_def *x = agx_test_load_preamble(&b, 1, c.input_bits, 0);
         nir_mov(&b, c.build(&b, x));
         EXPECT_EQ(agx_nir_lower_bitfield_u2f(b.shader, true), c.lowered_with_keep)
            << c.name;
         EXPECT_EQ(count(b.shader, nir_op_u2f32), c.lowered_with_keep ? 0u : 1u)
            << c.name;
         nir_validate_shader(b.shader, c.name);
         ralloc_free(b.shader);
      }
   }

   /* End-to-end compile of a packed Q8 4-byte unpack shader with a constant-add
    * consumer on every target. On AGX3C (G17C), bytes 0..3 stay out of the
    * mantissa-bias path and emit native normflt byte-pair conversions. */
   const struct {
      agx_isa_encoding encoding;
      agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G14G, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };
   unsigned g17c_instrs = 0, g17p_instrs = 0;
   for (const auto &t : targets) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "q8");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *q = nir_load_global(&b, 1, 32, addr);
      nir_def *f[4];
      for (unsigned i = 0; i < 4; ++i) {
         f[i] = nir_fadd_imm(
            &b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, q, 8 * i, 8)),
            -128.0);
      }
      nir_store_global(&b, nir_vec(&b, f, 4), nir_iadd_imm(&b, addr, 16),
                       .align_mul = 16);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      agx_shader_key key = {};
      key.dev.encoding = t.encoding;
      key.dev.chip = t.chip;
      key.dev.emit_agx3d = t.emit_agx3d;
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << "chip " << t.chip;
      if (t.chip == AGX_CHIP_G17P)
         g17p_instrs = part.info.stats.instrs;
      if (t.chip == AGX_CHIP_G17C) {
         g17c_instrs = part.info.stats.instrs;
         EXPECT_EQ(part.info.stats.ic, 0u);
         const uint8_t *code = static_cast<const uint8_t *>(part.binary);
         unsigned normflt_count = 0;
         for (size_t off = 0; off < part.info.main_size;) {
            const char *display = nullptr;
            signed len = agx3c_instr_length(
               code + off, part.info.main_size - off, &display);
            ASSERT_GT(len, 0) << "at offset " << off;
            if (display && strncmp(display, "normflt", 7) == 0)
               normflt_count++;
            off += (size_t)len;
         }
         EXPECT_EQ(normflt_count, 2u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }
   EXPECT_GT(g17c_instrs, 0u);
   EXPECT_LT(g17c_instrs, g17p_instrs);
}

/* NIR's ubitfield_extract reads offset and width as signed and gives poison
 * for negative or out-of-range ones, and does not mask the offset: only a
 * well-defined field below bit 23 is rewritten, and nothing wraps.
 */
