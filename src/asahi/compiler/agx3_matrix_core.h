#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "asahi/lib/agx_chip.h"

#ifdef __cplusplus
extern "C" {
#endif

enum agx3_matrix_input_type {
   AGX3_MATRIX_INPUT_F16 = 1,
   AGX3_MATRIX_INPUT_F32 = 2,
   AGX3_MATRIX_INPUT_BF16 = 4,
   AGX3_MATRIX_INPUT_U8 = 8,
   AGX3_MATRIX_INPUT_S8 = 9,
};

static inline bool
agx3_matrix_input_is_int8(unsigned type)
{
   return type == AGX3_MATRIX_INPUT_U8 || type == AGX3_MATRIX_INPUT_S8;
}

/* matrix_type bit of an 8x8 matmad with an f16 accumulator and result */
#define AGX3_MATRIX_ACCUM_F16 (1u << 8)
/* matrix_type bit selecting zero-initialized accumulator (null src[2]) */
#define AGX3_MATRIX_ZERO_ACCUM (1u << 9)
/* matrix_type bit of a 16x16 integer GEMM with signed 32-bit saturation */
#define AGX3_MATRIX_SATURATE (1u << 10)
/* matrix_type bit of a 16x16 GEMM whose B operand is in the transposed
 * register layout (transpose_b) */
#define AGX3_MATRIX_TRANSPOSE_B (1u << 11)
/* cmat_muladd_agx saturate index bit asking for AGX3_MATRIX_TRANSPOSE_B */
#define AGX3_CMAT_MULADD_TRANSPOSE_B 2u

struct agx3_matrix_gemm16_desc {
   uint16_t dest;
   uint16_t a;
   uint16_t b;
   enum agx3_matrix_input_type input_type;
   bool dest_hint;
   bool transpose_b;
   bool field33;
   uint8_t field40_mask;
   bool zero_accumulator;
   bool transpose_a;
   bool preserve_a;
   bool preserve_b;
   uint8_t wait_mask;
   enum agx3_matrix_input_type b_input_type;
   bool saturate;
};

bool agx3_matrix_encode_gemm16(enum agx_isa_encoding encoding,
                              const struct agx3_matrix_gemm16_desc *desc,
                              uint8_t out[10], uint8_t *length);

struct agx3_matrix_mma8_desc {
   uint16_t dest;
   uint16_t a;
   uint16_t b;
   uint16_t c;
   bool c_zero;
   bool dest_cache;
   bool cache[3];
   bool discard[3];
   uint8_t wait_mask;
   enum agx3_matrix_input_type input_type;
   /* f16 C and result (f16matmad8x8, AGX3B), f16 A and B */
   bool f16_accumulate;
};

bool agx3_matrix_encode_mma8(enum agx_isa_encoding encoding,
                            const struct agx3_matrix_mma8_desc *desc,
                            uint8_t out[14], uint8_t *length);

#ifdef __cplusplus
}
#endif
