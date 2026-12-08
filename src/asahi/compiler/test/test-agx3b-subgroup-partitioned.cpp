/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <string.h>
#include <vector>

#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv.h"
#include "compiler/spirv/spirv_info.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class Agx3bSubgroupPartitioned : public ::testing::Test {
protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static struct agx_shader_key
agx3b_g17p_key()
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 16;
   return key;
}

static void
compile_and_verify_agx3b(nir_shader *nir)
{
   nir_validate_shader(nir, "before agx_preprocess_nir_g17p");
   agx_preprocess_nir_g17p(nir);
   nir_validate_shader(nir, "after agx_preprocess_nir_g17p");
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            EXPECT_NE(op, nir_intrinsic_subgroup_partition_nv);
            EXPECT_NE(op, nir_intrinsic_partitioned_reduce_nv);
            EXPECT_NE(op, nir_intrinsic_partitioned_inclusive_scan_nv);
            EXPECT_NE(op, nir_intrinsic_partitioned_exclusive_scan_nv);
         }
      }
   }
   struct agx_shader_key key = agx3b_g17p_key();
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
}

TEST_F(Agx3bSubgroupPartitioned, AllOpsCompileCleanlyToAgx3bBinary)
{
   const nir_intrinsic_op ops[] = {
      nir_intrinsic_partitioned_reduce_nv,
      nir_intrinsic_partitioned_inclusive_scan_nv,
      nir_intrinsic_partitioned_exclusive_scan_nv,
   };

   struct TypeCase {
      const char *name;
      unsigned components;
      unsigned bit_size;
      nir_op red_op;
      bool is_float;
   };

   const TypeCase types[] = {
      {"i32_add", 1, 32, nir_op_iadd, false},
      {"f32_add", 1, 32, nir_op_fadd, true},
      {"f32_min", 1, 32, nir_op_fmin, true},
      {"u32_mul", 1, 32, nir_op_imul, false},
      {"u64_add", 1, 64, nir_op_iadd, false},
      {"vec4_f32", 4, 32, nir_op_fadd, true},
      {"vec4_i32_and", 4, 32, nir_op_iand, false},
      {"bool_and", 1, 1, nir_op_iand, false},
      {"bool_xor", 1, 1, nir_op_ixor, false},
      {"u16_or", 1, 16, nir_op_ior, false},
   };

   for (nir_intrinsic_op op : ops) {
      for (const TypeCase &tc : types) {
         SCOPED_TRACE(std::string(nir_intrinsic_infos[op].name) + "_" + tc.name);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "part-%s-%s",
            nir_intrinsic_infos[op].name, tc.name);
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_def *key_val = nir_iand_imm(&b, lane, 3);

         /* Partition by lane & 3 using subgroup_partition_nv. */
         nir_intrinsic_instr *part =
            nir_intrinsic_instr_create(b.shader, nir_intrinsic_subgroup_partition_nv);
         nir_def_init(&part->instr, &part->def, 4, 32);
         part->num_components = 1;
         part->src[0] = nir_src_for_ssa(key_val);
         nir_intrinsic_set_src_type(part, nir_type_uint);
         nir_builder_instr_insert(&b, &part->instr);

         nir_def *val;
         if (tc.bit_size == 1) {
            nir_def *raw = nir_load_global(&b, 1, 32,
                                           nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, lane, 2))),
                                           .align_mul = 4);
            val = nir_ine_imm(&b, raw, 0);
         } else {
            unsigned stride = (tc.bit_size / 8) * tc.components;
            nir_def *addr = nir_iadd(&b, in_addr, nir_u2u64(&b, nir_imul_imm(&b, lane, stride)));
            val = nir_load_global(&b, tc.components, tc.bit_size, addr,
                                  .align_mul = tc.bit_size / 8);
         }

         nir_intrinsic_instr *intr = nir_intrinsic_instr_create(b.shader, op);
         nir_def_init(&intr->instr, &intr->def, tc.components, tc.bit_size);
         intr->num_components = tc.components;
         intr->src[0] = nir_src_for_ssa(val);
         intr->src[1] = nir_src_for_ssa(&part->def);
         nir_intrinsic_set_reduction_op(intr, tc.red_op);
         nir_builder_instr_insert(&b, &intr->instr);

         nir_def *store_val = tc.bit_size == 1 ? nir_b2i32(&b, &intr->def) : &intr->def;
         unsigned store_stride = (store_val->bit_size / 8) * store_val->num_components;
         nir_store_global(&b, store_val,
                          nir_iadd(&b, out_addr, nir_u2u64(&b, nir_imul_imm(&b, lane, store_stride))),
                          .align_mul = (unsigned)(store_val->bit_size / 8));

         compile_and_verify_agx3b(b.shader);
         ralloc_free(b.shader);
      }
   }
}

TEST_F(Agx3bSubgroupPartitioned, PartitionNvFloatAndVec2CompileCleanly)
{
   for (bool is_float : {false, true}) {
      for (unsigned comps : {1u, 2u}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "part-nv-%s-%u",
            is_float ? "f32" : "u32", comps);
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_def *val = nir_load_global(
            &b, comps, 32,
            nir_iadd(&b, in_addr, nir_u2u64(&b, nir_imul_imm(&b, lane, comps * 4))),
            .align_mul = 4);

         nir_intrinsic_instr *part =
            nir_intrinsic_instr_create(b.shader, nir_intrinsic_subgroup_partition_nv);
         nir_def_init(&part->instr, &part->def, 4, 32);
         part->num_components = comps;
         part->src[0] = nir_src_for_ssa(val);
         nir_intrinsic_set_src_type(part, is_float ? nir_type_float : nir_type_uint);
         nir_builder_instr_insert(&b, &part->instr);

         nir_store_global(&b, &part->def,
                          nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, lane, 4))),
                          .align_mul = 16);

         compile_and_verify_agx3b(b.shader);
         ralloc_free(b.shader);
      }
   }
}

/* Hand-assembled SPIR-V compute shader exercising:
 * - SpvCapabilityGroupNonUniformPartitionedNV
 * - SpvOpGroupNonUniformPartitionNV
 * - SpvGroupOperationPartitionedReduceNV
 * - SpvGroupOperationPartitionedInclusiveScanNV
 * - SpvGroupOperationPartitionedExclusiveScanNV
 * Verified end-to-end through spirv_to_nir -> agx_compile_shader_nir (AGX3B).
 */
TEST_F(Agx3bSubgroupPartitioned, SpirvToNirToAgx3bRoundtrip)
{
   auto op = [](uint32_t opcode, uint32_t words) -> uint32_t {
      return (words << 16) | opcode;
   };

   /* IDs */
   enum {
      ID_MAIN = 1,
      ID_VOID = 2,
      ID_FN_TYPE = 3,
      ID_U32 = 4,
      ID_UVEC4 = 5,
      ID_CONST_SUBGROUP = 6,
      ID_PTR_INPUT_U32 = 7,
      ID_LANE_VAR = 8,
      ID_LABEL = 9,
      ID_LANE = 10,
      ID_PART = 11,
      ID_RED = 12,
      ID_INC = 13,
      ID_EXC = 14,
      ID_SUM1 = 15,
      ID_SUM2 = 16,
      ID_U32_ARR = 17,
      ID_STRUCT = 18,
      ID_PTR_SSBO_STRUCT = 19,
      ID_SSBO_VAR = 20,
      ID_CONST_0 = 21,
      ID_PTR_SSBO_U32 = 22,
      ID_OUT_PTR = 23,
      ID_BOUND = 24,
   };

   std::vector<uint32_t> spv = {
      /* Header: magic, SPIR-V 1.3, generator, bound, schema */
      SpvMagicNumber, 0x00010300u, 0u, ID_BOUND, 0u,

      /* Capabilities */
      op(SpvOpCapability, 2), SpvCapabilityShader,
      op(SpvOpCapability, 2), SpvCapabilityGroupNonUniform,
      op(SpvOpCapability, 2), SpvCapabilityGroupNonUniformPartitionedNV,

      /* Memory model */
      op(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,

      /* EntryPoint GLCompute %main "main" %lane_var */
      op(SpvOpEntryPoint, 6), SpvExecutionModelGLCompute, ID_MAIN,
         0x6e69616du, 0x00000000u, /* "main\0" */
         ID_LANE_VAR,
      op(SpvOpExecutionMode, 6), ID_MAIN, SpvExecutionModeLocalSize, 32, 1, 1,

      /* Decorations */
      op(SpvOpDecorate, 4), ID_LANE_VAR, SpvDecorationBuiltIn, SpvBuiltInSubgroupLocalInvocationId,
      op(SpvOpDecorate, 4), ID_U32_ARR, SpvDecorationArrayStride, 4,
      op(SpvOpDecorate, 3), ID_STRUCT, SpvDecorationBlock,
      op(SpvOpMemberDecorate, 5), ID_STRUCT, 0, SpvDecorationOffset, 0,
      op(SpvOpDecorate, 4), ID_SSBO_VAR, SpvDecorationDescriptorSet, 0,
      op(SpvOpDecorate, 4), ID_SSBO_VAR, SpvDecorationBinding, 0,

      /* Types & constants */
      op(SpvOpTypeVoid, 2), ID_VOID,
      op(SpvOpTypeFunction, 3), ID_FN_TYPE, ID_VOID,
      op(SpvOpTypeInt, 4), ID_U32, 32, 0,
      op(SpvOpTypeVector, 4), ID_UVEC4, ID_U32, 4,
      op(SpvOpConstant, 4), ID_U32, ID_CONST_SUBGROUP, SpvScopeSubgroup,
      op(SpvOpConstant, 4), ID_U32, ID_CONST_0, 0,
      op(SpvOpTypePointer, 4), ID_PTR_INPUT_U32, SpvStorageClassInput, ID_U32,
      op(SpvOpVariable, 4), ID_PTR_INPUT_U32, ID_LANE_VAR, SpvStorageClassInput,
      op(SpvOpTypeRuntimeArray, 3), ID_U32_ARR, ID_U32,
      op(SpvOpTypeStruct, 3), ID_STRUCT, ID_U32_ARR,
      op(SpvOpTypePointer, 4), ID_PTR_SSBO_STRUCT, SpvStorageClassStorageBuffer, ID_STRUCT,
      op(SpvOpVariable, 4), ID_PTR_SSBO_STRUCT, ID_SSBO_VAR, SpvStorageClassStorageBuffer,
      op(SpvOpTypePointer, 4), ID_PTR_SSBO_U32, SpvStorageClassStorageBuffer, ID_U32,

      /* Function %main */
      op(SpvOpFunction, 5), ID_VOID, ID_MAIN, SpvFunctionControlMaskNone, ID_FN_TYPE,
      op(SpvOpLabel, 2), ID_LABEL,
      op(SpvOpLoad, 4), ID_U32, ID_LANE, ID_LANE_VAR,
      op(SpvOpGroupNonUniformPartitionNV, 4), ID_UVEC4, ID_PART, ID_LANE,
      op(SpvOpGroupNonUniformIAdd, 7), ID_U32, ID_RED, ID_CONST_SUBGROUP,
         SpvGroupOperationPartitionedReduceNV, ID_LANE, ID_PART,
      op(SpvOpGroupNonUniformIAdd, 7), ID_U32, ID_INC, ID_CONST_SUBGROUP,
         SpvGroupOperationPartitionedInclusiveScanNV, ID_LANE, ID_PART,
      op(SpvOpGroupNonUniformIAdd, 7), ID_U32, ID_EXC, ID_CONST_SUBGROUP,
         SpvGroupOperationPartitionedExclusiveScanNV, ID_LANE, ID_PART,
      op(SpvOpIAdd, 5), ID_U32, ID_SUM1, ID_RED, ID_INC,
      op(SpvOpIAdd, 5), ID_U32, ID_SUM2, ID_SUM1, ID_EXC,
      op(SpvOpAccessChain, 6), ID_PTR_SSBO_U32, ID_OUT_PTR, ID_SSBO_VAR, ID_CONST_0, ID_LANE,
      op(SpvOpStore, 3), ID_OUT_PTR, ID_SUM2,
      op(SpvOpReturn, 1),
      op(SpvOpFunctionEnd, 1),
   };

   struct spirv_capabilities caps = {};
   caps.Shader = true;
   caps.GroupNonUniform = true;
   caps.GroupNonUniformPartitionedEXT = true;

   struct spirv_to_nir_options spirv_opts = {};
   spirv_opts.environment = NIR_SPIRV_VULKAN;
   spirv_opts.capabilities = &caps;
   spirv_opts.ubo_addr_format = nir_address_format_64bit_global;
   spirv_opts.ssbo_addr_format = nir_address_format_64bit_global;
   spirv_opts.phys_ssbo_addr_format = nir_address_format_64bit_global;
   spirv_opts.push_const_addr_format = nir_address_format_32bit_offset;
   spirv_opts.shared_addr_format = nir_address_format_32bit_offset;
   spirv_opts.skip_os_break_in_debug_build = true;

   nir_shader *nir = spirv_to_nir(spv.data(), spv.size(), NULL,
                                  MESA_SHADER_COMPUTE, "main",
                                  &spirv_opts, &agx_nir_options);
   ASSERT_NE(nir, nullptr);
   nir_validate_shader(nir, "after spirv_to_nir");

   unsigned n_part = 0, n_red = 0, n_inc = 0, n_exc = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_subgroup_partition_nv: n_part++; break;
            case nir_intrinsic_partitioned_reduce_nv: n_red++; break;
            case nir_intrinsic_partitioned_inclusive_scan_nv: n_inc++; break;
            case nir_intrinsic_partitioned_exclusive_scan_nv: n_exc++; break;
            default: break;
            }
         }
      }
   }
   EXPECT_EQ(n_part, 1u);
   EXPECT_EQ(n_red, 1u);
   EXPECT_EQ(n_inc, 1u);
   EXPECT_EQ(n_exc, 1u);

   /* Lower system values and explicit IO (so SSBO store becomes global store)
    * and compile all the way to AGX3B binary. */
   nir_lower_vars_to_ssa(nir);
   nir_lower_system_values(nir);
   nir_lower_explicit_io(nir, nir_var_mem_ssbo, nir_address_format_64bit_global);
   /* Replace load_vulkan_descriptor with a preamble pointer for standalone compile. */
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_vulkan_descriptor) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                               nir_load_preamble(&b, 1, 64, .base = 0));
            }
         }
      }
   }

   compile_and_verify_agx3b(nir);
   ralloc_free(nir);
}

TEST_F(Agx3bSubgroupPartitioned, SpirvSignedIvec4PartitionEXT)
{
   /* Verify OpGroupNonUniformPartitionEXT accepts a signed 4x32 integer
    * (ivec4) result type per SPV_EXT_shader_subgroup_partitioned and feeds
    * cleanly into PartitionedReduceEXT and AGX3B compilation. */
   enum {
      ID_VOID = 1,
      ID_FN_TYPE,
      ID_MAIN,
      ID_LABEL,
      ID_U32,
      ID_S32,
      ID_IVEC4,
      ID_PTR_INPUT_U32,
      ID_LANE_VAR,
      ID_U32_ARR,
      ID_STRUCT,
      ID_PTR_SSBO_STRUCT,
      ID_SSBO_VAR,
      ID_PTR_SSBO_U32,
      ID_CONST_SUBGROUP,
      ID_CONST_0,
      ID_LANE,
      ID_PART,
      ID_RED,
      ID_OUT_PTR,
      ID_BOUND,
   };

   auto op = [](uint32_t opcode, uint32_t word_count) -> uint32_t {
      return (word_count << 16) | opcode;
   };

   const std::vector<uint32_t> spv = {
      /* Header: SPIR-V 1.3 */
      SpvMagicNumber, 0x00010300, 0, ID_BOUND, 0,

      op(SpvOpCapability, 2), SpvCapabilityShader,
      op(SpvOpCapability, 2), SpvCapabilityGroupNonUniform,
      op(SpvOpCapability, 2), SpvCapabilityGroupNonUniformPartitionedEXT,

      /* OpExtension "SPV_EXT_shader_subgroup_partitioned" */
      op(SpvOpExtension, 10),
      0x5f565053, 0x5f545845, 0x64616873, 0x735f7265, 0x72676275,
      0x5f70756f, 0x74726170, 0x6f697469, 0x0064656e,

      op(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
      op(SpvOpEntryPoint, 6), SpvExecutionModelGLCompute, ID_MAIN,
      0x6e69616d, 0x00000000, ID_LANE_VAR,
      op(SpvOpExecutionMode, 6), ID_MAIN, SpvExecutionModeLocalSize, 32, 1, 1,

      op(SpvOpDecorate, 4), ID_LANE_VAR, SpvDecorationBuiltIn, SpvBuiltInSubgroupLocalInvocationId,
      op(SpvOpDecorate, 4), ID_U32_ARR, SpvDecorationArrayStride, 4,
      op(SpvOpMemberDecorate, 5), ID_STRUCT, 0, SpvDecorationOffset, 0,
      op(SpvOpDecorate, 3), ID_STRUCT, SpvDecorationBlock,
      op(SpvOpDecorate, 4), ID_SSBO_VAR, SpvDecorationDescriptorSet, 0,
      op(SpvOpDecorate, 4), ID_SSBO_VAR, SpvDecorationBinding, 0,

      op(SpvOpTypeVoid, 2), ID_VOID,
      op(SpvOpTypeFunction, 3), ID_FN_TYPE, ID_VOID,
      op(SpvOpTypeInt, 4), ID_U32, 32, 0,
      op(SpvOpTypeInt, 4), ID_S32, 32, 1,
      op(SpvOpTypeVector, 4), ID_IVEC4, ID_S32, 4,
      op(SpvOpConstant, 4), ID_U32, ID_CONST_SUBGROUP, SpvScopeSubgroup,
      op(SpvOpConstant, 4), ID_U32, ID_CONST_0, 0,
      op(SpvOpTypePointer, 4), ID_PTR_INPUT_U32, SpvStorageClassInput, ID_U32,
      op(SpvOpVariable, 4), ID_PTR_INPUT_U32, ID_LANE_VAR, SpvStorageClassInput,
      op(SpvOpTypeRuntimeArray, 3), ID_U32_ARR, ID_U32,
      op(SpvOpTypeStruct, 3), ID_STRUCT, ID_U32_ARR,
      op(SpvOpTypePointer, 4), ID_PTR_SSBO_STRUCT, SpvStorageClassStorageBuffer, ID_STRUCT,
      op(SpvOpVariable, 4), ID_PTR_SSBO_STRUCT, ID_SSBO_VAR, SpvStorageClassStorageBuffer,
      op(SpvOpTypePointer, 4), ID_PTR_SSBO_U32, SpvStorageClassStorageBuffer, ID_U32,

      op(SpvOpFunction, 5), ID_VOID, ID_MAIN, SpvFunctionControlMaskNone, ID_FN_TYPE,
      op(SpvOpLabel, 2), ID_LABEL,
      op(SpvOpLoad, 4), ID_U32, ID_LANE, ID_LANE_VAR,
      op(SpvOpGroupNonUniformPartitionEXT, 4), ID_IVEC4, ID_PART, ID_LANE,
      op(SpvOpGroupNonUniformIAdd, 7), ID_U32, ID_RED, ID_CONST_SUBGROUP,
         SpvGroupOperationPartitionedReduceEXT, ID_LANE, ID_PART,
      op(SpvOpAccessChain, 6), ID_PTR_SSBO_U32, ID_OUT_PTR, ID_SSBO_VAR, ID_CONST_0, ID_LANE,
      op(SpvOpStore, 3), ID_OUT_PTR, ID_RED,
      op(SpvOpReturn, 1),
      op(SpvOpFunctionEnd, 1),
   };

   struct spirv_capabilities caps = {};
   caps.Shader = true;
   caps.GroupNonUniform = true;
   caps.GroupNonUniformPartitionedEXT = true;

   struct spirv_to_nir_options spirv_opts = {};
   spirv_opts.environment = NIR_SPIRV_VULKAN;
   spirv_opts.capabilities = &caps;
   spirv_opts.ubo_addr_format = nir_address_format_64bit_global;
   spirv_opts.ssbo_addr_format = nir_address_format_64bit_global;
   spirv_opts.phys_ssbo_addr_format = nir_address_format_64bit_global;
   spirv_opts.push_const_addr_format = nir_address_format_32bit_offset;
   spirv_opts.shared_addr_format = nir_address_format_32bit_offset;
   spirv_opts.skip_os_break_in_debug_build = true;

   nir_shader *nir = spirv_to_nir(spv.data(), spv.size(), NULL,
                                  MESA_SHADER_COMPUTE, "main",
                                  &spirv_opts, &agx_nir_options);
   ASSERT_NE(nir, nullptr);
   nir_validate_shader(nir, "after spirv_to_nir (signed ivec4 partition)");

   nir_lower_vars_to_ssa(nir);
   nir_lower_system_values(nir);
   nir_lower_explicit_io(nir, nir_var_mem_ssbo, nir_address_format_64bit_global);
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_vulkan_descriptor) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                               nir_load_preamble(&b, 1, 64, .base = 0));
            }
         }
      }
   }

   compile_and_verify_agx3b(nir);
   ralloc_free(nir);
}

}
