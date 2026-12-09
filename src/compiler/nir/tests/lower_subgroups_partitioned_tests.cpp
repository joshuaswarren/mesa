/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"
#include "util/bitscan.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace {

/* C++ rejects mixing positional and designated initializers, which the
 * builder macros produce when given index arguments; set indices directly.
 */
static nir_def *
load_preamble_at(nir_builder *b, unsigned num_components, unsigned bit_size,
                 unsigned base)
{
   nir_def *def = nir_load_preamble(b, num_components, bit_size);
   nir_intrinsic_set_base(nir_instr_as_intrinsic(nir_def_instr(def)), base);
   return def;
}

static nir_def *
reduce_clustered(nir_builder *b, nir_def *src, nir_op op, unsigned cluster_size)
{
   nir_def *def = nir_reduce(b, src);
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(def));
   nir_intrinsic_set_reduction_op(intr, op);
   nir_intrinsic_set_cluster_size(intr, cluster_size);
   return def;
}

class nir_lower_subgroups_partitioned_test : public nir_test {
protected:
   nir_lower_subgroups_partitioned_test()
      : nir_test::nir_test("nir_lower_subgroups_partitioned_test",
                           MESA_SHADER_COMPUTE)
   {
   }

   static nir_lower_subgroups_options agx_like_opts()
   {
      nir_lower_subgroups_options opts = {};
      opts.subgroup_size = 32;
      opts.ballot_components = 1;
      opts.ballot_bit_size = 32;
      opts.lower_to_scalar = true;
      opts.lower_read_first_invocation = true;
      opts.lower_subgroup_masks = true;
      opts.lower_reduce = true;
      opts.lower_vote = true;
      opts.lower_partitioned = true;
      return opts;
   }
};

static uint32_t
eval_binop32(nir_op op, uint32_t a, uint32_t b)
{
   switch (op) {
   case nir_op_iadd: return a + b;
   case nir_op_isub: return a - b;
   case nir_op_imul: return a * b;
   case nir_op_imin: return (uint32_t)std::min((int32_t)a, (int32_t)b);
   case nir_op_imax: return (uint32_t)std::max((int32_t)a, (int32_t)b);
   case nir_op_umin: return std::min(a, b);
   case nir_op_umax: return std::max(a, b);
   case nir_op_iand: return a & b;
   case nir_op_ior:  return a | b;
   case nir_op_ixor: return a ^ b;
   case nir_op_ishl: return a << (b & 31u);
   case nir_op_ushr: return a >> (b & 31u);
   case nir_op_ieq:  return a == b ? 1u : 0u;
   case nir_op_ine:  return a != b ? 1u : 0u;
   case nir_op_ult:  return a < b ? 1u : 0u;
   case nir_op_ige:  return (int32_t)a >= (int32_t)b ? 1u : 0u;
   case nir_op_feq: {
      float fa, fb;
      memcpy(&fa, &a, sizeof(fa));
      memcpy(&fb, &b, sizeof(fb));
      return fa == fb ? 1u : 0u;
   }
   default:
      ADD_FAILURE() << "Unhandled binop " << nir_op_infos[op].name;
      return 0;
   }
}

/* Software 32-lane SIMD evaluator for straight-line lowered NIR produced by
 * build_scan_reduce (shuffles, ufind_msb, ballots, subgroup masks, ALU).
 */
static std::array<uint32_t, 32>
eval_branchless_32(nir_function_impl *impl, uint32_t active_mask,
                   const std::array<uint32_t, 32> &in_val,
                   const std::array<uint32_t, 32> &in_ballot_lo)
{
   std::unordered_map<const nir_def *, std::array<std::array<uint32_t, 4>, 32>> env;
   std::array<uint32_t, 32> out = {};

   auto get_comp = [&](const nir_def *def, unsigned lane, unsigned comp) -> uint32_t {
      auto it = env.find(def);
      EXPECT_NE(it, env.end());
      return it != env.end() ? it->second[lane][comp] : 0u;
   };

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            auto &slot = env[&lc->def];
            for (unsigned l = 0; l < 32; ++l) {
               for (unsigned c = 0; c < lc->def.num_components; ++c) {
                  slot[l][c] = lc->def.bit_size == 1 ? (lc->value[c].b ? 1u : 0u)
                                                     : lc->value[c].u32;
               }
            }
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            auto &slot = env[&alu->def];
            for (unsigned l = 0; l < 32; ++l) {
               if (!(active_mask & (1u << l)))
                  continue;
               for (unsigned c = 0; c < alu->def.num_components; ++c) {
                  auto src_val = [&](unsigned s_idx) -> uint32_t {
                     unsigned swz = alu->src[s_idx].swizzle[c];
                     return get_comp(alu->src[s_idx].src.ssa, l, swz);
                  };
                  uint32_t res = 0;
                  switch (alu->op) {
                  case nir_op_mov:
                  case nir_op_vec2:
                  case nir_op_vec3:
                  case nir_op_vec4:
                     res = src_val(alu->op == nir_op_mov ? 0 : c);
                     break;
                  case nir_op_inot:
                     res = alu->def.bit_size == 1 ? (src_val(0) ^ 1u) : ~src_val(0);
                     break;
                  case nir_op_ufind_msb: {
                     uint32_t v = src_val(0);
                     res = v ? (uint32_t)util_last_bit(v) - 1u : ~0u;
                     break;
                  }
                  case nir_op_bcsel:
                     res = src_val(0) ? src_val(1) : src_val(2);
                     break;
                  default:
                     res = eval_binop32(alu->op, src_val(0), src_val(1));
                     break;
                  }
                  slot[l][c] = res;
               }
            }
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_preamble: {
               auto &slot = env[&intr->def];
               unsigned base = nir_intrinsic_base(intr);
               for (unsigned l = 0; l < 32; ++l) {
                  if (base == 0) {
                     slot[l][0] = in_val[l];
                  } else {
                     slot[l][0] = in_ballot_lo[l];
                     slot[l][1] = slot[l][2] = slot[l][3] = 0u;
                  }
               }
               break;
            }
            case nir_intrinsic_load_subgroup_invocation: {
               auto &slot = env[&intr->def];
               for (unsigned l = 0; l < 32; ++l)
                  slot[l][0] = l;
               break;
            }
            case nir_intrinsic_ballot: {
               auto &slot = env[&intr->def];
               uint32_t m = 0;
               for (unsigned l = 0; l < 32; ++l) {
                  if ((active_mask & (1u << l)) &&
                      get_comp(intr->src[0].ssa, l, 0))
                     m |= (1u << l);
               }
               for (unsigned l = 0; l < 32; ++l)
                  slot[l][0] = m;
               break;
            }
            case nir_intrinsic_shuffle: {
               auto &slot = env[&intr->def];
               for (unsigned l = 0; l < 32; ++l) {
                  if (!(active_mask & (1u << l)))
                     continue;
                  uint32_t target = get_comp(intr->src[1].ssa, l, 0);
                  if (target < 32 && (active_mask & (1u << target)))
                     slot[l][0] = get_comp(intr->src[0].ssa, target, 0);
                  else
                     slot[l][0] = 0xdeadbeefu;
               }
               break;
            }
            case nir_intrinsic_store_global:
               for (unsigned l = 0; l < 32; ++l) {
                  if (active_mask & (1u << l))
                     out[l] = get_comp(intr->src[0].ssa, l, 0);
               }
               break;
            default:
               ADD_FAILURE() << "Unhandled intrinsic "
                             << nir_intrinsic_infos[intr->intrinsic].name;
               break;
            }
         }
      }
   }
   return out;
}

/* Software 32-lane evaluator for the lowered subgroup_partition_nv waterfall
 * loop (single loop with single conditional break).
 */
static std::array<uint32_t, 32>
eval_partition_loop_32(nir_function_impl *impl, uint32_t initial_active,
                       const std::array<uint32_t, 32> &in_val)
{
   std::unordered_map<const nir_def *, std::array<std::array<uint32_t, 4>, 32>> env;
   std::array<uint32_t, 32> out = {};

   auto get_comp = [&](const nir_def *def, unsigned lane, unsigned comp) -> uint32_t {
      auto it = env.find(def);
      EXPECT_NE(it, env.end());
      return it != env.end() ? it->second[lane][comp] : 0u;
   };

   auto eval_block = [&](nir_block *block, uint32_t active) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump)
            continue;
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            auto &slot = env[&lc->def];
            for (unsigned l = 0; l < 32; ++l)
               for (unsigned c = 0; c < lc->def.num_components; ++c)
                  slot[l][c] = lc->def.bit_size == 1 ? (lc->value[c].b ? 1u : 0u)
                                                     : lc->value[c].u32;
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            auto &slot = env[&alu->def];
            for (unsigned l = 0; l < 32; ++l) {
               if (!(active & (1u << l)))
                  continue;
               for (unsigned c = 0; c < alu->def.num_components; ++c) {
                  auto s = [&](unsigned i) {
                     return get_comp(alu->src[i].src.ssa, l, alu->src[i].swizzle[c]);
                  };
                  uint32_t r = 0;
                  if (alu->op == nir_op_mov)
                     r = s(0);
                  else if (alu->op == nir_op_vec4)
                     r = s(c);
                  else
                     r = eval_binop32(alu->op, s(0), s(1));
                  slot[l][c] = r;
               }
            }
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_preamble: {
               auto &slot = env[&intr->def];
               for (unsigned l = 0; l < 32; ++l)
                  slot[l][0] = in_val[l];
               break;
            }
            case nir_intrinsic_first_invocation: {
               auto &slot = env[&intr->def];
               unsigned first = active ? (unsigned)(ffs((int)active) - 1) : 0u;
               for (unsigned l = 0; l < 32; ++l)
                  slot[l][0] = first;
               break;
            }
            case nir_intrinsic_elect: {
               auto &slot = env[&intr->def];
               unsigned first = active ? (unsigned)(ffs((int)active) - 1) : 32u;
               for (unsigned l = 0; l < 32; ++l)
                  slot[l][0] = (l == first) ? 1u : 0u;
               break;
            }
            case nir_intrinsic_read_invocation: {
               auto &slot = env[&intr->def];
               for (unsigned l = 0; l < 32; ++l) {
                  if (!(active & (1u << l)))
                     continue;
                  uint32_t target = get_comp(intr->src[1].ssa, l, 0);
                  slot[l][0] = get_comp(intr->src[0].ssa, target, 0);
               }
               break;
            }
            case nir_intrinsic_ballot: {
               auto &slot = env[&intr->def];
               uint32_t m = 0;
               for (unsigned l = 0; l < 32; ++l) {
                  if ((active & (1u << l)) && get_comp(intr->src[0].ssa, l, 0))
                     m |= (1u << l);
               }
               for (unsigned l = 0; l < 32; ++l)
                  if (active & (1u << l))
                     slot[l][0] = m;
               break;
            }
            case nir_intrinsic_store_global:
               for (unsigned l = 0; l < 32; ++l)
                  if (active & (1u << l))
                     out[l] = get_comp(intr->src[0].ssa, l, 0);
               break;
            default:
               ADD_FAILURE() << "Unhandled intrinsic "
                             << nir_intrinsic_infos[intr->intrinsic].name;
               break;
            }
         }
      }
   };

   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block) {
         eval_block(nir_cf_node_as_block(node), initial_active);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         uint32_t live = initial_active;
         unsigned iters = 0;
         while (live != 0) {
            if (iters++ >= 33u) {
               ADD_FAILURE() << "Waterfall loop failed to terminate!";
               return out;
            }
            nir_block *hdr = nir_loop_first_block(loop);
            eval_block(hdr, live);
            nir_cf_node *next = nir_cf_node_next(&hdr->cf_node);
            if (!next || next->type != nir_cf_node_if) {
               ADD_FAILURE() << "Expected if node in waterfall loop";
               return out;
            }
            nir_if *nif = nir_cf_node_as_if(next);
            uint32_t taken = 0;
            for (unsigned l = 0; l < 32; ++l) {
               if ((live & (1u << l)) && get_comp(nif->condition.ssa, l, 0))
                  taken |= (1u << l);
            }
            if (taken == 0u) {
               ADD_FAILURE() << "No lane broke out in waterfall iteration!";
               return out;
            }
            eval_block(nir_if_first_then_block(nif), taken);
            live &= ~taken;
         }
      } else {
         ADD_FAILURE() << "Unexpected CF node";
      }
   }

   return out;
}

TEST_F(nir_lower_subgroups_partitioned_test, pointer_jumping_math_all_cases)
{
   struct Case {
      const char *name;
      uint32_t active_mask;
      std::array<uint32_t, 32> ballot;
   };

   /* Build test partition sets:
    * 1) All 32 lanes in single-lane partitions (including lane 0)
    * 2) 4 interleaved partitions (lane % 4)
    * 3) Irregular partitions + inactive lanes (with stray inactive bits set
    *    in ballot to verify active-mask intersection)
    */
   std::array<uint32_t, 32> singleton = {};
   std::array<uint32_t, 32> mod4 = {};
   for (unsigned l = 0; l < 32; ++l) {
      singleton[l] = 1u << l;
      uint32_t m = 0;
      for (unsigned k = 0; k < 32; ++k)
         if ((k & 3u) == (l & 3u))
            m |= 1u << k;
      mod4[l] = m;
   }

   uint32_t irreg_active = 0xaffffef5u; /* lanes 1,3,8,28,30 inactive */
   std::array<uint32_t, 32> irreg = {};
   uint32_t pA = (1u << 0) | (1u << 5) | (1u << 17) | (1u << 31) | (1u << 1); /* bit 1 inactive */
   uint32_t pB = (1u << 2); /* singleton non-zero lane */
   uint32_t pC = irreg_active & ~(pA | pB);
   for (unsigned l = 0; l < 32; ++l) {
      if (pA & (1u << l))
         irreg[l] = pA;
      else if (pB & (1u << l))
         irreg[l] = pB;
      else
         irreg[l] = pC | (1u << 3); /* bit 3 inactive */
   }

   const Case cases[] = {
      {"singleton", ~0u, singleton},
      {"mod4", ~0u, mod4},
      {"irregular_with_inactive", irreg_active, irreg},
   };

   const nir_intrinsic_op ops[] = {
      nir_intrinsic_partitioned_reduce_nv,
      nir_intrinsic_partitioned_inclusive_scan_nv,
      nir_intrinsic_partitioned_exclusive_scan_nv,
   };

   const nir_op red_ops[] = {
      nir_op_iadd, nir_op_imul, nir_op_imin, nir_op_umax,
      nir_op_iand, nir_op_ior, nir_op_ixor,
   };

   std::array<uint32_t, 32> vals = {};
   for (unsigned l = 0; l < 32; ++l)
      vals[l] = (l + 3u) * 7u ^ (l << 11);

   for (nir_intrinsic_op iop : ops) {
      for (nir_op rop : red_ops) {
         nir_shader *s = nir_shader_create(NULL, MESA_SHADER_COMPUTE, &options);
         nir_function *fn = nir_function_create(s, "main");
         nir_function_impl *impl = nir_function_impl_create(fn);
         nir_builder nb = nir_builder_at(nir_before_impl(impl));

         nir_def *val = load_preamble_at(&nb, 1, 32, 0);
         nir_def *ballot = load_preamble_at(&nb, 4, 32, 4);
         nir_intrinsic_instr *intr = nir_intrinsic_instr_create(s, iop);
         nir_def_init(&intr->instr, &intr->def, 1, 32);
         intr->num_components = 1;
         intr->src[0] = nir_src_for_ssa(val);
         intr->src[1] = nir_src_for_ssa(ballot);
         nir_intrinsic_set_reduction_op(intr, rop);
         nir_builder_instr_insert(&nb, &intr->instr);
         nir_store_global(&nb, &intr->def, nir_imm_int64(&nb, 0));

         nir_validate_shader(s, "before lower_subgroups");
         nir_lower_subgroups_options opts = agx_like_opts();
         EXPECT_TRUE(nir_lower_subgroups(s, &opts));
         nir_validate_shader(s, "after lower_subgroups");

         /* Verify branchless lowering: no loops/ifs, no partitioned ops left,
          * ufind_msb present, and exact shuffle count (5 data + 4 remaining
          * + 1 for reduce/exclusive, or 5+4=9 for inclusive). */
         unsigned shuffles = 0, ufind_msbs = 0;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
                  EXPECT_NE(op, iop);
                  if (op == nir_intrinsic_shuffle)
                     shuffles++;
               } else if (instr->type == nir_instr_type_alu &&
                          nir_instr_as_alu(instr)->op == nir_op_ufind_msb) {
                  ufind_msbs++;
               }
            }
         }
         EXPECT_EQ(shuffles, iop == nir_intrinsic_partitioned_inclusive_scan_nv ? 9u : 10u);
         EXPECT_GE(ufind_msbs, 5u);

         uint32_t ident = nir_alu_binop_identity(rop, 32).u32;

         for (const Case &tc : cases) {
            auto got = eval_branchless_32(impl, tc.active_mask, vals, tc.ballot);

            for (unsigned l = 0; l < 32; ++l) {
               if (!(tc.active_mask & (1u << l)))
                  continue;
               uint32_t part = tc.ballot[l] & tc.active_mask;
               uint32_t expected = ident;
               bool first = true;
               for (unsigned k = 0; k < 32; ++k) {
                  if (!(part & (1u << k)))
                     continue;
                  if (iop == nir_intrinsic_partitioned_inclusive_scan_nv && k > l)
                     break;
                  if (iop == nir_intrinsic_partitioned_exclusive_scan_nv && k >= l)
                     break;
                  expected = first ? vals[k] : eval_binop32(rop, expected, vals[k]);
                  first = false;
               }
               EXPECT_EQ(got[l], expected)
                  << "case=" << tc.name << " op=" << nir_intrinsic_infos[iop].name
                  << " red=" << nir_op_infos[rop].name << " lane=" << l;
            }
         }

         ralloc_free(s);
      }
   }
}

TEST_F(nir_lower_subgroups_partitioned_test, subgroup_partition_waterfall_int_and_float_nan)
{
   for (bool is_float : {false, true}) {
      nir_shader *s = nir_shader_create(NULL, MESA_SHADER_COMPUTE, &options);
      nir_function *fn = nir_function_create(s, "main");
      nir_function_impl *impl = nir_function_impl_create(fn);
      nir_builder nb = nir_builder_at(nir_before_impl(impl));

      nir_def *val = load_preamble_at(&nb, 1, 32, 0);
      nir_intrinsic_instr *part =
         nir_intrinsic_instr_create(s, nir_intrinsic_subgroup_partition_nv);
      nir_def_init(&part->instr, &part->def, 4, 32);
      part->num_components = 1;
      part->src[0] = nir_src_for_ssa(val);
      nir_intrinsic_set_src_type(part, is_float ? nir_type_float : nir_type_uint);
      nir_builder_instr_insert(&nb, &part->instr);
      nir_store_global(&nb, nir_channel(&nb, &part->def, 0), nir_imm_int64(&nb, 0));

      nir_validate_shader(s, "partition before");
      nir_lower_subgroups_options opts = agx_like_opts();
      EXPECT_TRUE(nir_lower_subgroups(s, &opts));
      nir_validate_shader(s, "partition after");

      std::array<uint32_t, 32> in_vals = {};
      if (!is_float) {
         for (unsigned l = 0; l < 32; ++l)
            in_vals[l] = (l % 5u);
         uint32_t active = 0xfffffffeu; /* lane 0 inactive */
         auto got = eval_partition_loop_32(impl, active, in_vals);
         for (unsigned l = 0; l < 32; ++l) {
            if (!(active & (1u << l)))
               continue;
            uint32_t expected = 0;
            for (unsigned k = 0; k < 32; ++k)
               if ((active & (1u << k)) && in_vals[k] == in_vals[l])
                  expected |= (1u << k);
            EXPECT_EQ(got[l], expected) << "int lane=" << l;
         }
      } else {
         /* Mix +0.0, -0.0 (must share partition!), NaN (must terminate cleanly
          * in singleton partition!), and finite floats. */
         for (unsigned l = 0; l < 32; ++l) {
            float f;
            if (l == 0 || l == 7)
               f = std::numeric_limits<float>::quiet_NaN();
            else if (l % 4 == 1)
               f = 0.0f;
            else if (l % 4 == 2)
               f = -0.0f;
            else
               f = 42.5f;
            memcpy(&in_vals[l], &f, sizeof(f));
         }
         auto got = eval_partition_loop_32(impl, ~0u, in_vals);
         /* NaN lanes 0 and 7 each get their own singleton partition. */
         EXPECT_EQ(got[0], 1u << 0);
         EXPECT_EQ(got[7], 1u << 7);
         /* +0.0 (l%4==1) and -0.0 (l%4==2) must be grouped together. */
         uint32_t zero_mask = 0;
         uint32_t f42_mask = 0;
         for (unsigned l = 0; l < 32; ++l) {
            if (l == 0 || l == 7)
               continue;
            if ((l % 4 == 1) || (l % 4 == 2))
               zero_mask |= 1u << l;
            else
               f42_mask |= 1u << l;
         }
         for (unsigned l = 0; l < 32; ++l) {
            if (l == 0 || l == 7)
               continue;
            uint32_t expected = ((l % 4 == 1) || (l % 4 == 2)) ? zero_mask : f42_mask;
            EXPECT_EQ(got[l], expected) << "float lane=" << l;
         }
      }

      ralloc_free(s);
   }
}

TEST_F(nir_lower_subgroups_partitioned_test, divergence_analysis)
{
   nir_def *uni_val = load_preamble_at(b, 1, 32, 0);
   nir_def *div_val = nir_load_subgroup_invocation(b);
   nir_def *uni_ballot = load_preamble_at(b, 4, 32, 4);

   nir_intrinsic_instr *p_uni =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_subgroup_partition_nv);
   nir_def_init(&p_uni->instr, &p_uni->def, 4, 32);
   p_uni->num_components = 1;
   p_uni->src[0] = nir_src_for_ssa(uni_val);
   nir_intrinsic_set_src_type(p_uni, nir_type_uint);
   nir_builder_instr_insert(b, &p_uni->instr);

   nir_intrinsic_instr *p_uni_int =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_subgroup_partition_nv);
   nir_def_init(&p_uni_int->instr, &p_uni_int->def, 4, 32);
   p_uni_int->num_components = 1;
   p_uni_int->src[0] = nir_src_for_ssa(uni_val);
   nir_intrinsic_set_src_type(p_uni_int, nir_type_int);
   nir_builder_instr_insert(b, &p_uni_int->instr);

   nir_intrinsic_instr *p_uni_float =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_subgroup_partition_nv);
   nir_def_init(&p_uni_float->instr, &p_uni_float->def, 4, 32);
   p_uni_float->num_components = 1;
   p_uni_float->src[0] = nir_src_for_ssa(uni_val);
   nir_intrinsic_set_src_type(p_uni_float, nir_type_float);
   nir_builder_instr_insert(b, &p_uni_float->instr);

   nir_intrinsic_instr *p_div =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_subgroup_partition_nv);
   nir_def_init(&p_div->instr, &p_div->def, 4, 32);
   p_div->num_components = 1;
   p_div->src[0] = nir_src_for_ssa(div_val);
   nir_intrinsic_set_src_type(p_div, nir_type_uint);
   nir_builder_instr_insert(b, &p_div->instr);

   /* Regression check: clustered integer sum of a uniform value must remain
    * divergent (different clusters can have different active lane counts),
    * while clustered idempotent umin and full-subgroup reduce remain uniform. */
   nir_def *clustered_sum_uni = reduce_clustered(b, uni_val, nir_op_iadd, 8);
   nir_def *clustered_umin_uni = reduce_clustered(b, uni_val, nir_op_umin, 8);
   nir_def *full_sum_div = reduce_clustered(b, div_val, nir_op_iadd, 0);

   auto emit_part_op = [&](nir_intrinsic_op op, nir_def *v, nir_def *bal, nir_op rop) {
      nir_intrinsic_instr *i = nir_intrinsic_instr_create(b->shader, op);
      nir_def_init(&i->instr, &i->def, 1, 32);
      i->num_components = 1;
      i->src[0] = nir_src_for_ssa(v);
      i->src[1] = nir_src_for_ssa(bal);
      nir_intrinsic_set_reduction_op(i, rop);
      nir_builder_instr_insert(b, &i->instr);
      return &i->def;
   };

   nir_def *red_uni = emit_part_op(nir_intrinsic_partitioned_reduce_nv, div_val, uni_ballot, nir_op_iadd);
   nir_def *red_div = emit_part_op(nir_intrinsic_partitioned_reduce_nv, div_val, &p_div->def, nir_op_iadd);
   nir_def *inc_div = emit_part_op(nir_intrinsic_partitioned_inclusive_scan_nv, div_val, uni_ballot, nir_op_iadd);
   nir_def *exc_div = emit_part_op(nir_intrinsic_partitioned_exclusive_scan_nv, uni_val, uni_ballot, nir_op_umin);

   nir_divergence_analysis(b->shader);

   EXPECT_FALSE(p_uni->def.divergent);
   EXPECT_FALSE(p_uni_int->def.divergent);
   /* Uniform float source can be NaN -> singleton partition per lane -> divergent. */
   EXPECT_TRUE(p_uni_float->def.divergent);
   EXPECT_TRUE(p_div->def.divergent);
   EXPECT_TRUE(clustered_sum_uni->divergent);
   EXPECT_FALSE(clustered_umin_uni->divergent);
   EXPECT_FALSE(full_sum_div->divergent);
   EXPECT_FALSE(red_uni->divergent);
   EXPECT_TRUE(red_div->divergent);
   EXPECT_TRUE(inc_div->divergent);
   EXPECT_TRUE(exc_div->divergent);
}

}
