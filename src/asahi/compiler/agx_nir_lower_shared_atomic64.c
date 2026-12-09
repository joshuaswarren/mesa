/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"

/*
 * AGX threadgroup atomics (atomictg) are 32-bit only.  To support Vulkan 1.2
 * shaderSharedInt64Atomics, lower 64-bit integer shared atomics and 64-bit
 * ACCESS_ATOMIC shared loads/stores to a striped 32-bit spinlock array:
 *
 * - Normal path (align(shared_size, 4) + 4 <= 32768): append up to 64 dwords
 *   (256 B) of workgroup-private locks to threadgroup memory, clamped to the
 *   static workgroup size and remaining headroom inside 32 KiB, and zero them
 *   at shader entry followed by a workgroup shared barrier.
 * - Overflow path (align(shared_size, 4) + 4 > 32768 with a nonzero root
 *   descriptor offset): leave shared_size untouched (preserving full 32 KiB
 *   user storage) and lock via 1024 striped 32-bit slots (4 KiB) in the
 *   zero-initialized device overflow lock buffer loaded through the root
 *   descriptor table.
 *
 * SIMT deadlock freedom: each lane loops until its 32-bit cmpxchg acquires
 * its lock slot (0 -> 1).  The acquire fence, 2x32-bit critical section,
 * release fence, atomic xchg unlock (1 -> 0), and loop break all execute
 * inside the acquired branch of the same iteration, so lanes in the same
 * subgroup targeting the same lock slot simply retry on the next iteration
 * after the winner unlocks and breaks out.
 *
 * Task payload memory is workgroup-private like threadgroup memory, so its
 * 64-bit integer atomics and ACCESS_ATOMIC 64-bit loads/stores take the same
 * locks. The protected accesses stay task payload loads and stores. Run this
 * before a backend moves the payload to device memory (M5 native task
 * shaders): payload atomics then become device atomics, which have no 64-bit
 * form on AGX3 either.
 */

#define AGX_SHARED_ATOMIC64_MAX_LOCKS      64u
#define AGX_SHARED_ATOMIC64_MAX_SHARED_B   32768u
#define AGX_SHARED_ATOMIC64_OVERFLOW_LOCKS 1024u

static bool
is_int_atomic_op(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_xchg:
   case nir_atomic_op_cmpxchg:
      return true;
   default:
      return false;
   }
}

static bool
is_task_payload_access(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap:
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_store_task_payload:
      return true;
   default:
      return false;
   }
}

static bool
is_shared_atomic64(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap:
      return intr->def.bit_size == 64 &&
             is_int_atomic_op(nir_intrinsic_atomic_op(intr));
   case nir_intrinsic_load_shared:
   case nir_intrinsic_load_task_payload:
      return intr->def.bit_size == 64 &&
             (nir_intrinsic_access(intr) & ACCESS_ATOMIC);
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_task_payload:
      return nir_src_bit_size(intr->src[0]) == 64 &&
             (nir_intrinsic_access(intr) & ACCESS_ATOMIC);
   default:
      return false;
   }
}

static uint32_t
choose_lock_count(const nir_shader *shader, uint32_t lock_base)
{
   uint32_t locks = AGX_SHARED_ATOMIC64_MAX_LOCKS;

   /* With a known static workgroup size, never allocate more lock slots than
    * threads in the workgroup.  This bounds contention naturally and ensures
    * a single branch without a loop initializes every slot. */
   if (!shader->info.workgroup_size_variable) {
      const uint64_t wg_size = (uint64_t)shader->info.workgroup_size[0] *
                               shader->info.workgroup_size[1] *
                               shader->info.workgroup_size[2];
      if (wg_size > 0 && wg_size < locks) {
         uint32_t p2 = 1u;
         while ((p2 << 1) <= wg_size && (p2 << 1) <= locks)
            p2 <<= 1;
         locks = p2;
      }
   }

   /* Shrink lock stripes as needed to stay within the 32 KiB threadgroup
    * memory limit. */
   if (lock_base + 4u <= AGX_SHARED_ATOMIC64_MAX_SHARED_B) {
      const uint32_t avail_locks =
         (AGX_SHARED_ATOMIC64_MAX_SHARED_B - lock_base) / 4u;
      while (locks > 1u && locks > avail_locks)
         locks >>= 1;
   } else {
      locks = 1u;
   }

   return locks;
}

/* Orders the protected accesses, task payload ones included, against the
 * lock. */
static void
emit_shared_fence(nir_builder *b, nir_memory_semantics semantics,
                  bool payload)
{
   nir_barrier(b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = semantics,
               .memory_modes = nir_var_mem_shared |
                               (payload ? nir_var_mem_task_payload : 0));
}

/* One 32-bit word of the protected 64-bit value. */
static nir_def *
load_word(nir_builder *b, bool payload, nir_def *addr)
{
   const enum gl_access_qualifier access = ACCESS_COHERENT | ACCESS_VOLATILE;
   return payload ? nir_load_task_payload(b, 1, 32, addr, .base = 0,
                                          .align_mul = 4, .access = access)
                  : nir_load_shared(b, 1, 32, addr, .base = 0, .align_mul = 4,
                                    .access = access);
}

static void
store_value(nir_builder *b, bool payload, nir_def *value, nir_def *addr,
            nir_def *addr_hi)
{
   const enum gl_access_qualifier access = ACCESS_COHERENT | ACCESS_VOLATILE;
   nir_def *words[2] = {nir_unpack_64_2x32_split_x(b, value),
                        nir_unpack_64_2x32_split_y(b, value)};
   nir_def *addrs[2] = {addr, addr_hi};
   for (unsigned i = 0; i < 2; ++i) {
      if (payload)
         nir_store_task_payload(b, words[i], addrs[i], .base = 0,
                                .write_mask = 1, .align_mul = 4,
                                .access = access);
      else
         nir_store_shared(b, words[i], addrs[i], .base = 0, .write_mask = 1,
                          .align_mul = 4, .access = access);
   }
}

static void
emit_lock_array_init(nir_shader *shader, nir_function_impl *impl,
                     uint32_t lock_base, uint32_t num_locks)
{
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *idx = nir_load_local_invocation_index(&b);

   const uint64_t static_wg_size =
      shader->info.workgroup_size_variable
         ? 0
         : (uint64_t)shader->info.workgroup_size[0] *
              shader->info.workgroup_size[1] * shader->info.workgroup_size[2];

   if (static_wg_size >= num_locks) {
      nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, idx, num_locks));
      {
         nir_def *off = (num_locks == 1u)
                           ? nir_imm_int(&b, lock_base)
                           : nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 2),
                                          lock_base);
         nir_store_shared(&b, nir_imm_int(&b, 0), off, .base = 0,
                          .write_mask = 1, .align_mul = 4,
                          .access = ACCESS_COHERENT | ACCESS_VOLATILE);
      }
      nir_pop_if(&b, nif);
   } else {
      /* Variable or unspecified workgroup size: stride by total workgroup
       * invocations so even a 1x1x1 workgroup zeroes all lock slots. */
      nir_def *wg = nir_load_workgroup_size(&b);
      nir_def *wg_total = nir_imul(
         &b, nir_imul(&b, nir_channel(&b, wg, 0), nir_channel(&b, wg, 1)),
         nir_channel(&b, wg, 2));

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_block *preheader =
            nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
         nir_block *header = nir_loop_first_block(loop);

         nir_phi_instr *phi = nir_phi_instr_create(shader);
         nir_def_init(&phi->instr, &phi->def, 1, 32);
         nir_phi_instr_add_src(phi, preheader, idx);

         nir_def *cur = &phi->def;
         nir_break_if(&b, nir_uge_imm(&b, cur, num_locks));

         nir_def *off = (num_locks == 1u)
                           ? nir_imm_int(&b, lock_base)
                           : nir_iadd_imm(&b, nir_ishl_imm(&b, cur, 2),
                                          lock_base);
         nir_store_shared(&b, nir_imm_int(&b, 0), off, .base = 0,
                          .write_mask = 1, .align_mul = 4,
                          .access = ACCESS_COHERENT | ACCESS_VOLATILE);

         nir_def *next = nir_iadd(&b, cur, wg_total);
         nir_phi_instr_add_src(phi, nir_loop_last_block(loop), next);

         b.cursor = nir_before_block(header);
         nir_builder_instr_insert(&b, &phi->instr);
      }
      nir_pop_loop(&b, loop);
   }

   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

static nir_def *
build_overflow_lock_va(nir_builder *b, nir_def *addr,
                       uint32_t overflow_root_offset)
{
   nir_def *root_ptr =
      nir_iadd_imm(b, nir_load_root_agx(b), overflow_root_offset);
   nir_def *table_va = nir_load_global(
      b, 1, 64, root_ptr, .align_mul = 8,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);

   /* Spread concurrent workgroups across the 1024-slot (4 KiB) device lock
    * table while mapping every thread in the same workgroup at the same shared
    * offset to the identical lock slot. */
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *wg_hash = nir_ixor(
      b, nir_channel(b, wg, 0),
      nir_ixor(b, nir_imul_imm(b, nir_channel(b, wg, 1), 0x9e3779b1u),
               nir_imul_imm(b, nir_channel(b, wg, 2), 0x85ebca6bu)));
   nir_def *slot = nir_iand_imm(
      b, nir_ixor(b, nir_imul_imm(b, wg_hash, 17u), nir_ushr_imm(b, addr, 3)),
      AGX_SHARED_ATOMIC64_OVERFLOW_LOCKS - 1u);
   return nir_iadd(b, table_va, nir_u2u64(b, nir_ishl_imm(b, slot, 2)));
}

static void
lower_shared_atomic64_intr(nir_builder *b, nir_intrinsic_instr *intr,
                           uint32_t lock_base, uint32_t num_locks,
                           bool use_overflow_locks,
                           uint32_t overflow_root_offset)
{
   b->cursor = nir_before_instr(&intr->instr);

   const bool payload = is_task_payload_access(intr);
   const bool store = intr->intrinsic == nir_intrinsic_store_shared ||
                      intr->intrinsic == nir_intrinsic_store_task_payload;
   const bool swap = intr->intrinsic == nir_intrinsic_shared_atomic_swap ||
                     intr->intrinsic == nir_intrinsic_task_payload_atomic_swap;
   const bool rmw = intr->intrinsic == nir_intrinsic_shared_atomic ||
                    intr->intrinsic == nir_intrinsic_task_payload_atomic;

   nir_def *addr = nir_get_io_offset_src(intr)->ssa;
   if (addr->bit_size != 32)
      addr = nir_u2u32(b, addr);
   const unsigned base = nir_intrinsic_base(intr);
   if (base != 0)
      addr = nir_iadd_imm(b, addr, base);

   nir_def *lock_addr;
   if (use_overflow_locks) {
      lock_addr = build_overflow_lock_va(b, addr, overflow_root_offset);
   } else if (num_locks == 1u) {
      lock_addr = nir_imm_int(b, lock_base);
   } else {
      nir_def *slot = nir_iand_imm(b, nir_ushr_imm(b, addr, 3), num_locks - 1u);
      lock_addr = nir_iadd_imm(b, nir_ishl_imm(b, slot, 2), lock_base);
   }

   nir_def *old_val = NULL;

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *prev;
      if (use_overflow_locks) {
         prev = nir_global_atomic_swap(
            b, 32, lock_addr, nir_imm_int(b, 0), nir_imm_int(b, 1),
            .atomic_op = nir_atomic_op_cmpxchg,
            .access = ACCESS_COHERENT | ACCESS_VOLATILE);
      } else {
         prev = nir_shared_atomic_swap(
            b, 32, lock_addr, nir_imm_int(b, 0), nir_imm_int(b, 1), .base = 0,
            .atomic_op = nir_atomic_op_cmpxchg,
            .access = ACCESS_COHERENT | ACCESS_VOLATILE);
      }

      nir_if *acquired = nir_push_if(b, nir_ieq_imm(b, prev, 0));
      {
         emit_shared_fence(b, NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE,
                           payload);

         nir_def *addr_hi = nir_iadd_imm(b, addr, 4);

         if (store) {
            store_value(b, payload, intr->src[0].ssa, addr, addr_hi);
         } else {
            nir_def *lo = load_word(b, payload, addr);
            nir_def *hi = load_word(b, payload, addr_hi);
            old_val = nir_pack_64_2x32_split(b, lo, hi);

            if (swap) {
               nir_def *cmp = intr->src[1].ssa;
               nir_def *rep = intr->src[2].ssa;
               nir_if *match = nir_push_if(b, nir_ieq(b, old_val, cmp));
               {
                  store_value(b, payload, rep, addr, addr_hi);
               }
               nir_pop_if(b, match);
            } else if (rmw) {
               const nir_atomic_op aop = nir_intrinsic_atomic_op(intr);
               nir_def *rhs = intr->src[1].ssa;
               nir_def *next =
                  (aop == nir_atomic_op_xchg)
                     ? rhs
                     : nir_build_alu2(b, nir_atomic_op_to_alu(aop), old_val,
                                      rhs);
               store_value(b, payload, next, addr, addr_hi);
            }
         }

         emit_shared_fence(b, NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE,
                           payload);

         if (use_overflow_locks) {
            nir_global_atomic(b, 32, lock_addr, nir_imm_int(b, 0),
                              .atomic_op = nir_atomic_op_xchg,
                              .access = ACCESS_COHERENT | ACCESS_VOLATILE);
         } else {
            nir_shared_atomic(b, 32, lock_addr, nir_imm_int(b, 0), .base = 0,
                              .atomic_op = nir_atomic_op_xchg,
                              .access = ACCESS_COHERENT | ACCESS_VOLATILE);
         }

         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, acquired);
   }
   nir_pop_loop(b, loop);

   if (store) {
      nir_instr_remove(&intr->instr);
   } else {
      nir_def_replace(&intr->def, old_val);
   }
}

bool
agx_nir_lower_shared_atomic64_ex(nir_shader *shader,
                                 uint32_t overflow_root_offset)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE &&
       shader->info.stage != MESA_SHADER_TASK &&
       shader->info.stage != MESA_SHADER_MESH)
      return false;

   struct util_dynarray targets = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_shared_atomic64(intr))
               util_dynarray_append(&targets, intr);
         }
      }
   }

   if (util_dynarray_num_elements(&targets, nir_intrinsic_instr *) == 0) {
      util_dynarray_fini(&targets);
      return false;
   }

   const uint32_t lock_base = align(shader->info.shared_size, 4);
   const bool use_overflow_locks =
      lock_base + 4u > AGX_SHARED_ATOMIC64_MAX_SHARED_B &&
      overflow_root_offset != 0;
   const uint32_t num_locks =
      use_overflow_locks ? 0u : choose_lock_count(shader, lock_base);
   if (!use_overflow_locks)
      shader->info.shared_size = lock_base + num_locks * 4u;

   util_dynarray_foreach(&targets, nir_intrinsic_instr *, intr_ptr) {
      nir_intrinsic_instr *intr = *intr_ptr;
      nir_function_impl *impl =
         nir_cf_node_get_function(&intr->instr.block->cf_node);
      nir_builder b = nir_builder_create(impl);
      lower_shared_atomic64_intr(&b, intr, lock_base, num_locks,
                                 use_overflow_locks, overflow_root_offset);
   }
   util_dynarray_fini(&targets);

   nir_foreach_function_impl(impl, shader) {
      if (!use_overflow_locks && impl->function->is_entrypoint)
         emit_lock_array_init(shader, impl, lock_base, num_locks);
      nir_progress(true, impl, nir_metadata_none);
   }

   return true;
}

bool
agx_nir_lower_shared_atomic64(nir_shader *shader)
{
   return agx_nir_lower_shared_atomic64_ex(shader, 0);
}
