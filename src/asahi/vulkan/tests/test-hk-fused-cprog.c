/* Copyright 2026 Aurora Silicon */
/* SPDX-License-Identifier: MIT */

/* Direct unit tests for G17P native compute constant-program (preamble) wiring
 * in fused submit-pack dispatches (hk_fused_compute_shader_eligible and
 * hk_emit_fused_compute_dispatch). No DRM device or GPU is used. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/compiler/agx3_compute_program.h"
#include "asahi/compiler/agx3_cprog_input.h"
#include "asahi/lib/agx3_cdm_direct_launch_semantic_core.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_cmd_buffer.h"
#include "hk_compute_pair.h"
#include "hk_cs_root_size.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

static unsigned checks;

#define CHECK(x)                                                               \
   do {                                                                        \
      ++checks;                                                                \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);                  \
         abort();                                                              \
      }                                                                        \
   } while (0)

static void
init_base_fixture(struct hk_device *dev, struct hk_physical_device *pdev,
                  struct hk_shader *s, struct hk_linked_shader *linked,
                  struct agx_bo *shader_bo, struct agx_va *shader_va,
                  struct agx_bo *linked_bo, struct agx_va *linked_va,
                  struct hk_compute_pair_dispatch *p, uint8_t *code,
                  size_t code_size)
{
   memset(dev, 0, sizeof(*dev));
   memset(pdev, 0, sizeof(*pdev));
   memset(s, 0, sizeof(*s));
   memset(linked, 0, sizeof(*linked));
   memset(shader_bo, 0, sizeof(*shader_bo));
   memset(shader_va, 0, sizeof(*shader_va));
   memset(linked_bo, 0, sizeof(*linked_bo));
   memset(linked_va, 0, sizeof(*linked_va));
   memset(p, 0, sizeof(*p));
   memset(code, 0, code_size);

   /* Valid inline constant-program instruction sequence at offset 32. */
   static const uint8_t cprog_bytes[6] = {0x0c, 0x10, 0x0e, 0, 0, 0};
   memcpy(code + 32, cprog_bytes, sizeof(cprog_bytes));

   dev->vk.physical = &pdev->vk;
   pdev->vk.properties.maxComputeWorkGroupInvocations = 1024;
   dev->dev.chip = AGX_CHIP_G17P;
   dev->dev.shader_base = UINT64_C(0x1000000000);

   shader_va->addr = dev->dev.shader_base + 0x100000;
   shader_bo->va = shader_va;

   linked_va->addr = dev->dev.shader_base + 0x200000;
   linked_bo->va = linked_va;

   linked->b.bo = linked_bo;
   linked->b.entry_offset = 0x40;
   linked->b.size = 256;
   linked->b.nr_gprs = 24;

   s->only_linked = linked;
   s->bo = shader_bo;
   s->bo_offset = 0x80;
   s->code_ptr = code;
   s->code_size = code_size;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->info.agx3_uses_root = true;
   s->info.agx3_root_uniform = 0;
   s->info.set_count = 1;

   s->b.info.stage = MESA_SHADER_COMPUTE;
   s->b.info.workgroup_size[0] = 128;
   s->b.info.workgroup_size[1] = 1;
   s->b.info.workgroup_size[2] = 1;
   s->b.info.binary_size = (uint32_t)code_size;
   s->b.info.agx3_staging_known = true;
   s->b.info.agx3_staging_halfs = 12;
   s->b.info.local_size = 4096;

   p->exec_local[0] = 128;
   p->exec_local[1] = 1;
   p->exec_local[2] = 1;
   p->exec_threads[0] = 256;
   p->exec_threads[1] = 16;
   p->exec_threads[2] = 1;
   p->root_va = UINT64_C(0x5a89abcde0);
   p->root_size = sizeof(struct hk_root_descriptor_table);
}

static void
test_g17p_fused_cprog_eligibility(void)
{
   struct hk_device dev;
   struct hk_physical_device pdev;
   struct hk_shader s;
   struct hk_linked_shader linked;
   struct agx_bo shader_bo, linked_bo;
   struct agx_va shader_va, linked_va;
   struct hk_compute_pair_dispatch p;
   uint8_t code[512];

   init_base_fixture(&dev, &pdev, &s, &linked, &shader_bo, &shader_va,
                     &linked_bo, &linked_va, &p, code, sizeof(code));

   /* Non-preamble shader is eligible even without s->bo. */
   s.bo = NULL;
   CHECK(hk_fused_compute_shader_eligible(&dev, &s, &p));

   /* Preamble shader with valid G17P metadata requires s->bo && s->bo->va. */
   uint64_t halves[AGX3_CPROG_INPUT_WORDS] = {0};
   halves[0] = 0x3full; /* u0..u5 (within root range u0..u7) */
   CHECK(agx3_cprog_inputs_init(halves, &s.b.info.agx3_preamble_inputs));

   s.b.info.has_preamble = true;
   s.b.info.preamble_offset = 32;
   s.b.info.preamble_size = 6;
   s.b.info.nr_preamble_gprs = 40;
   s.b.info.agx3_preamble_staging_known = true;
   s.b.info.agx3_preamble_staging_halfs = 20;
   s.b.info.agx3_preamble_uniform_inputs = true;
   s.b.info.agx3_preamble_tps_inputs = true;
   s.b.info.preamble_scratch_size = s.b.info.agx3_preamble_inputs.storage_bytes;

   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));

   shader_bo.va = NULL;
   s.bo = &shader_bo;
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));

   shader_bo.va = &shader_va;
   CHECK(hk_fused_compute_shader_eligible(&dev, &s, &p));
}

static void
test_g17p_fused_cprog_emit_matches_program(void)
{
   struct hk_device dev;
   struct hk_physical_device pdev;
   struct hk_shader s;
   struct hk_linked_shader linked;
   struct agx_bo shader_bo, linked_bo;
   struct agx_va shader_va, linked_va;
   struct hk_compute_pair_dispatch p;
   uint8_t code[512];

   init_base_fixture(&dev, &pdev, &s, &linked, &shader_bo, &shader_va,
                     &linked_bo, &linked_va, &p, code, sizeof(code));

   uint64_t halves[AGX3_CPROG_INPUT_WORDS] = {0};
   halves[0] = 0x3full; /* 6 halfs = 12 bytes -> aligned 16B cprog_frame */
   CHECK(agx3_cprog_inputs_init(halves, &s.b.info.agx3_preamble_inputs));
   CHECK(s.b.info.agx3_preamble_inputs.storage_bytes > 0);

   s.b.info.has_preamble = true;
   s.b.info.preamble_offset = 32;
   s.b.info.preamble_size = 6;
   s.b.info.nr_preamble_gprs = 40; /* > linked->b.nr_gprs (24) */
   s.b.info.agx3_preamble_staging_known = true;
   s.b.info.agx3_preamble_staging_halfs = 20; /* > agx3_staging_halfs (12) */
   s.b.info.agx3_preamble_uniform_inputs = true;
   s.b.info.agx3_preamble_tps_inputs = true;
   s.b.info.preamble_scratch_size = s.b.info.agx3_preamble_inputs.storage_bytes;

   uint8_t cs_buf[HK_CS_SPACE_PADDING + 1024] = {0};
   struct hk_cs cs = {
      .current = cs_buf,
      .end = cs_buf + sizeof(cs_buf),
   };

   uint8_t ioto_buf[4096] = {0};
   const uint64_t ioto_va = dev.dev.shader_base + 0x300000;
   size_t ioto_used = 0;

   CHECK(hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf, ioto_va,
                                        sizeof(ioto_buf), &ioto_used));
   CHECK(ioto_used > 0 && ioto_used <= sizeof(ioto_buf));
   CHECK(cs.current > (void *)cs_buf);
   CHECK(cs.weak_barrier_end == cs.current);

   /* Build the exact expected G17P compute program directly and verify
    * byte-for-byte equality with what hk_emit_fused_compute_dispatch packed. */
   struct agx3_ioto_uniform_range range = {0};
   CHECK(hk_agx3_g17p_root_range(s.info.agx3_root_uniform, s.info.set_count,
                                 p.root_va, hk_shader_root_size(&s), &range));

   struct agx3_g17p_compute_program_desc expected_desc = {0};
   CHECK(agx3_cdm_direct_template_sources_compute(
      false, false, false, &expected_desc.launch_sources));
   CHECK(hk_agx3_g17p_constant_program_from_binary(
      s.code_ptr, s.code_size, s.b.info.preamble_offset, s.b.info.preamble_size,
      hk_shader_code_va(&s), s.b.info.binary_size,
      &expected_desc.constant_program));
   expected_desc.constant_program.force_external = true;
   expected_desc.constant_program.absolute_branch = true;
   expected_desc.constant_program.request_prelude = true;
   expected_desc.cprog_inputs = &s.b.info.agx3_preamble_inputs;
   const unsigned cprog_frame =
      ALIGN_POT(MAX2((unsigned)s.b.info.agx3_preamble_inputs.storage_bytes,
                     s.b.info.preamble_scratch_size),
                16);
   expected_desc.launch_sources.ti_spill_bytes =
      MAX2(expected_desc.launch_sources.ti_spill_bytes, cprog_frame);
   expected_desc.launch_sources.ti_largest_ipr_bytes =
      MAX2(expected_desc.launch_sources.ti_largest_ipr_bytes,
           (uint32_t)s.b.info.agx3_preamble_staging_halfs * 2u);
   expected_desc.program_va = ioto_va;
   expected_desc.shader_va = linked_va.addr + linked.b.entry_offset;
   expected_desc.uniform_ranges = &range;
   expected_desc.uniform_range_count = 1;
   expected_desc.shader_binary_size = linked.b.size;
   expected_desc.nr_gprs = 40;
   expected_desc.compiler_d_valid = true;
   expected_desc.compiler_d = 40;
   expected_desc.threadgroup_memory_size_B = 4096;
   expected_desc.ldshdr_f1 = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3;

   struct agx3_g17p_compute_program *expected = calloc(1, sizeof(*expected));
   CHECK(expected);
   CHECK(agx3_g17p_compute_program_generate(AGX_CHIP_G17P, &expected_desc,
                                            expected));
   CHECK(ioto_used == expected->length);
   CHECK(hk_fused_compute_ioto_bound(&dev, &s, &p) >= ioto_used);
   CHECK(memcmp(ioto_buf, expected->bytes, ioto_used) == 0);

   /* Confirm that omitting the constant program produces different bytes, so
    * the check above proves preamble wiring was actually applied. */
   struct agx3_g17p_compute_program_desc no_cprog_desc = expected_desc;
   memset(&no_cprog_desc.constant_program, 0,
          sizeof(no_cprog_desc.constant_program));
   no_cprog_desc.cprog_inputs = NULL;
   no_cprog_desc.nr_gprs = linked.b.nr_gprs;
   no_cprog_desc.compiler_d = (uint32_t)s.b.info.agx3_staging_halfs * 2u;
   CHECK(agx3_cdm_direct_template_sources_compute(
      false, false, false, &no_cprog_desc.launch_sources));

   struct agx3_g17p_compute_program *no_cprog = calloc(1, sizeof(*no_cprog));
   CHECK(no_cprog);
   CHECK(agx3_g17p_compute_program_generate(AGX_CHIP_G17P, &no_cprog_desc,
                                            no_cprog));
   CHECK(ioto_used != no_cprog->length ||
         memcmp(ioto_buf, no_cprog->bytes, ioto_used) != 0);

   /* Invalid constant-program extent (odd size) must fail closed on emit. */
   s.b.info.preamble_size = 5;
   cs.current = cs_buf;
   size_t bad_used = 0xdead;
   CHECK(!hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf, ioto_va,
                                         sizeof(ioto_buf), &bad_used));
   CHECK(bad_used == 0xdead);

   /* Non-preamble dispatch still emits cleanly and matches no_cprog. */
   s.b.info.has_preamble = false;
   s.b.info.preamble_size = 0;
   s.b.info.preamble_scratch_size = 0;
   s.b.info.nr_preamble_gprs = 0;
   s.b.info.agx3_preamble_staging_halfs = 0;
   s.b.info.agx3_preamble_uniform_inputs = false;
   s.b.info.agx3_preamble_tps_inputs = false;
   memset(&s.b.info.agx3_preamble_inputs, 0,
          sizeof(s.b.info.agx3_preamble_inputs));

   cs.current = cs_buf;
   ioto_used = 0;
   CHECK(hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf, ioto_va,
                                        sizeof(ioto_buf), &ioto_used));
   CHECK(ioto_used == no_cprog->length);
   CHECK(memcmp(ioto_buf, no_cprog->bytes, ioto_used) == 0);

   /* Second emit with a shifted root_va and ioto_va exercises the cached
    * hk_g17p_loader patch-plan path and must remain byte-exact. */
   p.root_va += 0x400;
   const uint64_t ioto_va2 = dev.dev.shader_base + 0x301000;
   CHECK(hk_agx3_g17p_root_range(s.info.agx3_root_uniform, s.info.set_count,
                                 p.root_va, hk_shader_root_size(&s), &range));
   no_cprog_desc.program_va = ioto_va2;
   no_cprog_desc.uniform_ranges = &range;
   CHECK(agx3_g17p_compute_program_generate(AGX_CHIP_G17P, &no_cprog_desc,
                                            no_cprog));
   cs.current = cs_buf;
   ioto_used = 0;
   CHECK(hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf, ioto_va2,
                                        sizeof(ioto_buf), &ioto_used));
   CHECK(ioto_used == no_cprog->length);
   CHECK(memcmp(ioto_buf, no_cprog->bytes, ioto_used) == 0);

   hk_g17p_linked_compute_cache_finish(&linked);
   free(no_cprog);
   free(expected);
}

/* AGX2 (G13/G14): the fused dispatch is the USC words of a compute dispatch
 * (root + set pointers at u0, then the linked shader's baked words) in the
 * Ioto buffer, and an AGX2 CDM launch of them followed by the default flush
 * word, as hk_dispatch_with_usc_launch() emits for every AGX2 dispatch. */
static void
test_agx2_fused_emit(enum agx_chip chip)
{
   struct hk_device dev;
   struct hk_physical_device pdev;
   struct hk_shader s;
   struct hk_linked_shader linked;
   struct agx_bo shader_bo, linked_bo;
   struct agx_va shader_va, linked_va;
   struct hk_compute_pair_dispatch p;
   uint8_t code[512];

   init_base_fixture(&dev, &pdev, &s, &linked, &shader_bo, &shader_va,
                     &linked_bo, &linked_va, &p, code, sizeof(code));
   dev.dev.chip = chip;
   dev.cdm_barrier_default_mask = 0x1ff;
   s.b.info.push_count = 64;
   s.b.info.nr_preamble_gprs = 16;
   s.b.info.has_preamble = true;
   linked.usc.size = 20;
   for (unsigned i = 0; i < linked.usc.size; ++i)
      linked.usc.data[i] = (uint8_t)(0xa0 + i);

   CHECK(hk_fused_compute_shader_eligible(&dev, &s, &p));

   /* What the queue cannot do around an AGX2 launch fails closed. */
   s.b.info.scratch_size = 16;
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));
   s.b.info.scratch_size = 0;
   s.data_size = 4;
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));
   s.data_size = 0;
   s.b.info.texture_state_count = 1;
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));
   s.b.info.texture_state_count = 0;
   p.exec_local[0] = 64;
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));
   p.exec_local[0] = 128;
   p.exec_threads[0] = 200; /* not a multiple of the workgroup */
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));
   p.exec_threads[0] = 256;
   linked.usc.size = 0;
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));
   linked.usc.size = 20;
   s.bo = NULL; /* preamble needs its code */
   CHECK(!hk_fused_compute_shader_eligible(&dev, &s, &p));
   s.bo = &shader_bo;
   CHECK(hk_fused_compute_shader_eligible(&dev, &s, &p));

   const size_t usc_size = AGX_USC_UNIFORM_LENGTH + linked.usc.size;
   CHECK(hk_fused_compute_ioto_bound(&dev, &s, &p) == ALIGN_POT(usc_size, 64));

   uint8_t cs_buf[HK_CS_SPACE_PADDING + 1024] = {0};
   struct hk_cs cs = {
      .current = cs_buf,
      .end = cs_buf + sizeof(cs_buf),
   };
   uint8_t ioto_buf[256];
   memset(ioto_buf, 0xcc, sizeof(ioto_buf));
   const uint64_t ioto_va = dev.dev.shader_base + 0x300000;
   size_t ioto_used = 0;

   /* Misaligned USC words, a short Ioto buffer or a full stream fail closed
    * and leave everything untouched. */
   size_t bad_used = 0xdead;
   CHECK(!hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf,
                                         ioto_va + 4, sizeof(ioto_buf),
                                         &bad_used));
   CHECK(!hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf, ioto_va,
                                         usc_size - 1, &bad_used));
   struct hk_cs full = {.current = cs_buf, .end = cs_buf + 16};
   CHECK(!hk_emit_fused_compute_dispatch(&dev, &full, &s, &p, ioto_buf,
                                         ioto_va, sizeof(ioto_buf), &bad_used));
   CHECK(bad_used == 0xdead);
   CHECK(cs.current == (void *)cs_buf && ioto_buf[0] == 0xcc);

   CHECK(hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf, ioto_va,
                                        sizeof(ioto_buf), &ioto_used));
   CHECK(ioto_used == usc_size);

   /* USC words: u0.. = root and the one set pointer, then the baked words. */
   agx_unpack(NULL, ioto_buf, USC_UNIFORM, unif);
   CHECK(unif.start_halfs == 0);
   CHECK(unif.size_halfs == 4 * (1 + s.info.set_count));
   CHECK(unif.buffer == p.root_va);
   CHECK(memcmp(ioto_buf + AGX_USC_UNIFORM_LENGTH, linked.usc.data,
                linked.usc.size) == 0);
   CHECK(ioto_buf[usc_size] == 0xcc);

   /* CDM launch of those words, the grid in threads and the flush. */
   const uint8_t *w = cs_buf;
   agx_unpack(NULL, w, CDM_LAUNCH_WORD_0, w0);
   CHECK(w0.mode == AGX_CDM_MODE_DIRECT);
   CHECK(w0.uniform_register_count == 64);
   CHECK(w0.preshader_register_count == 16);
   w += AGX_CDM_LAUNCH_WORD_0_LENGTH;
   agx_unpack(NULL, w, CDM_LAUNCH_WORD_1, w1);
   CHECK(w1.pipeline == ioto_va - dev.dev.shader_base);
   w += AGX_CDM_LAUNCH_WORD_1_LENGTH;
   if (chip == AGX_CHIP_G14X)
      w += AGX_CDM_UNK_G14X_LENGTH;
   agx_unpack(NULL, w, CDM_GLOBAL_SIZE, global);
   CHECK(global.x == 256 && global.y == 16 && global.z == 1);
   w += AGX_CDM_GLOBAL_SIZE_LENGTH;
   agx_unpack(NULL, w, CDM_LOCAL_SIZE, local);
   CHECK(local.x == 128 && local.y == 1 && local.z == 1);
   w += AGX_CDM_LOCAL_SIZE_LENGTH;
   uint32_t barrier;
   memcpy(&barrier, w, sizeof(barrier));
   CHECK(barrier == (agx2_cdm_barrier_emit_word(0x1ff, false, false) |
                     (AGX_CDM_BLOCK_TYPE_BARRIER << 29)));
   w += AGX_CDM_BARRIER_LENGTH;
   CHECK(cs.current == (const void *)w);
   CHECK((size_t)(w - cs_buf) <= AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);

   CHECK(cs.strong_flush_end == cs.current);
   CHECK(cs.weak_barrier_end == NULL);
   CHECK(cs.stats.cmds == 1 && cs.stats.calls == 1 && cs.stats.flushes == 1);
   CHECK(cs.pack_dispatches == 1);

   /* A sparse resource created before the submission takes the full word. */
   dev.sparse_used = true;
   cs.current = cs_buf;
   CHECK(hk_emit_fused_compute_dispatch(&dev, &cs, &s, &p, ioto_buf, ioto_va,
                                        sizeof(ioto_buf), &ioto_used));
   memcpy(&barrier, (const uint8_t *)cs.current - 4, sizeof(barrier));
   CHECK(barrier == (agx2_cdm_barrier_emit_word(0x1ff, true, false) |
                     (AGX_CDM_BLOCK_TYPE_BARRIER << 29)));
}

int
main(void)
{
   test_g17p_fused_cprog_eligibility();
   test_g17p_fused_cprog_emit_matches_program();
   test_agx2_fused_emit(AGX_CHIP_G13G);
   test_agx2_fused_emit(AGX_CHIP_G14G);
   test_agx2_fused_emit(AGX_CHIP_G14X);
   printf("PASS hk_fused_cprog (%u checks)\n", checks);
   return 0;
}
