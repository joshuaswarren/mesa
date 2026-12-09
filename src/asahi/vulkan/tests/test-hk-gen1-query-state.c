/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Exercise the production query uploader with CPU-backed allocation and BO
 * reference fixtures. No DRM device or GPU execution is required.
 */
#include "hk_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "asahi/lib/agx_scs_layout.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#undef NDEBUG
#include <assert.h>

static const uint64_t packed = UINT64_C(0x0130000060010070);
static const uint64_t table = UINT64_C(0x4321000000);
static void *allocations[16];
static uint32_t allocation_sizes[16];
static unsigned allocation_count, retained_count;
static uint32_t last_size, last_alignment;
static bool fail_alloc;
static bool fail_first_alloc_only;
static uint64_t override_alloc_gpu;

#define CANARY_BYTES 64u
#define CANARY_BYTE  0x5au

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                        uint32_t size, uint32_t alignment,
                        enum hk_cmd_bo_type type)
{
   assert(type == HK_CMD_BO_MAIN);
   last_size = size;
   last_alignment = alignment;
   if (fail_alloc)
      return (struct agx_ptr){0};
   if (fail_first_alloc_only) {
      fail_first_alloc_only = false;
      return (struct agx_ptr){0};
   }

   assert(allocation_count < ARRAY_SIZE(allocations));
   void *map = malloc((size_t)size + CANARY_BYTES);
   assert(map);
   /* Uninitialized pool memory must never leak into the legacy image/tail. */
   memset(map, 0xa5, size);
   memset((uint8_t *)map + size, CANARY_BYTE, CANARY_BYTES);
   allocations[allocation_count] = map;
   allocation_sizes[allocation_count] = size;
   allocation_count++;
   const uint64_t gpu = override_alloc_gpu
                           ? override_alloc_gpu
                           : UINT64_C(0x3000000000) +
                                allocation_count * UINT64_C(0x1000000);
   return (struct agx_ptr){
      .cpu = map,
      .gpu = gpu,
   };
}

void
hk_cmd_buffer_retain_bo(struct hk_cmd_buffer *cmd, struct agx_bo *bo)
{
   assert(bo == hk_cmd_buffer_device(cmd)->gen1_rq_state ||
          bo == hk_cmd_buffer_device(cmd)->gen1_rq_code ||
          bo == hk_cmd_buffer_device(cmd)->gen1_rq_ift);
   retained_count++;
}

uint64_t
hk_gen1_ray_query_scs_layout(const struct hk_device *dev)
{
   return packed;
}

uint64_t
hk_gen1_upload_as_table(struct hk_cmd_buffer *cmd)
{
   return table;
}

VkResult
__vk_errorf(const void *obj, VkResult error, const char *file, int line,
            const char *format, ...)
{
   return error;
}

static bool
allocation_canaries_intact(void)
{
   for (unsigned i = 0; i < allocation_count; ++i) {
      const uint8_t *tail = (const uint8_t *)allocations[i] + allocation_sizes[i];
      for (unsigned j = 0; j < CANARY_BYTES; ++j) {
         if (tail[j] != CANARY_BYTE)
            return false;
      }
   }
   return true;
}

static void
reset_allocations(void)
{
   for (unsigned i = 0; i < allocation_count; ++i)
      free(allocations[i]);
   allocation_count = retained_count = 0;
}

static uint64_t
read64(const void *ptr)
{
   uint64_t value;
   memcpy(&value, ptr, sizeof(value));
   return value;
}

static int
check_null_guards(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(dev && cmd && cs);
   cmd->vk.base.device = &dev->vk;
   cmd->current_cs.gfx = cs;
   dev->gen1_native_rq = dev->gen1_native_fragment_rq = true;
   dev->gen1_native_graphics_rq = true;

   struct agx_scs_layout_gen2 scs;
   assert(agx_scs_layout_gen1_init(packed, &scs));
   uint32_t context[30] = {0};
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 7, .size_halfs = 9, .address = UINT64_C(0x1234),
   };

   reset_allocations();
   if (hk_gen1_query_state(NULL, &scs) != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted NULL cmd\n");
      return 1;
   }
   if (hk_gen1_query_state(cmd, NULL) != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted NULL scs\n");
      return 1;
   }
   if (hk_gen1_query_state(cmd, &scs) != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted NULL user_image\n");
      return 1;
   }

   struct agx_bo bo_no_va = {0};
   dev->gen1_rq_state = &bo_no_va;
   if (hk_gen1_query_state(cmd, &scs) != 0 || retained_count != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted state BO with NULL va\n");
      return 1;
   }

   struct agx_va zero_va = {.addr = 0};
   struct agx_bo bo_zero_va = {.va = &zero_va};
   dev->gen1_rq_state = &bo_zero_va;
   if (hk_gen1_query_state(cmd, &scs) != 0 || retained_count != 0) {
      fprintf(stderr, "FAIL: hk_gen1_query_state accepted zero VA or retained BO\n");
      return 1;
   }

   struct agx_va valid_va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo valid_bo = {.va = &valid_va};
   dev->gen1_rq_state = &valid_bo;
   if (hk_gen1_upload_rq_uniforms(NULL, context, ARRAY_SIZE(context), false, &range) ||
       hk_gen1_upload_rq_uniforms(cmd, NULL, ARRAY_SIZE(context), false, &range) ||
       hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, NULL)) {
      fprintf(stderr, "FAIL: hk_gen1_upload_rq_uniforms accepted NULL pointer\n");
      return 1;
   }
   if (hk_gen1_upload_fragment_query_state(NULL, false, &range) ||
       hk_gen1_upload_fragment_query_state(cmd, false, NULL)) {
      fprintf(stderr, "FAIL: hk_gen1_upload_fragment_query_state accepted NULL pointer\n");
      return 1;
   }
   if (allocation_count != 0 || retained_count != 0 ||
       range.address != UINT64_C(0x1234)) {
      fprintf(stderr, "FAIL: NULL-guard rejection left side effects\n");
      return 1;
   }

   reset_allocations();
   free(cs);
   free(cmd);
   free(dev);
   return 0;
}

static int
check_size_truncation(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;
   dev->gen1_rq_user_image = calloc(1, 0x60000);
   assert(dev->gen1_rq_user_image);

   struct agx_scs_layout_gen2 scs = {0};
   /* Aligning 0xffffc001u to 0x4000 produces 0x100000000ULL, which truncates
    * to uint32_t 0 when passed into hk_pool_alloc(). */
   scs.end[12] = 0xffffc001u;

   reset_allocations();
   const uint64_t gpu = hk_gen1_query_state(cmd, &scs);
   const bool ok = (gpu == 0 && allocation_count == 0);
   reset_allocations();
   free(dev->gen1_rq_user_image);
   free(cmd);
   free(dev);
   if (!ok) {
      fprintf(stderr, "FAIL: overflowing SCS end[12] was not rejected\n");
      return 1;
   }
   return 0;
}

static int
check_context_overflow(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;

   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;
   dev->gen1_rq_instances = true;

   uint32_t big_ctx[44];
   for (unsigned i = 0; i < ARRAY_SIZE(big_ctx); ++i)
      big_ctx[i] = 0x11220000u + i;
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 5, .size_halfs = 6, .address = UINT64_C(0xbeef),
   };

   reset_allocations();
   const bool ret_41 =
      hk_gen1_upload_rq_uniforms(cmd, big_ctx, 41, false, &range);
   const bool canary_ok = allocation_canaries_intact();
   const bool ret_wrap = hk_gen1_upload_rq_uniforms(
      cmd, big_ctx, (UINT_MAX / sizeof(uint32_t)) + 2u, false, &range);
   const bool ok = !ret_41 && !ret_wrap && canary_ok &&
                   allocation_count == 0 && retained_count == 0 &&
                   range.address == UINT64_C(0xbeef);
   reset_allocations();
   free(cmd);
   free(dev);
   if (!ok) {
      fprintf(stderr,
              "FAIL: context_words > 40 overflowed 512-byte uniform buffer "
              "(ret_41=%d ret_wrap=%d canary_ok=%d)\n",
              ret_41, ret_wrap, canary_ok);
      return 1;
   }
   return 0;
}

static int
check_context_underflow(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;

   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;

   const uint32_t guard = 0xdeadbeefu;
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 1, .size_halfs = 2, .address = UINT64_C(0xabcd),
   };

   /* Case 1: base path writes context[12..13], needs >= 14 words. */
   uint32_t buf[32];
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i)
      buf[i] = guard;
   dev->gen1_rq_instances = false;
   reset_allocations();
   if (hk_gen1_upload_rq_uniforms(cmd, buf, 10, false, &range) ||
       buf[12] != guard || buf[13] != guard || allocation_count != 0 ||
       retained_count != 0) {
      fprintf(stderr, "FAIL: short context (10 words) wrote OOB into context[12..13]\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   /* Case 2: instances path writes context[20], needs >= 21 words. */
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i)
      buf[i] = guard;
   dev->gen1_rq_instances = true;
   reset_allocations();
   if (hk_gen1_upload_rq_uniforms(cmd, buf, 16, false, &range) ||
       buf[20] != guard || allocation_count != 0 || retained_count != 0) {
      fprintf(stderr, "FAIL: short context (16 words, instances) wrote OOB into context[20]\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   /* Case 3: profile path writes context[26..27], needs >= 28 words. */
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i)
      buf[i] = guard;
   reset_allocations();
   if (hk_gen1_upload_rq_uniforms(cmd, buf, 24, true, &range) ||
       buf[26] != guard || buf[27] != guard || allocation_count != 0 ||
       retained_count != 0 || range.address != UINT64_C(0xabcd)) {
      fprintf(stderr, "FAIL: short context (24 words, profile) wrote OOB into context[26..27]\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   reset_allocations();
   free(cmd);
   free(dev);
   return 0;
}

static int
check_late_gfx_and_state_fail(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;
   cmd->current_cs.gfx = NULL;
   dev->gen1_native_rq = dev->gen1_native_fragment_rq = true;
   dev->gen1_native_graphics_rq = true;
   dev->gen1_rq_instances = true;

   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;

   struct agx3_ioto_uniform_range range = {
      .start_halfs = 3, .size_halfs = 4, .address = UINT64_C(0x9999),
   };

   /* Missing gfx CS must fail up front without pool allocations, BO retains,
    * or clobbering *range. */
   reset_allocations();
   if (hk_gen1_upload_fragment_query_state(cmd, false, &range) ||
       allocation_count != 0 || retained_count != 0 ||
       range.address != UINT64_C(0x9999)) {
      fprintf(stderr,
              "FAIL: NULL current_cs.gfx leaked allocs=%u retains=%u range=0x%llx\n",
              allocation_count, retained_count,
              (unsigned long long)range.address);
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   /* Failed hk_gen1_query_state() must not still allocate the 512-byte uniform
    * block. */
   dev->gen1_rq_state = NULL;
   dev->gen1_rq_user_image = calloc(1, 0x60000);
   assert(dev->gen1_rq_user_image);
   uint32_t context[30] = {0};
   reset_allocations();
   fail_first_alloc_only = true;
   const bool ok_u =
      hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, &range);
   fail_first_alloc_only = false;
   if (ok_u || allocation_count != 0 || retained_count != 0 ||
       range.address != UINT64_C(0x9999)) {
      fprintf(stderr,
              "FAIL: failed query_state still allocated uniforms (allocs=%u)\n",
              allocation_count);
      reset_allocations();
      free(dev->gen1_rq_user_image);
      free(cmd);
      free(dev);
      return 1;
   }

   reset_allocations();
   free(dev->gen1_rq_user_image);
   free(cmd);
   free(dev);
   return 0;
}

static int
check_va_wraparound(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && cmd);
   cmd->vk.base.device = &dev->vk;

   struct agx_va va = {.addr = UINT64_MAX - UINT64_C(0x40000)};
   struct agx_bo bo = {.va = &va}, code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;

   uint32_t context[30] = {0};
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 1, .size_halfs = 2, .address = UINT64_C(0x7777),
   };

   /* Case 1: state + 0x50000 wraps when !gen1_rq_instances. */
   dev->gen1_rq_instances = false;
   reset_allocations();
   if (hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, &range) ||
       range.address != UINT64_C(0x7777)) {
      fprintf(stderr, "FAIL: state + 0x50000 VA wraparound was accepted\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   /* Case 2: rebased uniform pointer state + (old - 0x20d0000000) wraps. */
   dev->gen1_rq_instances = true;
   va.addr = UINT64_MAX - UINT64_C(0x1000);
   const uint64_t old = UINT64_C(0x20d0004000);
   memcpy(dev->gen1_rq_uniforms + 144, &old, sizeof(old));
   reset_allocations();
   if (hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, &range) ||
       range.address != UINT64_C(0x7777)) {
      fprintf(stderr, "FAIL: uniform rebase VA wraparound was accepted\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   /* Case 3: u.gpu + 352 wraps. */
   va.addr = UINT64_C(0x4567000000);
   override_alloc_gpu = UINT64_MAX - UINT64_C(200);
   reset_allocations();
   const bool wrapped_ctx =
      hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), false, &range);
   override_alloc_gpu = 0;
   if (wrapped_ctx || range.address != UINT64_C(0x7777)) {
      fprintf(stderr, "FAIL: u.gpu + 352 VA wraparound was accepted\n");
      reset_allocations();
      free(cmd);
      free(dev);
      return 1;
   }

   reset_allocations();
   free(cmd);
   free(dev);
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-null-guards"))
         return check_null_guards();
      if (!strcmp(argv[1], "--check-size-truncation"))
         return check_size_truncation();
      if (!strcmp(argv[1], "--check-context-overflow"))
         return check_context_overflow();
      if (!strcmp(argv[1], "--check-context-underflow"))
         return check_context_underflow();
      if (!strcmp(argv[1], "--check-late-gfx-and-state-fail"))
         return check_late_gfx_and_state_fail();
      if (!strcmp(argv[1], "--check-va-wraparound"))
         return check_va_wraparound();
      fprintf(stderr, "unknown option: %s\n", argv[1]);
      return 2;
   }
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(dev && cmd && cs);
   cmd->vk.base.device = &dev->vk;
   cmd->current_cs.gfx = cs;
   dev->gen1_native_rq = dev->gen1_native_fragment_rq = true;
   dev->gen1_native_graphics_rq = true;
   dev->gen1_rq_instances = dev->gen1_rq_candidates = true;
   dev->gen1_rq_user_image = malloc(0x60000);
   assert(dev->gen1_rq_user_image);
   for (unsigned i = 0; i < 0x60000; ++i)
      dev->gen1_rq_user_image[i] = i * 7 + 3;

   struct agx_scs_layout_gen2 scs;
   assert(agx_scs_layout_gen1_init(packed, &scs));
   const uint32_t size = ALIGN_POT(scs.end[12], 0x4000);
   assert(size > 0x60000);

   /* Diagnostics keep independent full images, with current parameters and
    * zeroed padding even when the pool recycles dirty memory. */
   const uint64_t first = hk_gen1_query_state(cmd, &scs);
   assert(first && allocation_count == 1);
   assert(last_size == size && last_alignment == 0x4000);
   uint8_t parameters[48];
   agx_scs_layout_gen1_parameters(&scs, parameters);
   const uint8_t *image = allocations[0];
   assert(!memcmp(image, dev->gen1_rq_user_image, 0x4000));
   assert(!memcmp(image + 0x4000, parameters, sizeof(parameters)));
   assert(!memcmp(image + 0x4030, dev->gen1_rq_user_image + 0x4030,
                  0x60000 - 0x4030));
   for (unsigned i = 0x60000; i < size; ++i)
      assert(image[i] == 0);
   assert(hk_gen1_query_state(cmd, &scs) != first);
   assert(allocation_count == 2 && retained_count == 0);
   reset_allocations();

   fail_alloc = true;
   assert(hk_gen1_query_state(cmd, &scs) == 0);
   fail_alloc = false;

   /* Shared storage is addressed without allocating or mapping it. A second
    * command buffer sees the same immutable template. */
   struct agx_va va = {.addr = UINT64_C(0x4567000000)};
   struct agx_bo bo = {.va = &va};
   struct agx_bo code = {0}, ift = {0};
   dev->gen1_rq_state = &bo;
   dev->gen1_rq_code = &code;
   dev->gen1_rq_ift = &ift;
   struct hk_cmd_buffer *other = calloc(1, sizeof(*other));
   assert(other);
   other->vk.base.device = &dev->vk;
   fail_alloc = true;
   assert(hk_gen1_query_state(cmd, &scs) == va.addr);
   assert(hk_gen1_query_state(other, &scs) == va.addr);
   assert(allocation_count == 0 && retained_count == 2);
   fail_alloc = false;

   /* The real fragment and vertex upload paths allocate only uniforms and
    * the 8-byte profile, while retaining and rebasing the device image. */
   const uint64_t old = UINT64_C(0x20d0004000);
   memcpy(dev->gen1_rq_uniforms + 144, &old, sizeof(old));
   struct agx3_ioto_uniform_range range;
   for (unsigned stage = 0; stage < 2; ++stage) {
      reset_allocations();
      assert(hk_gen1_upload_fragment_query_state(cmd, stage, &range));
      assert(allocation_count == 2);
      assert(last_size == 8 && last_alignment == 8);
      const uint8_t *u = allocations[0];
      assert(range.start_halfs == 0 && range.size_halfs == 168);
      assert(read64(u + 144) == va.addr + 0x4000);
      assert(read64(u + 328) == table && read64(u + 352 + 48) == table);
      assert(read64(allocations[1]) == packed);
      assert(retained_count == 3); /* image, code, IFT */
   }
   assert(cs->gen1_native_fragment_rq && cs->gen1_native_vertex_rq);
   reset_allocations();

   fail_alloc = true;
   assert(!hk_gen1_upload_fragment_query_state(cmd, false, &range));
   assert(allocation_count == 0);
   fail_alloc = false;
   dev->gen1_native_fragment_rq = false;
   assert(!hk_gen1_upload_fragment_query_state(cmd, false, &range));
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(allocation_count == 0);

   printf("legacy state bytes per upload: %u (393216 copied, %u zeroed)\n",
          size, size - 0x60000);
   puts("shared fragment/vertex upload: 512 uniform bytes + 8 profile bytes");
   free(other);
   free(dev->gen1_rq_user_image);
   free(cs);
   free(cmd);
   free(dev);

   assert(check_null_guards() == 0);
   assert(check_size_truncation() == 0);
   assert(check_context_overflow() == 0);
   assert(check_context_underflow() == 0);
   assert(check_late_gfx_and_state_fail() == 0);
   assert(check_va_wraparound() == 0);
   return 0;
}
